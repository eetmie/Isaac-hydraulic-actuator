"""Train the hydraulic valve controller on the learned actuator model; no simulator is launched.

From the Isaac Lab root::

    uv run python scripts/Isaac-hydraulic-actuator/train_controller.py --name my_controller

By default the reward is differentiated through the actuator network (``hydraulic_controller/gradient.py``);
``--method ppo`` uses RSL-RL's PPO instead. Any setting of the environment (``hydraulic_controller/env.py``) or of the
method can be changed with ``--set``, e.g. ``--set policy_hz=50 travel_cost=0.1 disturbances.joint_speed=0.3
noise=0.05`` or, for PPO, ``algorithm.entropy_coef=0.001``. Checkpoints are benchmarked on constant-speed circles
while training; ``best.pt`` is the one with the lowest score.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import time
from pathlib import Path

# Every training compiles its own few hundred MB of kernels; the default place for them, /tmp, is often in memory.
# Importing PyTorch's compiler already fixes the place, so this comes before the other imports.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(__file__).resolve().parent / "runs/torch_cache"))

import torch
import yaml

from hydraulic_controller import gradient
from hydraulic_controller.benchmark import evaluate, format_table, save
from hydraulic_controller.env import EnvCfg, HydraulicEnv
from hydraulic_controller.policy import ControllerPolicy, portable, write_contract

ROOT = Path(__file__).resolve().parent


def ppo_cfg(policy_hz: int) -> dict:
    """RSL-RL settings; discounting and rollout length are defined in seconds so all policy rates compare."""
    rate = 20 / policy_hz
    network = {"class_name": "MLPModel", "activation": "elu", "obs_normalization": True}
    noise = {
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
        "std_range": [0.1, 1.0],
    }
    return {
        "num_steps_per_env": round(1.2 * policy_hz),
        "logger": "tensorboard",
        "check_for_nan": False,  # the check would synchronize every step
        "multi_gpu": None,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": network | {"hidden_dims": [128, 128], "distribution_cfg": noise | {"learn_std": True}},
        "critic": network | {"hidden_dims": [256, 256], "distribution_cfg": None},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "gamma": 0.99**rate,
            "lam": 0.95**rate,
            "entropy_coef": 0.002,
            "clip_param": 0.2,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "max_grad_norm": 1.0,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
    }


def _replaced(target, key: str, value):
    """Copy of nested settings with the one at the dotted ``key`` changed."""
    head, _, rest = key.partition(".")
    table = target if isinstance(target, dict) else vars(target)
    if head not in table:
        raise KeyError(f"Unknown setting {head}")
    old = table[head]
    if rest:
        value = _replaced(old, rest, value)
    elif old is not None:
        value = type(old)(value)  # YAML reads 3e-4 as text and tuples as lists
    return table | {head: value} if isinstance(target, dict) else dataclasses.replace(target, **{head: value})


def settings(method: str, items: list[str]) -> tuple[EnvCfg, gradient.GradientCfg | dict]:
    """Settings of the environment and the method, with KEY=VALUE pairs applied."""
    values = {key: yaml.safe_load(text) for key, _, text in (item.partition("=") for item in items)}
    if (
        method == "ppo"
    ):  # needs many machines: with fewer, the GPU mostly waits for the CPU to launch its kernels
        env_cfg, agent = EnvCfg(num_envs=16384), ppo_cfg(values.get("policy_hz", EnvCfg.policy_hz))
    else:
        env_cfg, agent = EnvCfg(), gradient.GradientCfg()
    for key, value in values.items():
        if hasattr(env_cfg, key.partition(".")[0]):
            env_cfg = _replaced(env_cfg, key, value)
        else:
            agent = _replaced(agent, key, value)
    return env_cfg, agent


class Recorder:
    """Benchmarks checkpoints while training and keeps the best one."""

    def __init__(self, env: HydraulicEnv, actor: dict, directory: Path):
        self.env, self.actor, self.directory = env, actor, directory
        self.best, self.started = {"score": float("inf")}, time.time()
        write_contract(directory, env, actor)

    def __call__(self, path: Path, iteration: int, writer) -> None:
        cfg = self.env.cfg
        result = evaluate(ControllerPolicy(path, cfg.device, cfg.model))
        result |= {"iteration": iteration, "elapsed_s": time.time() - self.started}
        save(result, self.directory / f"eval/{iteration}.json")
        for plant, table in result["tables"].items():
            for row in table:
                for key in ("ripple_pct", "path_rms_mm", "travel_per_s"):
                    writer.add_scalar(
                        f"Benchmark_{plant}/{key}_{row['speed_mm_s']:03.0f}", row[key], iteration
                    )
        writer.add_scalar("Benchmark/score", result["score"], iteration)
        if result["score"] < self.best["score"]:
            self.best = result
            shutil.copyfile(path, self.directory / "best.pt")
            save(result, self.directory / "best.json")
            write_contract(self.directory, self.env, self.actor, result["smooth_range_mm_s"])
        print(f"iteration {iteration}: score {result['score']:.3f}", flush=True)


def train_gradient(env: HydraulicEnv, cfg, directory: Path, resume, interval: int, iterations: int) -> dict:
    from torch.utils.tensorboard import SummaryWriter

    actor, critic, actor_settings = gradient.networks(env, cfg)
    if resume:
        state = torch.load(resume, map_location=env.device, weights_only=True)
        actor.load_state_dict(state["actor_state_dict"])
        critic.load_state_dict(state["critic_state_dict"])
    recorder, writer = Recorder(env, actor_settings, directory), SummaryWriter(directory)

    def report(iteration: int, log: dict) -> None:
        if iteration % 20 == 0:
            for key, value in log.items():
                writer.add_scalar(key, value, iteration)
        if iteration % interval == 0 or iteration == iterations:
            path = directory / "last.pt"
            state = {"actor_state_dict": actor.state_dict(), "critic_state_dict": critic.state_dict()}
            torch.save(state | {"iter": iteration}, path)
            recorder(path, iteration, writer)

    gradient.train(env, cfg, actor, critic, iterations, report, scale_inputs=not resume)
    return recorder.best


def train_ppo(env: HydraulicEnv, cfg: dict, directory: Path, resume, interval: int, iterations: int) -> dict:
    from rsl_rl.runners import OnPolicyRunner

    recorder = Recorder(env, {k: v for k, v in cfg["actor"].items() if k != "class_name"}, directory)

    class Runner(OnPolicyRunner):
        def save(self, path, infos=None):
            super().save(path, infos)
            recorder(path, self.current_learning_iteration, self.logger.writer)

    cfg = cfg | {"seed": env.cfg.seed, "save_interval": interval}
    runner = Runner(env, cfg, str(directory), device=env.device)
    if resume:
        runner.load(str(resume))
    runner.learn(iterations, init_at_random_ep_len=True)
    return recorder.best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="controller", help="Run directory below --out")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/controllers")
    parser.add_argument("--method", choices=("gradient", "ppo"), default="gradient")
    parser.add_argument("--iterations", type=int, default=6000, help="1000 are enough for PPO")
    parser.add_argument("--interval", type=int, default=500, help="Iterations between benchmarks")
    parser.add_argument("--resume", type=Path, help="Checkpoint of the same method to continue from")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    env_cfg, agent = settings(args.method, args.set)
    env, directory, started = HydraulicEnv(env_cfg), args.out / args.name, time.time()
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "method": args.method,
        "iterations": args.iterations,
        "env": dataclasses.asdict(env_cfg)
        | {"model": portable(env_cfg.model), "asset": portable(env_cfg.asset)},
        "agent": agent if isinstance(agent, dict) else dataclasses.asdict(agent),
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(record))
    train = train_ppo if args.method == "ppo" else train_gradient
    best = train(env, agent, directory, args.resume, args.interval, args.iterations)
    print(f"[{args.name}] best score {best['score']:.3f} at iteration {best['iteration']}")
    print(f"[{args.name}] smooth range {best['smooth_range_mm_s']} mm/s, {time.time() - started:.0f} s")
    print(format_table(best["tables"]["disturbed"]))


if __name__ == "__main__":
    main()
