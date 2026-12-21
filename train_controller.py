"""Train the hydraulic pivot-velocity controller with RSL-RL PPO on the learned actuator plant.

No simulator is launched: the frozen actuator MLP is the plant, and thousands of environments run as batched
Torch on the GPU. From the Isaac Lab root::

    uv run python scripts/Isaac-hydraulic-actuator/train_controller.py --run_name my_controller

The defaults reproduce models/controller: plants models/model_booms and models/model_booms_v5, CAPS action
smoothness, 3500 iterations (about 45 minutes on a laptop GPU).

Checkpoints land in ``logs/rsl_rl/hydraulic_controller/<time>_<run_name>/`` next to ``controller_contract.json``,
which ``run_controller.py`` uses to rebuild the exact plant, kinematics and observation layout.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


CURRICULUM_REFERENCE_STEPS_KEY = "curriculum_reference_steps"


def _jsonable(value):
    """Convert argparse values and paths into JSON-serializable data."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def run_git_state(repo: str | Path | None = None) -> dict:
    """Best-effort git HEAD and dirty state; each field is ``None`` when git cannot answer."""
    import subprocess

    root = Path(repo) if repo is not None else ROOT
    state = {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        state["commit"] = commit or None
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        state["dirty"] = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return state


def build_run_manifest(
    log_dir: str | Path,
    args,
    contract: dict,
    *,
    command: list[str] | None = None,
    script: str | Path | None = None,
    git: dict | None = None,
    evaluation: dict | None = None,
) -> dict:
    """Build the JSON-serializable run manifest for a training run."""
    from hydraulic_controller.core import model_fingerprint, resolve_path, sha256

    directory = Path(log_dir)
    arguments = vars(args) if hasattr(args, "__dict__") else dict(args)
    serializable_args = _jsonable(arguments)
    if evaluation is None:
        from hydraulic_controller.evaluation import EVALUATION_CONFIG, SCORE_DESCRIPTION, SCORE_KEYS

        interval = int(serializable_args.get("eval_interval", 0) or 0)
        evaluation = {
            "enabled": interval > 0,
            "interval": interval,
            "config": asdict(EVALUATION_CONFIG),
            "score_keys": list(SCORE_KEYS),
            "score_rule": SCORE_DESCRIPTION,
        }
    extra_models = {}
    for model in contract.get("extra_model_paths", []):
        try:
            extra_models[model] = model_fingerprint(resolve_path(model))
        except (OSError, KeyError, ValueError):
            extra_models[model] = None
    contract_summary = {
        key: contract.get(key)
        for key in (
            "version",
            "policy_hz",
            "tracked_point",
            "observation_dim",
            "action_transform",
            "model_path",
            "extra_model_paths",
            "asset_path",
            "asset_sha256",
            "governor_joint_speed_margin",
        )
        if key in contract
    }
    return {
        "schema": 1,
        "command": list(command) if command is not None else list(sys.argv),
        "script": str(Path(script).resolve()) if script is not None else str(Path(__file__).resolve()),
        "seed": serializable_args.get("seed"),
        "args": serializable_args,
        "git": git if git is not None else run_git_state(),
        "hashes": {
            "params/env.yaml": sha256(directory / "params/env.yaml"),
            "params/agent.yaml": sha256(directory / "params/agent.yaml"),
            "controller_contract.json": sha256(directory / "controller_contract.json"),
        },
        "models": {
            "model_path": contract.get("model_path"),
            "model_files": contract.get("model_files", {}),
            "extra_model_files": extra_models,
            "contract_summary": contract_summary,
        },
        "evaluation": evaluation,
        "completed_iteration": None,
        "best_checkpoint": None,
        "best_score": None,
        "eval_count": 0,
    }


def write_run_manifest(log_dir: str | Path, manifest: dict) -> Path:
    """Atomically write ``run_manifest.json`` under the run log directory."""
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return path


def checkpoint_contract(checkpoint: str | Path) -> dict:
    """Read the controller contract stored next to a training checkpoint."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    contract_path = path.parent / "controller_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"Checkpoint contract not found: {contract_path}")
    try:
        contract = json.loads(contract_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid checkpoint contract {contract_path}: {exc}") from exc
    if not isinstance(contract, dict):
        raise ValueError(f"Invalid checkpoint contract {contract_path}: expected a JSON object")
    return contract


def tracking_point(
    resume: str | Path | None = None,
    requested: str | None = None,
    init_from: str | Path | None = None,
) -> str:
    """Default new policies to the pivot; continuing from a checkpoint preserves its observation semantics."""
    from hydraulic_controller.kinematics import TRACKED_POINTS

    if resume is not None and init_from is not None:
        raise ValueError("Specify only one of --resume and --init_from")
    source = init_from if init_from is not None else resume
    saved = None
    if source is not None:
        contract = checkpoint_contract(source)
        saved = contract.get("tracked_point", "tip")
    point = requested if requested is not None else (saved if saved is not None else "pivot")
    if point not in TRACKED_POINTS:
        raise ValueError(f"Unknown tracking point: {point!r}")
    if saved is not None and point != saved:
        mode = "initialize from" if init_from is not None else "resume"
        raise ValueError(
            f"Cannot {mode} a {saved}-tracking checkpoint with {point} observations; train from scratch"
        )
    return point


def curriculum_reference_steps(env) -> float:
    """Elapsed curriculum reference steps in 0.05 s units, independent of the policy rate."""
    return float(env.common_step_counter) * float(env.time_scale)


def checkpoint_payload(runner, env, infos: dict | None = None) -> dict:
    """RSL-RL checkpoint dictionary augmented with policy-rate-independent curriculum progress."""
    payload = runner.alg.save()
    payload["iter"] = runner.current_learning_iteration
    payload["infos"] = infos
    payload[CURRICULUM_REFERENCE_STEPS_KEY] = curriculum_reference_steps(env)
    return payload


def save_checkpoint(runner, env, path: str | Path, infos: dict | None = None) -> None:
    """Save a runner checkpoint with curriculum progress and register it with the logger."""
    import torch

    torch.save(checkpoint_payload(runner, env, infos), path)
    runner.logger.save_model(path, runner.current_learning_iteration)


def restore_curriculum_state(env, checkpoint: dict, iteration: int, num_steps_per_env: int) -> None:
    """Restore simulated-time curriculum progress from a checkpoint, with a legacy-iteration fallback."""
    if checkpoint.get(CURRICULUM_REFERENCE_STEPS_KEY) is not None:
        reference_steps = float(checkpoint[CURRICULUM_REFERENCE_STEPS_KEY])
        env.common_step_counter = max(0, round(reference_steps / float(env.time_scale)))
    else:
        env.common_step_counter = max(0, (iteration + 1) * num_steps_per_env)


def load_runner_checkpoint(runner, args, env, num_steps_per_env: int) -> dict | None:
    """Load weights according to --resume or --init_from and restore curriculum state."""
    resume = getattr(args, "resume", None)
    init_from = getattr(args, "init_from", None)
    if resume is not None and init_from is not None:
        raise ValueError("--resume and --init_from are mutually exclusive")
    if init_from is not None:
        path = Path(init_from)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        loaded = runner.load(
            str(path),
            load_cfg={
                "actor": True,
                "critic": True,
                "optimizer": False,
                "iteration": False,
                "rnd": False,
            },
        )
        runner.current_learning_iteration = 0
        env.common_step_counter = 0
        return loaded
    if resume is None:
        return None
    path = Path(resume)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    loaded = runner.load(str(path))
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    restore_curriculum_state(
        env,
        checkpoint,
        getattr(runner, "current_learning_iteration", 0),
        num_steps_per_env,
    )
    return loaded


def default_lookahead_steps(policy_hz: int) -> int:
    """Reference lookahead steps for a 0.2 s window at any policy rate."""
    return max(0, round(0.2 * policy_hz))


def agent_config(args, policy_hz: int) -> dict:
    """RSL-RL runner configuration; discounting is defined in seconds so other policy rates stay comparable."""
    steps = max(1, round(args.rollout_s * policy_hz))
    time_scale = 20.0 / policy_hz
    return {
        "class_name": "OnPolicyRunner",
        "seed": args.seed,
        "device": args.device,
        "num_steps_per_env": steps,
        "max_iterations": args.max_iterations,
        "save_interval": args.save_interval,
        "experiment_name": "hydraulic_controller",
        "run_name": args.run_name,
        "logger": "tensorboard",
        "check_for_nan": True,
        "multi_gpu": None,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": list(args.actor_dims),
            "activation": args.activation,
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": args.init_std,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": list(args.critic_dims),
            "activation": args.activation,
            "obs_normalization": True,
            "distribution_cfg": None,
        },
        "algorithm": {
            "class_name": "hydraulic_controller.caps:CapsPPO"
            if args.caps_temporal or args.caps_spatial
            else "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": args.learning_rate,
            "schedule": args.lr_schedule,
            "gamma": 0.99**time_scale,
            "lam": 0.95**time_scale,
            "entropy_coef": args.entropy_coef,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "optimizer": "adam",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "normalize_advantage_per_mini_batch": False,
            "share_cnn_encoders": False,
            "rnd_cfg": None,
            "symmetry_cfg": None,
            **(
                {
                    "caps_temporal": args.caps_temporal,
                    "caps_spatial": args.caps_spatial,
                    "caps_sigma": args.caps_sigma,
                }
                if args.caps_temporal or args.caps_spatial
                else {}
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_name", default="controller")
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=3500)
    parser.add_argument(
        "--max_seconds", type=float, help="Stop at a saved checkpoint after this training wall time"
    )
    parser.add_argument("--log_dir", type=Path, help="Explicit output directory for an unattended run")
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=500,
        help="Evaluate saved checkpoints every N iterations with the deterministic reduced benchmark; 0 disables.",
    )
    parser.add_argument("--policy_hz", type=int, default=20, help="Policy rate; must divide 100 Hz.")
    parser.add_argument("--rollout_s", type=float, default=1.2, help="PPO rollout length per env [s].")
    parser.add_argument(
        "--curriculum_s",
        type=float,
        default=360.0,
        help="Curriculum horizon [s] of simulated time; 0 disables.",
    )
    parser.add_argument("--entropy_coef", type=float, default=0.002)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--lr_schedule", choices=("adaptive", "fixed"), default="fixed")
    parser.add_argument(
        "--caps_temporal", type=float, default=0.5, help="CAPS weight on consecutive-action change; 0 off"
    )
    parser.add_argument(
        "--caps_spatial", type=float, default=2.5, help="CAPS weight on action change under obs noise; 0 off"
    )
    parser.add_argument(
        "--caps_sigma", type=float, default=0.05, help="CAPS observation noise std (normalized)"
    )
    parser.add_argument(
        "--init_std", type=float, default=0.5, help="Initial exploration noise std of the valve actions."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--actor_dims", type=int, nargs="+", default=[128, 128], help="Actor hidden layer widths."
    )
    parser.add_argument(
        "--critic_dims", type=int, nargs="+", default=[256, 256], help="Critic hidden layer widths."
    )
    parser.add_argument("--activation", default="tanh", help="Hidden activation of actor and critic.")
    parser.add_argument("--device", default="cuda:0")
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--actuator-run", type=Path, help="Use the verified selected MLP from this actuator training run"
    )
    model_source.add_argument("--model", type=Path, help="Use an explicit actuator model directory")
    parser.add_argument(
        "--no_randomize",
        action="store_true",
        help=(
            "Disable plant perturbations and sensor/observation noise. Reset-pose sampling, motion starts and "
            "command sampling stay active unless overridden with --set."
        ),
    )
    checkpoint_source = parser.add_mutually_exclusive_group()
    checkpoint_source.add_argument(
        "--resume", help="Checkpoint to continue from (weights, critic, optimizer and iteration)."
    )
    checkpoint_source.add_argument(
        "--init_from",
        help="Checkpoint for actor/critic initialization only (fresh optimizer, iteration 0, curriculum 0).",
    )
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override HydraulicControlEnvCfg fields."
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.learning_rate <= 0:
        parser.error("--learning_rate must be positive")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max_seconds must be positive")
    if args.save_interval <= 0:
        parser.error("--save_interval must be positive")
    if args.eval_interval < 0:
        parser.error("--eval_interval must be non-negative")
    if args.curriculum_s < 0:
        parser.error("--curriculum_s must be non-negative")
    if args.curriculum_s > 0 and args.max_iterations * args.rollout_s < args.curriculum_s:
        print(
            f"[WARNING] max_iterations * rollout_s ({args.max_iterations * args.rollout_s:g} s) < "
            f"curriculum_s ({args.curriculum_s:g} s); the curriculum will not finish"
        )

    import torch
    import yaml
    from rsl_rl.runners import OnPolicyRunner

    from hydraulic_controller.core import model_fingerprint, sha256
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg
    from hydraulic_controller.evaluation import (
        CheckpointEvaluator,
        load_best_evaluation,
        write_evaluation_log,
    )

    actuator_training = None
    if args.actuator_run:
        selection_path = args.actuator_run / "selection.json"
        selection = json.loads(selection_path.read_text())
        args.model = Path(selection["selected"])
        if model_fingerprint(args.model) != selection["selected_fingerprint"]:
            raise ValueError("Selected actuator changed since MLP selection; use the original artifact")
        actuator_training = {
            "selection_sha256": sha256(selection_path),
            "dataset_manifest_sha256": selection["dataset_manifest_sha256"],
            "split_manifest_sha256": selection["split_manifest_sha256"],
        }

    agent = agent_config(args, args.policy_hz)
    cfg = HydraulicControlEnvCfg(
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        policy_hz=args.policy_hz,
        randomize=not args.no_randomize,
        curriculum_steps=round(args.curriculum_s / 0.05),
        lookahead_steps=default_lookahead_steps(args.policy_hz),
        tracked_point=tracking_point(args.resume, init_from=args.init_from),
    )
    for item in args.set:
        key, _, value = item.partition("=")
        if key == "model_path" and args.model is not None:
            parser.error("Use either --set model_path or --model/--actuator-run")
        if not hasattr(cfg, key):
            parser.error(f"Unknown environment field: {key}")
        setattr(cfg, key, type(getattr(cfg, key))(yaml.safe_load(value)))
    cfg.tracked_point = tracking_point(args.resume, cfg.tracked_point, init_from=args.init_from)
    if args.model is not None:
        cfg.model_path = str(args.model.resolve())

    torch.backends.cuda.matmul.allow_tf32 = True
    env = HydraulicControlEnv(cfg)
    log_dir = args.log_dir or (
        ROOT / "logs/rsl_rl/hydraulic_controller" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
    )
    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    (log_dir / "params/agent.yaml").write_text(yaml.safe_dump(agent, sort_keys=False))
    (log_dir / "params/env.yaml").write_text(
        yaml.safe_dump(json.loads(json.dumps(asdict(cfg))), sort_keys=False)
    )
    contract = env.contract()
    if actuator_training is not None:
        contract["actuator_training"] = actuator_training
    (log_dir / "controller_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    manifest = build_run_manifest(log_dir, args, contract)
    write_run_manifest(log_dir, manifest)
    print(f"[INFO] Logging to {log_dir}")
    print(
        f"[INFO] {cfg.num_envs} envs at {cfg.policy_hz} Hz, {agent['num_steps_per_env']} steps/env per iteration, "
        f"observation {env.get_observations()['policy'].shape[1]}, randomize={cfg.randomize}"
    )
    overridden = {item.partition("=")[0] for item in args.set}
    sampling_keys = {
        "motion_start_prob",
        "command_step_prob",
        "zero_speed_prob",
        "zero_pitch_rate_prob",
        "command_hold_s",
        "speed_min",
        "speed_max",
        "pitch_rate_max",
    }
    if args.no_randomize and not overridden & sampling_keys:
        print(
            "[INFO] --no_randomize: reset-pose sampling, motion starts and command sampling remain active; "
            "override motion_start_prob or command settings with --set for a deterministic baseline."
        )

    class TrainingTimeLimit(Exception):
        pass

    evaluator = CheckpointEvaluator(device=args.device) if args.eval_interval > 0 else None
    best_entry = load_best_evaluation(log_dir) if evaluator is not None else None
    evaluated_iterations: set[int] = set()
    eval_count = 0
    last_saved = {"path": None, "iteration": None}

    def evaluate_and_record(path: str | Path, iteration: int) -> None:
        nonlocal best_entry, eval_count
        assert evaluator is not None
        result = evaluator.evaluate(path)
        outcome = write_evaluation_log(log_dir, iteration, result)
        best_entry = outcome["best"]
        eval_count += 1
        evaluated_iterations.add(iteration)
        best_note = "new best" if outcome["updated"] else "kept best"
        print(
            f"[INFO] Evaluated {Path(path).name} in {result['elapsed_s']:.1f} s; "
            f"score={result['score']['key']} ({best_note})",
            flush=True,
        )

    class BudgetRunner(OnPolicyRunner):
        def save(self, path, infos=None):
            save_checkpoint(self, env, path, infos)
            last_saved["path"] = Path(path)
            last_saved["iteration"] = self.current_learning_iteration
            if args.max_seconds is not None and time.monotonic() - started >= args.max_seconds:
                raise TrainingTimeLimit
            if evaluator is not None and self.current_learning_iteration % args.eval_interval == 0:
                evaluate_and_record(path, self.current_learning_iteration)

    runner = BudgetRunner(env, copy.deepcopy(agent), str(log_dir), device=args.device)
    runner.logger.git_status_repos.append(__file__)
    load_runner_checkpoint(runner, args, env, agent["num_steps_per_env"])
    started = time.monotonic()
    reason = "iterations"
    try:
        runner.learn(args.max_iterations, init_at_random_ep_len=True)
    except TrainingTimeLimit:
        reason = "time_budget"
        runner.logger.stop_logging_writer()
        print("[INFO] Time budget reached; checkpoint and optimizer saved", flush=True)
    if evaluator is not None:
        final_path, final_iteration = last_saved["path"], last_saved["iteration"]
        if final_path is None:
            candidate = log_dir / f"model_{runner.current_learning_iteration}.pt"
            if candidate.is_file():
                final_path, final_iteration = candidate, runner.current_learning_iteration
        if final_path is not None and final_iteration not in evaluated_iterations:
            evaluate_and_record(final_path, final_iteration)
    elapsed_s = time.monotonic() - started
    result = {
        "reason": reason,
        "iteration": runner.current_learning_iteration,
        "elapsed_s": elapsed_s,
        "checkpoint": str((log_dir / f"model_{runner.current_learning_iteration}.pt").resolve()),
        "best_checkpoint": best_entry["checkpoint"] if best_entry is not None else None,
        "best_score": best_entry["score"] if best_entry is not None else None,
        "eval_count": eval_count,
    }
    (log_dir / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    manifest.update(
        {
            "completed_iteration": runner.current_learning_iteration,
            "reason": reason,
            "elapsed_s": elapsed_s,
            "best_checkpoint": result["best_checkpoint"],
            "best_score": result["best_score"],
            "eval_count": eval_count,
        }
    )
    write_run_manifest(log_dir, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
