"""Short-horizon actor-critic (Xu et al. 2022, "Accelerated Policy Learning with Parallel Differentiable Simulation").

The actuator network is differentiable, so the reward of the next ``horizon_s`` is differentiated through it with
respect to the policy, instead of estimated from noisy trials as in PPO. A critic values what follows after that.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from .env import HydraulicEnv


@dataclass
class GradientCfg:
    """Factors per 50 ms keep their meaning at every policy rate."""

    hidden: tuple[int, ...] = (128, 128)
    activation: str = "elu"
    horizon_s: float = 1.2  # driven per iteration
    learning_rate: float = 1e-3  # of both networks; the policy's falls to a twentieth of it
    # Random offsets of the valve commands, before their tanh. Within the deadband a valve changes nothing, so without
    # them no gradient tells the policy to open it. They are held for a fixed time, to act alike at every policy rate,
    # and fade out during training.
    noise: float = 0.1
    noise_hold_s: float = 0.05
    discount: float = 0.99  # per 50 ms
    trace: float = 0.95  # lambda of the critic's targets, per 50 ms
    damping: float = 0.9  # of gradients passed back through the machine's state, per 50 ms
    saturation_cost: float = 0.01  # of outputs beyond 96 % valve opening, where gradients vanish


def networks(env: HydraulicEnv, cfg: GradientCfg):
    """Actor and critic in RSL-RL's format, the actor's settings, both with inputs scaled to arms in motion."""
    from rsl_rl.models import MLPModel

    noise = {"class_name": "GaussianDistribution", "init_std": cfg.noise, "std_type": "scalar"}
    settings = {"hidden_dims": list(cfg.hidden), "activation": cfg.activation, "obs_normalization": True}
    obs = env.get_observations()
    critic = MLPModel(obs, {"critic": ["critic"]}, "critic", 1, **settings | {"hidden_dims": [256, 256]})
    settings |= {"distribution_cfg": noise}
    actor = MLPModel(obs, {"actor": ["policy"]}, "actor", env.num_actions, **settings)
    return actor.to(env.device), critic.to(env.device), settings


@torch.no_grad()
def _scale_inputs(env: HydraulicEnv, actor, critic) -> None:
    """Drive with random valves for 10 s; right after a reset every arm stands still."""
    rate = env.cfg.policy_hz
    for k in range(10 * rate):
        if k % max(1, rate // 2) == 0:
            valves = 0.4 * torch.randn(env.num_envs, env.num_actions, device=env.device)
        obs = env.step(valves)[0]
        if k % max(1, rate // 10) == 0:
            actor.obs_normalizer.update(obs["policy"])
            critic.obs_normalizer.update(obs["critic"])


def train(
    env: HydraulicEnv, cfg: GradientCfg, actor, critic, iterations: int, report, scale_inputs: bool = True
) -> None:
    """Train ``actor`` in place; ``report(iteration, log)`` runs before every iteration and after the last.

    ``scale_inputs`` measures the scales of the inputs first, for networks that start from scratch.
    """
    per_step = 20 / env.cfg.policy_hz
    discount, trace, damping = (x**per_step for x in (cfg.discount, cfg.trace, cfg.damping))
    steps = round(cfg.horizon_s * env.cfg.policy_hz)
    hold = max(1, round(cfg.noise_hold_s * env.cfg.policy_hz))
    betas = (0.7, 0.95)
    actor_optimizer = torch.optim.Adam(actor.mlp.parameters(), cfg.learning_rate, betas)
    critic_optimizer = torch.optim.Adam(critic.mlp.parameters(), cfg.learning_rate, betas)
    if scale_inputs:
        _scale_inputs(env, actor, critic)
    target = copy.deepcopy(critic).requires_grad_(False)

    def value(network, obs):
        return network.mlp(network.obs_normalizer(obs)).squeeze(-1)

    env.episode_length_buf = torch.randint(0, env.max_episode_length, (env.num_envs,), device=env.device)
    log = {}
    for iteration in range(iterations + 1):
        report(iteration, log)
        if iteration == iterations:
            break
        env.detach()
        if scale_inputs and iteration < 200:
            obs = env.get_observations()
            actor.obs_normalizer.update(obs["policy"])
            critic.obs_normalizer.update(obs["critic"])
            target.obs_normalizer.load_state_dict(critic.obs_normalizer.state_dict())
        for group in actor_optimizer.param_groups:
            group["lr"] = cfg.learning_rate * (1 - 0.95 * iteration / iterations)

        weight, objective = torch.ones(env.num_envs, device=env.device), 0.0
        seen, rewards, following, ends = [], [], [], []
        for k in range(steps):
            obs = env.get_observations()
            actions = actor.mlp(actor.obs_normalizer(obs["policy"]))
            if k % hold == 0:
                noise = cfg.noise * (1 - iteration / iterations) * torch.randn_like(actions)
            seen.append(obs["critic"].detach())
            obs, reward, done, log = env.advance(actions, noise, damping)
            objective = objective + (weight * reward).mean()
            objective = objective - cfg.saturation_cost * (actions.abs() - 2).clamp_min(0).square().mean()
            after = value(target, obs["critic"])
            if k == steps - 1:
                objective = objective + (weight * discount * after * ~done).mean()
            weight = weight * discount * ~done
            # An episode only ever ends by running out of time: value the last state instead of the fresh one.
            following.append(torch.where(done, value(target, seen[-1]), after).detach())
            rewards.append(reward.detach())
            ends.append(done)
        actor_optimizer.zero_grad()
        (-objective).backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.mlp.parameters(), 1.0)
        if torch.isfinite(norm):
            actor_optimizer.step()

        with torch.no_grad():
            result, targets = following[-1], []
            for reward, after, done in zip(reversed(rewards), reversed(following), reversed(ends)):
                result = reward + discount * torch.where(done, after, (1 - trace) * after + trace * result)
                targets.append(result)
            inputs, targets = torch.cat(seen), torch.cat(targets[::-1])
        for _ in range(4):
            for batch in torch.randperm(len(inputs), device=env.device).chunk(4):
                loss = (value(critic, inputs[batch]) - targets[batch]).square().mean()
                critic_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.mlp.parameters(), 1.0)
                critic_optimizer.step()
        with torch.no_grad():
            for old, new in zip(target.mlp.parameters(), critic.mlp.parameters()):
                old.lerp_(new, 0.2)
        log |= {
            "Train/reward_per_s": torch.stack(rewards).mean() / env.dt,
            "Train/gradient": norm,
            "Train/value_loss": loss.detach(),
        }
