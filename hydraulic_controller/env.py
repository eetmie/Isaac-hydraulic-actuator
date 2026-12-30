"""Vectorized training environment: track moving references with the learned hydraulics, no physics engine.

The frozen actuator network *is* the plant. References are straight and curved strokes toward random reachable
points, and the policy sees how far it is behind them, so it decides itself how gently to catch up. Every length,
speed and error scale follows from the measured full-valve joint speeds of the given model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .core import DEFAULT_MODEL, DT, Disturbances, HydraulicPlant, limit_gap
from .kinematics import ACCELERATION, ASSET, CommandGovernor, ExcavatorKinematics, wrap_angle


@dataclass
class EnvCfg:
    """Task settings. Reward weights are per second, except valve costs, which are per unit of valve stroke."""

    model: str = str(DEFAULT_MODEL)
    asset: str = str(ASSET)
    num_envs: int = 4096
    device: str = "cuda:0"
    seed: int = 42
    policy_hz: int = 20
    lookahead_s: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)  # how far ahead the policy sees the reference
    episode_s: float = 10.0
    disturbances: Disturbances = field(default_factory=Disturbances)
    governor_margin: float = 0.8  # share of the full-valve joint speeds that commands may use
    reference_share: float = 0.7  # share of that which references use, leaving the rest for catching up

    hold_s: tuple[float, float] = (2.0, 6.0)  # duration of one stroke
    acceleration: tuple[float, float] = (0.05, ACCELERATION)  # of the reference, drawn per stroke [m/s^2]
    stop_prob: float = 0.1
    straight_prob: float = 0.35
    min_radius: float = 0.04  # of curved strokes [m]
    turn_bucket_prob: float = 0.4

    # Smooth motion first, then position, then bucket angle. Each error x, relative to its scale and to fine_error,
    # pays the mean of 1 / (1 + x^2), sharp near zero, and 1 / (1 + x / 2), which still has a slope at large errors.
    smooth_weight: float = 1.0  # edge velocity error, relative to the reference speed
    jump_weight: float = 0.5  # change of that error within 50 ms, counted only while the velocity is right
    position_weight: float = 0.5
    rotation_weight: float = 0.5  # with half of this, one training in three let the bucket turn by 16 degrees
    fine_error: float = 0.2
    # Scales of the pose errors, as time at full speed. Much smaller than what random kicks make unavoidable, and
    # policies give up on a goal: the bucket angle was once left to drift by 15 degrees for smoother motion.
    position_s: float = 0.2
    rotation_s: float = 0.5
    jump_error: float = 0.1
    travel_cost: float = 0.05
    step_cost: float = 0.05  # squared valve steps, for 50 ms steps


class HydraulicEnv(VecEnv):
    """RSL-RL environment around :class:`HydraulicPlant`; everything except logging runs in one compiled step."""

    num_actions = 3

    def __init__(self, cfg: EnvCfg, compile: bool = True):
        if 100 % cfg.policy_hz:
            raise ValueError("policy_hz must divide the 100 Hz hydraulic rate")
        torch.manual_seed(cfg.seed)
        self.cfg, self.device, self.num_envs = cfg, cfg.device, cfg.num_envs
        self.decimation = 100 // cfg.policy_hz
        self.dt = DT * self.decimation
        self.max_episode_length = round(cfg.episode_s / self.dt)
        self.episode_length_buf = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
        self.kin = ExcavatorKinematics(cfg.asset, cfg.device)
        self.plant = HydraulicPlant(self.kin, cfg.model)
        self.joint_speeds = self.plant.joint_speeds
        self.governor = CommandGovernor(self.kin, self.joint_speeds, cfg.governor_margin)
        self.poses = self.plant.covered_poses(margin=0.15)
        self.goals = self.kin.pose_jacobian(self.poses, "pivot")[0][:, :2]
        self.speed_max, self.pitch_rate_max = self._reachable_speeds()
        self.gap_limit = (0.25 * self.speed_max, 0.25 * self.pitch_rate_max)
        self.taps = [max(1, round(t / self.dt)) for t in cfg.lookahead_s]
        self.common_step_counter = 0
        self._compiled = torch.compile(self._step) if compile else self._step
        with torch.no_grad():
            self.state = self._new_episodes()
            self.state, self._obs = self._command(self.state)

    def _pay(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.cfg.fine_error
        return 0.5 / (1 + x.square()) + 0.5 / (1 + x / 2)

    # ---- VecEnv -------------------------------------------------------------------------------------------------

    def get_observations(self) -> TensorDict:
        return self._obs

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        obs, reward, done, log = self.advance(actions.clone(), torch.zeros_like(actions))
        extras = {"time_outs": done}
        if self.common_step_counter % 8 == 0:
            extras["log"] = log
        return obs, reward, done.long(), extras

    def detach(self) -> None:
        """Forget how the current state came about, so gradients reach back to here at most."""
        self.state = {key: value.detach() for key, value in self.state.items()}
        self._obs = self._obs.detach()

    def advance(self, actions: torch.Tensor, noise: torch.Tensor, damping: float = 1.0):
        """One policy step whose reward and observations can be differentiated with respect to the actions.

        ``noise`` is added to the actions, but the valve movement it causes costs nothing: when it did, fast policies
        learned to open their valves fully, where the tanh of the commands hides noise.
        ``damping`` scales the gradients that pass from one step to the one before through the machine's state.
        Returns the observations, reward, which episodes ran out of time, and values to log.
        """
        self.episode_length_buf += 1
        timeout = self.episode_length_buf >= self.max_episode_length
        self.state, policy, critic, reward, timeout, log = self._compiled(self.state, actions, noise, timeout)
        if damping < 1:
            self.state = {
                key: damping * value + (1 - damping) * value.detach() if value.requires_grad else value
                for key, value in self.state.items()
            }
        self.episode_length_buf *= ~timeout
        self.common_step_counter += 1
        self._obs = TensorDict({"policy": policy, "critic": critic}, batch_size=[self.num_envs])
        log = {key: value.detach() for key, value in log.items()}
        return self._obs, reward, timeout, log

    # ---- Task ---------------------------------------------------------------------------------------------------

    def _reachable_speeds(self) -> tuple[float, float]:
        """Pivot speed [m/s] that a tenth of all poses and directions exceed, and half the bucket's joint speed."""
        angle = 2 * math.pi * torch.rand(len(self.poses), device=self.device)
        request = torch.stack((angle.cos(), angle.sin(), 0 * angle), dim=1)  # 1 m/s is always scaled down
        admitted, _ = self.governor(self.poses, 0 * self.poses, request)
        speed = torch.quantile(admitted[:, :2].norm(dim=1), 0.9)
        return float(speed), 0.5 * float(self.joint_speeds[2].min())

    def _new_episodes(self) -> dict[str, torch.Tensor]:
        n, device, cfg = self.num_envs, self.device, self.cfg
        pick = torch.randint(len(self.poses), (n,), device=device)
        s = self.plant.reset(self.poses[pick], cfg.disturbances)
        pose, _ = self.kin.pose_jacobian(s["q"], "pivot")
        return s | {
            "u": torch.zeros(n, 3, device=device),
            "u_quiet": torch.zeros(n, 3, device=device),  # without exploration noise
            "place": pose,  # reference pose of the pivot
            # Reference twists from now to the end of the lookahead, one per policy step.
            "plan": torch.zeros(n, self.taps[-1] + 1, 3, device=device),
            "stroke": torch.zeros(n, 5, device=device),  # speed, heading, curvature, pitch rate, acceleration
            "left": torch.zeros(n, device=device),
            "errors": torch.zeros(n, 5, 3, device=device),  # relative velocity errors of the last 5 ticks
        }

    def _plan(self, s: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Advance the reference by one policy step at the far end of the lookahead."""
        cfg, n, device, dt = self.cfg, self.num_envs, self.device, self.dt
        r = torch.rand(n, 8, device=device)
        # A new stroke heads for a random reachable point, so references rarely push against the workspace.
        goal = self.goals[torch.randint(len(self.goals), (n,), device=device)] - s["place"][:, :2]
        speed = r[:, 0] * self.speed_max * (r[:, 1] > cfg.stop_prob)
        radius = torch.maximum(
            cfg.min_radius / r[:, 2].clamp_min(1e-3), speed.square() / (0.6 * ACCELERATION)
        )
        curvature = torch.where(r[:, 3] < cfg.straight_prob, 0.0, 1 / radius) * torch.sign(r[:, 4] - 0.5)
        pitch_rate = (2 * r[:, 5] - 1) * self.pitch_rate_max * (r[:, 6] < cfg.turn_bucket_prob)
        slow, fast = cfg.acceleration
        accel = slow + (fast - slow) * r[:, 7]
        fresh = torch.stack((speed, torch.atan2(goal[:, 1], goal[:, 0]), curvature, pitch_rate, accel), 1)
        new = s["left"] <= 0
        low, high = cfg.hold_s
        left = torch.where(new, low + (high - low) * torch.rand(n, device=device), s["left"]) - dt
        stroke = torch.where(new[:, None], fresh, s["stroke"])
        speed, heading, curvature, pitch_rate, accel = stroke.unbind(1)
        heading = heading + curvature * speed * dt
        target = torch.stack((speed * heading.cos(), speed * heading.sin(), pitch_rate), dim=1)
        # The reference slows down, at its own acceleration, to leave the policy some speed to catch up with.
        # A stroke that runs into a joint limit or the machine itself ends.
        target, removed = self.governor(s["q"], s["v"], target / cfg.reference_share)
        target = cfg.reference_share * target
        left = torch.where((removed > 0.5) & (speed > 0), 0.0, left)
        last = s["plan"][:, -1]
        change = target - last
        limit = accel[:, None] * dt / change[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-9)
        newest = last + torch.cat((change[:, :2] * limit.clamp_max(1), change[:, 2:].clamp(-dt, dt)), dim=1)
        stroke = torch.stack((speed, heading, curvature, pitch_rate, accel), dim=1)
        plan = torch.cat((s["plan"][:, 1:], newest[:, None]), dim=1)
        return s | {"plan": plan, "stroke": stroke, "left": left}

    def _command(self, s: dict[str, torch.Tensor]):
        """Move the reference on and build the observations."""
        s = self._plan(s)
        q, rates = self.plant.measure(s)
        reference, removed = self.governor(q, rates[:, 0], s["plan"][:, 0])
        ahead = s["plan"][:, self.taps] - s["plan"][:, :1]
        gap = limit_gap(self._gap(s, q), self.gap_limit)
        policy = self.plant.observe(q, rates, s["command_history"], reference, gap, ahead)
        true_rates = torch.cat((s["v"][:, None], s["v_history"][:, 1::2] * s["joint_speed"][:, None]), dim=1)
        clean = self.plant.observe(
            s["q"], true_rates, s["command_history"], reference, self._gap(s, s["q"]), ahead
        )
        delays = torch.stack((s["valve_delay"], s["sensor_delay"]), dim=1) * DT / 0.05
        hidden = (
            s["valve_gain"] - 1,
            s["valve_offset"],
            s["kick"],
            s["joint_speed"][:, :3] - 1,
            *((s["soil"] - 1, s["soil_side"]) if "soil" in s else ()),
        )
        s = s | {"removed": removed}
        return s, TensorDict(
            {"policy": policy, "critic": torch.cat((clean, *hidden, delays), 1)}, [self.num_envs]
        )

    def _gap(self, s: dict[str, torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        """Reference pose of the pivot minus its pose at joint angles q."""
        pose, _ = self.kin.pose_jacobian(q, "pivot")
        return torch.cat(
            (s["place"][:, :2] - pose[:, :2], wrap_angle(s["place"][:, 2:] - pose[:, 2:])), dim=1
        )

    def _step(self, s: dict[str, torch.Tensor], actions, noise, timeout):
        cfg, dt = self.cfg, self.dt
        u, u_quiet = torch.tanh(actions + noise), torch.tanh(actions)
        du = u_quiet - s["u_quiet"]
        reference = s["plan"][:, 0]
        ref_speed = reference[:, :2].norm(dim=1)
        # Errors count at the cutting edge, where uneven bucket motion shows too, relative to these scales.
        speed_scale = ref_speed + 0.1 * self.speed_max
        smooth = jumps = position = rotation = error_sum = torch.zeros_like(ref_speed)
        errors, place = s["errors"], s["place"]
        for _ in range(self.decimation):
            s = self.plant.tick(s, u)
            place = place + DT * reference
            s = s | {"place": place}
            _, twist = self.kin.twist(s["q"], s["v"], "tip")
            error = twist - self.kin.tip_to_pivot(s["q"], reference, sign=1.0)
            size = error[:, :2].norm(dim=1)
            relative = torch.cat(
                (error[:, :2] / speed_scale[:, None], error[:, 2:] / self.pitch_rate_max), dim=1
            )
            change = (relative - errors[:, -1]).norm(dim=1)
            errors = torch.cat((relative[:, None], errors[:, :-1]), dim=1)
            gap = self.kin.tip_to_pivot(s["q"], self._gap(s, s["q"]), sign=1.0)
            smooth = smooth + self._pay(size / speed_scale)
            jumps = jumps + 1 / (
                1 + (size / speed_scale / cfg.fine_error).square() + (change / cfg.jump_error).square()
            )
            position = position + self._pay(gap[:, :2].norm(dim=1) / (cfg.position_s * self.speed_max))
            rotation = rotation + self._pay(gap[:, 2].abs() / (cfg.rotation_s * self.pitch_rate_max))
            error_sum = error_sum + size
        reward = (
            dt
            / self.decimation
            * (
                cfg.smooth_weight * smooth
                + cfg.jump_weight * jumps
                + cfg.position_weight * position
                + cfg.rotation_weight * rotation
            )
        )
        travel = du.abs().sum(1)
        cost = cfg.travel_cost * travel + cfg.step_cost * 0.05 / dt * du.square().sum(1)
        reward = reward - cost
        # An arm at an end stop or in a collision stays there for a second on average and then starts anew, which
        # counts as a time-out, so its value includes what would have followed. Policies that could truly end their
        # episodes learned to do so whenever valve costs outweighed what they earned.
        stopped = s["failed"] | self.kin.colliding(s["q"])
        timeout = timeout | (stopped & (torch.rand_like(reward) < dt))

        moving = ref_speed > 0.02 * self.speed_max
        log = {
            "Tracking/speed_error_mm_s": 1000 * error_sum.mean() / self.decimation,
            "Tracking/relative_error": (error_sum / speed_scale * moving).sum()
            / moving.sum()
            / self.decimation,
            "Tracking/position_error_mm": 1000 * gap[:, :2].norm(dim=1).mean(),
            "Tracking/rotation_error_deg": gap[:, 2].abs().mean().rad2deg(),
            "Reward/smooth": smooth.mean() / self.decimation,
            "Reward/jumps": jumps.mean() / self.decimation,
            "Reward/position": position.mean() / self.decimation,
            "Reward/rotation": rotation.mean() / self.decimation,
            "Valves/travel_per_s": travel.mean() / dt,
            "Valves/opening": u.abs().mean(),
            "Command/removed": s["removed"].mean(),
            "Command/stopped": stopped.float().mean(),
        }

        # The reference waits for an arm that fell far behind.
        pose, _ = self.kin.pose_jacobian(s["q"], "pivot")
        place = pose + limit_gap(self._gap(s, s["q"]), self.gap_limit)
        s = s | {
            "u": u,
            "u_quiet": u_quiet,
            "errors": errors,
            "place": place,
            "failed": torch.zeros_like(stopped),
        }
        fresh = self._new_episodes() | {"removed": s["removed"]}
        s = {k: torch.where(timeout.view(-1, *[1] * (v.dim() - 1)), fresh[k], v) for k, v in s.items()}
        s, obs = self._command(s)
        return s, obs["policy"], obs["critic"], reward, timeout, log
