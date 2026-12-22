"""The learned hydraulic machine: frozen actuator network, hidden disturbances, sensors and policy observations.

The state is a flat dictionary of tensors with one row per machine and :meth:`HydraulicPlant.tick` is a pure
function of it, so training, benchmark and Isaac playback all share (and training compiles) the same 100 Hz step.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from actuators import HydraulicActuatorNet

from .kinematics import JOINT_NAMES, ExcavatorKinematics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/model_booms"
DT = 0.01  # hydraulic and sensor period [s]
MODEL_FILES = ("model_meta.json", "mlp_state_dict.pt", "x_mean.npy", "x_std.npy", "y_mean.npy", "y_std.npy")
KICK_MEMORY = 0.8  # correlation of the random kicks from one tick to the next
MAX_DELAY = 10  # longest supported valve or sensor delay [ticks]


def model_fingerprint(model: str | Path) -> dict[str, str]:
    """SHA-256 of every file which determines hydraulic inference."""
    return {name: hashlib.sha256((Path(model) / name).read_bytes()).hexdigest() for name in MODEL_FILES}


@dataclass(frozen=True)
class Disturbances:
    """Hidden differences between the nominal model and a real machine, drawn per episode. All zero = nominal.

    Ranges are symmetric, delays are uniform from zero. The sensor noise matches still and steadily moving stretches
    of the recordings; angle errors are slow offsets there, not white noise. Kicks are the motion the network cannot
    predict: their size makes simulated and recorded motion drift apart as fast as the network's predictions do, and
    with it a controller moves as unevenly on a simulated circle as it did on the robot.
    """

    valve_gain: float = 0.1  # +/- fraction of the commanded opening
    valve_offset: float = 0.02  # +/- normalized opening
    joint_speed: float = 0.2  # +/- fraction of the predicted joint speeds
    kicks: float = (
        0.008  # random velocity changes per tick while a joint moves, relative to its full-valve speed
    )
    valve_delay_s: float = 0.04  # beyond the delay the actuator network already learned
    sensor_delay_s: float = 0.02
    gyro_noise: float = 0.002  # white, per link [rad/s]
    gyro_bias: float = 0.003  # +/- per link [rad/s]
    angle_bias: float = 0.01  # +/- per joint [rad]
    # Share of machines that dig. Soil slows or holds joints for a while, only in the direction they push. Sized after
    # digging with the real machine: how much slower it moved than the network predicts, and for how long.
    contact: float = 0.0

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in vars(self).values()):
            raise ValueError("Disturbances must be finite and nonnegative")
        if max(self.valve_delay_s, self.sensor_delay_s) > MAX_DELAY * DT:
            raise ValueError(f"Delays above {MAX_DELAY * DT} s are not supported")


NOMINAL = Disturbances(**dict.fromkeys(Disturbances.__dataclass_fields__, 0.0))


def push(history: torch.Tensor, newest: torch.Tensor) -> torch.Tensor:
    """Newest-first history [N, T, C] with one more sample."""
    return torch.cat((newest[:, None], history[:, :-1]), dim=1)


def limit_gap(gap: torch.Tensor, limit: tuple[float, float]) -> torch.Tensor:
    """Pose errors [N, 3] shortened to at most ``limit`` = (m, rad); the reference waits for an arm further behind."""
    scale = (limit[0] / gap[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-9)).clamp_max(1)
    return torch.cat((gap[:, :2] * scale, gap[:, 2:].clamp(-limit[1], limit[1])), dim=1)


class HydraulicPlant:
    """Joint motion of a batch of machines under valve commands in [-1, 1]."""

    def __init__(self, kinematics: ExcavatorKinematics, model: str | Path = DEFAULT_MODEL):
        self.kin, self.device, self.path = kinematics, kinematics.device, Path(model).resolve()
        net = HydraulicActuatorNet(self.path, device=self.device, sim_dt=DT)
        layout = (net.hist_q, net._has_q, net.qdot_stride, net.target_mode, net.num_commands)
        if layout != (1, True, 1, "delta_velocity", 3) or net.meta["simulation_joint_names"] != JOINT_NAMES:
            raise ValueError(
                f"{model} is not a boom/arm/bucket/carriage-pitch actuator with the expected inputs"
            )
        self.net = net._model.requires_grad_(False).eval()
        self.x_mean, self.x_std, self.y_mean, self.y_std = net._x_mean, net._x_std, net._y_mean, net._y_std
        self.v_taps, self.u_taps, self.u_stride = net.hist_qdot, len(net._u_buf), net.u_stride
        self.observation_dim = 4 + 4 * len(range(0, self.v_taps, 2)) + 3 * net.hist_u + 13
        self.full_speed = torch.ones(3, device=self.device)
        self.joint_speeds = (
            self._joint_speeds()
        )  # at fully open valves, shape [3, 2] = (retract, extend) [rad/s]
        self.full_speed = self.joint_speeds.mean(1)

    def reset(self, q: torch.Tensor, disturb: Disturbances = NOMINAL) -> dict[str, torch.Tensor]:
        """State of machines at rest at angles q [N, 4] rad, with freshly drawn disturbances."""
        n, device = len(q), q.device

        def spread(width, channels):
            return width * (2 * torch.rand(n, channels, device=device) - 1)

        def delay(seconds):
            return torch.randint(round(seconds / DT) + 1, (n,), device=device)

        state = {
            "q": q.clone(),
            "v": torch.zeros_like(q),
            "v_model": torch.zeros_like(q),
            "v_history": torch.zeros(n, self.v_taps, 4, device=device),
            "u_history": torch.zeros(n, self.u_taps, 3, device=device),
            "command_history": torch.zeros(n, self.u_taps, 3, device=device),
            "valve_gain": 1 + spread(disturb.valve_gain, 3),
            "valve_offset": spread(disturb.valve_offset, 3),
            "kick_size": torch.full((n, 1), disturb.kicks, device=device),
            "kick": torch.zeros(n, 3, device=device),
            "joint_speed": torch.nn.functional.pad(1 + spread(disturb.joint_speed, 3), (0, 1), value=1.0),
            "valve_delay": delay(disturb.valve_delay_s),
            # What the sensors report; the newest rows have not arrived yet on machines with a sensor delay.
            "q_measured": q[:, None].expand(n, MAX_DELAY + 1, 4).clone(),
            "v_measured": torch.zeros(n, self.v_taps + MAX_DELAY, 4, device=device),
            "sensor_delay": delay(disturb.sensor_delay_s),
            "gyro_bias": spread(disturb.gyro_bias, 4),
            "gyro_noise": torch.full((n, 1), disturb.gyro_noise, device=device),
            "angle_bias": spread(disturb.angle_bias, 4),
            "failed": torch.zeros(n, dtype=torch.bool, device=device),
        }
        if disturb.contact:
            state |= {
                "digs": torch.rand(n, 1, device=device) < disturb.contact,
                "soil": torch.ones(n, 3, device=device),  # share of its free speed a joint keeps
                "soil_goal": torch.ones(n, 3, device=device),
                "soil_side": torch.zeros(n, 3, device=device),  # direction the soil resists
                "soil_left": 2 * torch.rand(n, 1, device=device),  # until the next change [s]
            }
        return state

    def _dig(self, s: dict[str, torch.Tensor], v: torch.Tensor) -> dict[str, torch.Tensor]:
        """Soil that slows (2 of 5 phases), holds (1 of 10) or only loads the joints, changing at random times."""
        n, device = len(v), v.device
        kind, level = torch.rand(n, 1, device=device), torch.rand(n, 3, device=device)
        goal = torch.where(
            kind < 0.1, 0.3 * level, torch.where(kind < 0.5, 0.3 + 0.7 * level, 0.7 + 0.3 * level)
        )
        seconds = (0.5 * torch.randn(n, 1, device=device).exp()).clamp(0.1, 8.0)
        new = s["soil_left"] <= 0
        goal = torch.where(new, torch.where(s["digs"], goal, 1.0), s["soil_goal"])
        return {
            "soil": s["soil"] + (goal - s["soil"]) * DT / 0.05,
            "soil_goal": goal,
            "soil_side": torch.where(new, v[:, :3].detach().sign(), s["soil_side"]),
            "soil_left": torch.where(new, seconds, s["soil_left"]) - DT,
        }

    def tick(self, s: dict[str, torch.Tensor], u: torch.Tensor, kept: torch.Tensor | None = None):
        """Advance 0.01 s with valve commands u [N, 3]. ``failed`` latches end stops and non-finite predictions.

        ``kept`` [N, 3] is the share of its free speed that each joint keeps under a simulated load.
        """
        rows = torch.arange(len(u), device=u.device)
        commands = push(s["command_history"], u)
        valves = (s["valve_gain"] * commands[rows, s["valve_delay"]] + s["valve_offset"]).clamp(-1, 1)
        u_history = push(s["u_history"], valves)
        v_history = push(s["v_history"], s["v_model"])
        x = torch.cat((s["q"], v_history.flatten(1), u_history[:, :: self.u_stride].flatten(1)), dim=1)
        v_model = s["v_model"] + self.net((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean
        finite = torch.isfinite(v_model).all(1, keepdim=True)
        v_model = torch.where(finite, v_model, 0.0)
        kick = KICK_MEMORY * s["kick"] + (1 - KICK_MEMORY**2) ** 0.5 * torch.randn_like(s["kick"])
        moving = (v_model[:, :3].abs() / (0.05 * self.full_speed)).clamp_max(1)
        kicks = s["kick_size"] * self.full_speed * moving * kick
        v_model = v_model + torch.nn.functional.pad(kicks, (0, 1))
        speed = s["joint_speed"]
        if "soil" in s:
            s = s | self._dig(s, v_model)
            kept = torch.where(v_model[:, :3].detach().sign() == s["soil_side"], s["soil"], 1.0)
        if kept is not None:
            speed = speed * torch.nn.functional.pad(kept, (0, 1), value=1.0)
        free = s["q"] + DT * v_model * speed
        q = torch.minimum(torch.maximum(free, self.kin.limits[:, 0]), self.kin.limits[:, 1])
        v_model = torch.where(q == free, v_model, 0.0)
        v = v_model * speed
        # One gyro per link: the errors of neighbouring joints are correlated.
        link = s["gyro_bias"] + s["gyro_noise"] * torch.randn_like(v)
        error = torch.cat((link[:, 1:] - link[:, :-1], link[:, :1]), dim=1)
        return {
            **s,
            "q": q,
            "v": v,
            "v_model": v_model,
            "v_history": v_history,
            "u_history": u_history,
            "kick": kick,
            "command_history": commands,
            "q_measured": push(s["q_measured"], q + s["angle_bias"]),
            "v_measured": push(s["v_measured"], v + error),
            "failed": s["failed"] | (q != free)[:, :3].any(1) | ~finite[:, 0],
        }

    def measure(self, s: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Latest received joint angles [N, 4] and every second rate sample of the last 0.4 s [N, 21, 4]."""
        rows = torch.arange(len(s["q"]), device=self.device)
        taps = s["sensor_delay"][:, None] + torch.arange(0, self.v_taps, 2, device=self.device)
        return s["q_measured"][rows, s["sensor_delay"]], s["v_measured"][rows[:, None], taps]

    def observe(self, q, rates, command_history, reference, gap, ahead) -> torch.Tensor:
        """Policy inputs from measured state, sent valve commands and the reference motion of the pivot.

        Args:
            q: Joint angles [rad], shape [N, 4].
            rates: Joint rates [rad/s] every 20 ms, newest first, shape [N, 21, 4].
            command_history: Sent valve commands every 10 ms, newest first, shape [N, 61, 3].
            reference: Admitted reference twist [m/s, m/s, rad/s], shape [N, 3].
            gap: Reference pose minus measured pose [m, m, rad], shape [N, 3].
            ahead: Reference twist at the lookahead times minus now, shape [N, L, 3]; zeros hold the reference.
        """
        pose, twist = self.kin.twist(q, rates[:, 0], "pivot")
        sent = command_history[:, :: self.u_stride]
        angle = pose[:, 2:]
        parts = (q, rates.flatten(1), sent.flatten(1), pose[:, :2], angle.sin(), angle.cos())
        return torch.cat((*parts, twist, reference, gap, ahead.flatten(1)), dim=1)

    def covered_poses(self, margin: float) -> torch.Tensor:
        """Valid joint poses [N, 4] rad the actuator network has motion data for, spread evenly."""
        path = self.path / "poses.npy"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; training.train_booms writes it")
        poses = torch.from_numpy(np.load(path)).to(self.device)
        return poses[self.kin.valid(poses, margin)]

    @torch.no_grad()
    def _joint_speeds(self, count: int = 256) -> torch.Tensor:
        """Median steady speeds over random poses."""
        generator = torch.Generator().manual_seed(0)
        poses = self.kin.sample_poses(count, generator=generator)
        valves = torch.tensor([[-1.0, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])
        s = self.reset(poses.repeat(6, 1))
        u = valves.to(self.device).repeat_interleave(count, 0)
        total = torch.zeros(6 * count, 4, device=self.device)
        for k in range(80):
            s = self.tick(s, u)
            total += s["v"].abs() * (k >= 40)
        speed = (total[:, :3] * u.abs()).sum(1) / 40
        return speed.reshape(3, 2, count).median(-1).values
