"""Shared, simulator-independent hydraulic recurrence and policy observations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from actuators import HydraulicActuatorNet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/actuator"
DEFAULT_ASSET = ROOT / "assets/excavator_bucket_rocking.usd"
JOINT_NAMES = ["revolute_lift", "revolute_tilt", "revolute_tool", "revolute_carriage_pitch"]
HOME = [-0.5498, 1.2549, -0.7540, 0.0]
CONTRACT_VERSION = 2
MAX_ACTION_DELAY_STEPS = 3
OBSERVATION_FIELDS = [
    "q",
    "current_and_past_v_every_20ms",
    "past_commanded_u",
    "tip_xz",
    "sin_pitch",
    "cos_pitch",
    "arm_tip_twist",
    "admitted_command",
    "command_minus_arm_tip_twist",
]


@dataclass
class ControllerSettings:
    """Shared timing and command bounds, in seconds, meters and radians."""

    dt: float = 0.01
    decimation: int = 5
    speed_max: float = 0.12
    pitch_rate_max: float = 0.3
    joint_margin: float = 0.06
    lookahead: float = 0.8
    velocity_limit: float = 2.0

    def __post_init__(self):
        if self.dt != 0.01:
            raise ValueError("This controller contract requires 100 Hz hydraulics")
        if isinstance(self.decimation, bool) or not isinstance(self.decimation, int) or self.decimation < 1:
            raise ValueError("Policy decimation must be a positive integer")
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError("Controller settings must be finite and positive")

    @property
    def policy_dt(self) -> float:
        """Policy period [s]."""
        return self.dt * self.decimation

    @property
    def policy_hz(self) -> float:
        """Policy update rate [Hz]."""
        return 1.0 / self.policy_dt


def sha256(path: Path) -> str:
    """Fingerprint a model or geometry file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable_path(path: Path) -> str:
    """Store a path inside this repository relative to its root, so checkpoints survive a move or clone."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def resolve_path(value: str | Path) -> Path:
    """Resolve a stored contract path; relative paths are taken from this repository's root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def model_fingerprint(model: Path) -> dict[str, str]:
    """Fingerprint all files which determine hydraulic inference."""
    return {
        name: sha256(Path(model) / name)
        for name in (
            "model_meta.json",
            "mlp_state_dict.pt",
            "x_mean.npy",
            "x_std.npy",
            "y_mean.npy",
            "y_std.npy",
        )
    }


class HydraulicModelBatch:
    """Frozen actuator with independent histories for a batch of environments."""

    def __init__(self, model: str | Path, count: int, device: str, dt: float = 0.01):
        self.path = Path(model).resolve()
        self.meta = json.loads((self.path / "model_meta.json").read_text())
        if self.meta.get("simulation_joint_names") != JOINT_NAMES:
            raise ValueError("Controller requires boom/arm/bucket/carriage-pitch motion channels")
        source = HydraulicActuatorNet(self.path, device=device, sim_dt=dt)
        if source.num_commands != 3:
            raise ValueError("Controller requires three hydraulic valve channels")
        self.source = source
        self.net = source._model.requires_grad_(False).eval()
        self.q_history = torch.zeros(count, source.hist_q, 4, device=device)
        self.v_history = torch.zeros(count, len(source._qdot_buf), 4, device=device)
        self.u_history = torch.zeros(count, len(source._u_buf), 3, device=device)
        self.primed = torch.zeros(count, dtype=torch.bool, device=device)

    def reset(self, ids: torch.Tensor) -> None:
        """Clear only the specified environment histories."""
        self.q_history[ids] = 0
        self.v_history[ids] = 0
        self.u_history[ids] = 0
        self.primed[ids] = False

    @torch.no_grad()
    def predict(self, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Predict next velocity [rad/s] from q [rad], v [rad/s], valves [-1, 1]."""
        for history, current in ((self.q_history, q), (self.v_history, v), (self.u_history, u)):
            history[:, 1:] = history[:, :-1].clone()
            history[:, 0] = current
        self.q_history[~self.primed] = q[~self.primed, None, :]
        self.primed[:] = True
        src = self.source
        features = []
        if src._has_q:
            features.append(self.q_history.flatten(1))
        if src.hist_qdot:
            features.append(self.v_history[:, :: src.qdot_stride].flatten(1))
        features.append(self.u_history[:, :: src.u_stride].flatten(1))
        x = torch.cat(features, dim=1)
        prediction = self.net((x - src._x_mean) / src._x_std) * src._y_std + src._y_mean
        return v + prediction if src.target_mode == "delta_velocity" else prediction


class MixedModelBatch(HydraulicModelBatch):
    """Several actuator networks behind one batch: environment ``i`` always runs model ``i % len(models)``.

    The histories stay shared, so every model must use the same input layout as the first one (checked). Training
    against several twins keeps a policy from fitting one network's quirks; the first model stays the reference
    for observations and the checkpoint contract.
    """

    def __init__(self, models, count: int, device: str, dt: float = 0.01):
        super().__init__(models[0], count, device, dt)
        self.paths = [Path(m).resolve() for m in models]
        self.sources, self.nets = [self.source], [self.net]
        layout = ("hist_q", "hist_qdot", "hist_u", "qdot_stride", "u_stride", "target_mode", "_has_q")
        for model in models[1:]:
            other = HydraulicModelBatch(model, 1, device, dt)
            if any(getattr(other.source, key) != getattr(self.source, key) for key in layout):
                raise ValueError(f"{model} uses a different input layout than {models[0]}")
            if other.meta.get("simulation_joint_names") != self.meta.get("simulation_joint_names"):
                raise ValueError(f"{model} drives different joints than {models[0]}")
            self.sources.append(other.source)
            self.nets.append(other.net)
        self.group = torch.arange(count, device=device) % len(models)

    @torch.no_grad()
    def predict(self, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``HydraulicModelBatch.predict``, with each environment's own network."""
        for history, current in ((self.q_history, q), (self.v_history, v), (self.u_history, u)):
            history[:, 1:] = history[:, :-1].clone()
            history[:, 0] = current
        self.q_history[~self.primed] = q[~self.primed, None, :]
        self.primed[:] = True
        src = self.source
        features = []
        if src._has_q:
            features.append(self.q_history.flatten(1))
        if src.hist_qdot:
            features.append(self.v_history[:, :: src.qdot_stride].flatten(1))
        features.append(self.u_history[:, :: src.u_stride].flatten(1))
        x = torch.cat(features, dim=1)
        prediction = torch.empty_like(v)
        for k, (source, net) in enumerate(zip(self.sources, self.nets)):
            rows = self.group == k
            prediction[rows] = (
                net((x[rows] - source._x_mean) / source._x_std) * source._y_std + source._y_mean
            )
        return v + prediction if src.target_mode == "delta_velocity" else prediction


class DeadbandGate:
    """Extra spool dead time when a valve opens from a re-centered spool or reverses through center.

    A closed spool must first cross the valve's deadband (overlap) before oil flows: on the machine the joint
    starts moving 110-130 ms after a command from closed, but only 50-90 ms after a further opening. The
    learned actuators get the closed-to-open onset partly wrong, so ``ticks`` [count, 3, 2] holds per joint
    and direction (-, +) how many 100 Hz ticks an opening command stays at zero. The spool counts as re-centered
    after ``min_closed`` ticks at |u| < ``closed``; reopening the same way sooner, or an open valve, is untouched
    (on the recordings this keeps the 10-30 s rollout error at the ungated level). All zeros is the identity.
    """

    STATE = ("wait", "sign", "closed_for")

    def __init__(self, count: int, device: str, closed: float = 0.03, min_closed: int = 10):
        self.ticks = torch.zeros(count, 3, 2, dtype=torch.long, device=device)
        self.wait = torch.zeros(count, 3, dtype=torch.long, device=device)
        self.sign = torch.zeros(count, 3, dtype=torch.long, device=device)  # open direction, 0 = re-centered
        self.closed_for = torch.zeros(count, 3, dtype=torch.long, device=device)
        self.closed, self.min_closed = closed, min_closed

    def reset(self, ids: torch.Tensor) -> None:
        self.wait[ids] = 0
        self.sign[ids] = 0
        self.closed_for[ids] = 0

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        closed = u.abs() < self.closed
        sign = torch.where(u > 0, 1, -1)
        self.closed_for = torch.where(closed, self.closed_for + 1, 0)
        opening = ~closed & (sign != self.sign)
        self.wait = torch.where(opening, self.wait + 1, 0)
        need = torch.gather(self.ticks, 2, (sign > 0).long()[..., None])[..., 0]
        opened = opening & (self.wait > need)
        recentered = closed & (self.closed_for >= self.min_closed)
        self.sign = torch.where(recentered, 0, torch.where(opened, sign, self.sign))
        self.wait = torch.where(opened, 0, self.wait)
        return torch.where(opening & ~opened, 0.0, u)


class LoadGate:
    """Pressure-limited valve flow under external load: each arm joint moves at ``sqrt(1 - rho)`` x its free speed.

    A valve meters flow through an orifice, so flow falls as sqrt(supply - load pressure) and stops when the
    load reaches the relief pressure. ``rho`` is the external joint load [N m] opposing the model's flow
    direction as a fraction of the stall torque ``stall`` [count, 3, 2] per joint and direction (-, +). It
    follows a rising load at once and decays over ``lag`` [s] (oil compressibility), a bounded release ramp. An aiding load may speed the joint
    up to ``max_boost``. The actuator network never sees the load and keeps its free-motion history, so any
    contact leaves it inside its training data and the speed stays within [0, max_boost] x the free speed.
    Infinite stall (the default) or zero load is the identity.
    """

    STATE = ("rho",)

    def __init__(self, count: int, device: str, eps: float = 0.02):
        self.stall = torch.full((count, 3, 2), math.inf, device=device)
        self.lag = torch.full((count, 1), 0.03, device=device)  # [count, 1]: assign with lag[ids, 0]
        self.max_boost = torch.ones(count, 1, device=device)  # [count, 1]
        self.rho = torch.zeros(count, 3, device=device)
        self.eps = eps  # [rad/s]: flow direction without dividing by a near-zero velocity

    def reset(self, ids: torch.Tensor) -> None:
        self.rho[ids] = 0

    def __call__(self, load: torch.Tensor, velocity: torch.Tensor, dt: float) -> torch.Tensor:
        """Speed factor [count, 3] for arm joint loads [N m] and free model velocities [rad/s]."""
        direction = torch.tanh(velocity / self.eps)
        if not (
            torch.isfinite(load).all()
            and (self.stall > 0).all()
            and (self.lag >= 0).all()
            and (self.max_boost >= 1).all()
        ):
            raise ValueError("LoadGate needs finite load, stall > 0 (inf = off), lag >= 0 and max_boost >= 1")
        stall = torch.gather(self.stall, 2, (velocity > 0).long()[..., None])[..., 0]
        target = torch.maximum(-load * direction / stall, 1 - self.max_boost**2)
        target = target.clamp(max=1.0)
        # Fast attack, slow release: pressure rises with the load, flow recovers over ``lag``. A lagged rise
        # would let the joint coast into a stiff obstacle at full speed for the whole lag.
        self.rho = torch.maximum(target, self.rho + dt / (self.lag + dt) * (target - self.rho))
        return (1 - self.rho).clamp_min(0).sqrt()  # rho <= 1; the clamp only absorbs float rounding


class HydraulicPlant:
    """Authoritative learned state, shared by training, benchmark and Isaac playback.

    The policy commands ``u_cmd``. The actuator model receives ``u``, which may differ by a hidden per-environment
    valve gain, offset and transport delay (all identity by default). Observations only expose ``u_cmd``, as on
    the real machine where the controller knows what it sent, not what the spool did.

    ``speed_scale`` multiplies the model's joint velocities before integration, while the network keeps its own
    unscaled history. It emulates the measured model-vs-machine speed spread without leaving the model's data range.

    ``load`` [count, 3] is the external generalized torque on boom/arm/bucket [N m] (``J^T w`` of a bucket
    wrench), set by the caller before each ``step``; ``load_gate`` turns it into a speed factor (``LoadGate``).

    ``extra_models`` spreads the environments over further actuator networks (see ``MixedModelBatch``).
    ``tracked_point`` picks the point whose twist is observed and tracked (``kinematics.TRACKED_POINTS``).
    """

    # Everything that defines an environment's motion and its histories (see ``copy_state``).
    STATE = (
        "q",
        "v",
        "_v_model",
        "u",
        "u_cmd",
        "u_cmd_history",
        "_queue",
        "latched",
        "load",
        "_gate_history",
    )

    def __init__(
        self,
        model: str | Path,
        kinematics,
        count: int,
        device: str,
        settings: ControllerSettings | None = None,
        extra_models: tuple = (),
        tracked_point: str = "tip",
    ):
        from .kinematics import TRACKED_POINTS

        if tracked_point not in TRACKED_POINTS:
            raise ValueError(f"unknown tracked point {tracked_point!r}")
        self.settings = settings or ControllerSettings()
        self.tracked_point = tracked_point
        self.device = device
        self.count = count
        self.kinematics = kinematics
        if extra_models:
            self.model = MixedModelBatch([model, *extra_models], count, device, self.settings.dt)
        else:
            self.model = HydraulicModelBatch(model, count, device, self.settings.dt)
        self.q = torch.tensor(HOME, device=device).repeat(count, 1)
        self.v = torch.zeros_like(self.q)
        self._v_model = torch.zeros_like(self.q)
        self.speed_scale = torch.ones_like(self.q)
        self.u = torch.zeros(count, 3, device=device)
        self.u_cmd = torch.zeros_like(self.u)
        self.u_cmd_history = torch.zeros_like(self.model.u_history)
        self.valve_gain = torch.ones_like(self.u)
        self.valve_offset = torch.zeros_like(self.u)
        self.action_delay = torch.zeros(count, dtype=torch.long, device=device)
        self._queue = torch.zeros(count, MAX_ACTION_DELAY_STEPS + 1, 3, device=device)
        self._rows = torch.arange(count, device=device)
        self.latched = torch.zeros(count, 3, dtype=torch.int8, device=device)
        self.deadband = DeadbandGate(count, device)  # hidden like the valve gain; identity by default
        self.load = torch.zeros(count, 3, device=device)
        self.load_gate = LoadGate(count, device)  # identity until stall torques are set
        self._gate_history = torch.ones_like(self.model.v_history)  # speed factor of each past step
        self.invalid = torch.zeros(count, dtype=torch.bool, device=device)
        self.limit_hit = self.invalid.clone()
        self.velocity_clipped = self.invalid.clone()
        self.steps = 0

    def reset(self, ids: torch.Tensor, q: torch.Tensor | None = None) -> None:
        """Reset selected environments to q [rad] at rest with neutral valve histories."""
        self.q[ids] = torch.tensor(HOME, device=self.device) if q is None else q
        self.v[ids] = 0
        self._v_model[ids] = 0
        self.u[ids] = 0
        self.u_cmd[ids] = 0
        self.u_cmd_history[ids] = 0
        self._queue[ids] = 0
        self.latched[ids] = 0
        self.deadband.reset(ids)
        self.load[ids] = 0
        self.load_gate.reset(ids)
        self._gate_history[ids] = 1
        self.invalid[ids] = False
        self.limit_hit[ids] = False
        self.velocity_clipped[ids] = False
        self.model.reset(ids)

    def copy_state(self, ids: torch.Tensor, source: HydraulicPlant, rows: torch.Tensor) -> None:
        """Continue environments ``ids`` from ``source``'s ``rows``: pose, motion and all histories.

        Hidden perturbations stay this plant's own; the velocity is rescaled by this plant's ``speed_scale``.
        """
        for name in self.STATE:
            getattr(self, name)[ids] = getattr(source, name)[rows]
        for name in DeadbandGate.STATE:
            getattr(self.deadband, name)[ids] = getattr(source.deadband, name)[rows]
        for name in LoadGate.STATE:
            getattr(self.load_gate, name)[ids] = getattr(source.load_gate, name)[rows]
        for name in ("q_history", "v_history", "u_history", "primed"):
            getattr(self.model, name)[ids] = getattr(source.model, name)[rows]
        self.v[ids] = self._v_model[ids] * self.speed_scale[ids] * self._gate_history[ids, 0]
        for flag in (self.invalid, self.limit_hit, self.velocity_clipped):
            flag[ids] = False

    def begin_action(self, actions: torch.Tensor) -> None:
        """Map unconstrained policy actions to normalized valve commands with tanh."""
        self.invalid |= ~torch.isfinite(actions).all(dim=1)
        self.u_cmd.copy_(torch.tanh(torch.nan_to_num(actions)))
        self.limit_hit.zero_()
        self.velocity_clipped.zero_()

    @torch.no_grad()
    def step(self) -> None:
        """Advance exactly one hydraulic timestep [0.01 s]."""
        cfg = self.settings
        self._queue[:, 1:] = self._queue[:, :-1].clone()
        self._queue[:, 0] = self.u_cmd
        delayed = self._queue[self._rows, self.action_delay]
        self.u.copy_(self.deadband((self.valve_gain * delayed + self.valve_offset).clamp(-1.0, 1.0)))
        self.u_cmd_history[:, 1:] = self.u_cmd_history[:, :-1].clone()
        self.u_cmd_history[:, 0] = self.u_cmd
        model_velocity = self.model.predict(self.q, self._v_model, self.u)
        finite = torch.isfinite(model_velocity).all(dim=1)
        self.invalid |= ~finite
        model_velocity = torch.where(finite[:, None], model_velocity, 0.0)
        self.velocity_clipped |= (model_velocity.abs() > cfg.velocity_limit).any(dim=1)
        model_velocity = model_velocity.clamp(-cfg.velocity_limit, cfg.velocity_limit)
        limits = self.kinematics.limits
        # Vectorized equivalent of the demo's EndStopGuard, including arrival/reversal semantics.
        pushing = torch.where(self.u > 0.05, 1, torch.where(self.u < -0.05, -1, 0))
        self.latched[self.latched != pushing] = 0
        lower = (self.q[:, :3] <= limits[:3, 0] + 1e-6) & (pushing == -1)
        upper = (self.q[:, :3] >= limits[:3, 1] - 1e-6) & (pushing == 1)
        self.latched[lower] = -1
        self.latched[upper] = 1
        model_velocity[:, :3] = torch.where(self.latched != 0, 0.0, model_velocity[:, :3])
        # The gate scales only the physical motion; the network keeps the free velocity as its history.
        self._gate_history[:, 1:] = self._gate_history[:, :-1].clone()
        self._gate_history[:, 0, :3] = self.load_gate(self.load, model_velocity[:, :3], cfg.dt)
        velocity = model_velocity * self.speed_scale * self._gate_history[:, 0]
        proposed = self.q + cfg.dt * velocity
        self.latched[(proposed[:, :3] < limits[:3, 0]) & (pushing == -1)] = -1
        self.latched[(proposed[:, :3] > limits[:3, 1]) & (pushing == 1)] = 1
        clamped = proposed.clamp(limits[:, 0], limits[:, 1])
        hit = clamped != proposed
        self.limit_hit |= hit.any(dim=1)
        self.v.copy_(torch.where(hit, 0.0, velocity))
        self._v_model.copy_(torch.where(hit, 0.0, model_velocity))
        self.q.copy_(clamped)
        self.steps += 1

    def tip_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return tip pose [m, m, rad] and the tip twist [m/s, m/s, rad/s] driven by the three arm joints.

        Carriage pitch is excluded: rocking cannot be controlled through the valves, so it is not tracked.
        Evaluation and operator interfaces always use the tip, regardless of the policy's tracking point.
        """
        pose, jacobian = self.kinematics.pose_jacobian(self.q)
        twist = torch.einsum("nij,nj->ni", jacobian[:, :, :3], self.v[:, :3])
        return pose, twist

    def tracking_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose and arm-driven twist at the policy's internal tracking point, for observations and rewards."""
        if self.tracked_point == "tip":
            return self.tip_state()
        pose, jacobian = self.kinematics.pose_jacobian(self.q, self.tracked_point)
        twist = torch.einsum("nij,nj->ni", jacobian[:, :, :3], self.v[:, :3])
        return pose, twist

    def velocity_history(self, ids=slice(None)) -> torch.Tensor:
        """Physical velocities [rad/s], newest first, aligned with the model's velocity history."""
        # Model history ends at the previous step's input velocity. Prepend the current velocity.
        past = self.model.v_history[ids, :-1] * self.speed_scale[ids, None] * self._gate_history[ids, 1:]
        return torch.cat((self.v[ids, None], past), dim=1)

    def observe(self, command: torch.Tensor) -> torch.Tensor:
        """Build causal policy observations; command is [m/s, m/s, rad/s]."""
        from .observations import assemble_observation

        return assemble_observation(
            self.q,
            self.velocity_history(),
            self.u_cmd_history,
            self.model.source.u_stride,
            self.kinematics,
            command,
            self.tracked_point,
        )

    def contract(self) -> dict:
        """Describe all runtime assumptions needed to interpret a checkpoint."""
        return {
            "version": CONTRACT_VERSION,
            "settings": asdict(self.settings),
            "policy_hz": self.settings.policy_hz,
            "model_path": portable_path(self.model.path),
            "model_files": model_fingerprint(self.model.path),
            **(
                {"extra_model_paths": [portable_path(path) for path in self.model.paths[1:]]}
                if isinstance(self.model, MixedModelBatch)
                else {}
            ),
            "asset_path": portable_path(self.kinematics.path),
            "asset_sha256": sha256(self.kinematics.path),
            "joint_names": JOINT_NAMES,
            "tip_path": "/excavator/bucket/ee_tip",
            "command_frame": "lower_carriage_XZ_pitch_about_positive_Y",
            "tracked_twist": "arm_joints_only",
            "action_transform": "tanh",
            "observation_dim": self.observe(self.u * 0).shape[1],
            "observation_fields": [field.replace("tip", self.tracked_point) for field in OBSERVATION_FIELDS],
            "tracked_point": self.tracked_point,
        }


@torch.no_grad()
def measure_joint_speed_limits(
    model: str | Path, kinematics, poses: torch.Tensor, settings: ControllerSettings | None = None
) -> torch.Tensor:
    """Median steady joint speed [rad/s] at full valve opening, shape [3, 2] = (negative, positive) per joint.

    Measured on the nominal actuator model from ``poses`` [rad], so it reflects hydraulic flow saturation (e.g. a
    slow boom-down) rather than valve saturation.
    """
    count, device = len(poses), poses.device
    limits = torch.zeros(3, 2, device=device)
    plant = HydraulicPlant(model, kinematics, count, str(device), settings)
    ids = torch.arange(count, device=device)
    for joint in range(3):
        for column, sign in enumerate((-1.0, 1.0)):
            plant.reset(ids, poses)
            action = torch.zeros(count, 3, device=device)
            action[:, joint] = sign * 5.0
            plant.begin_action(action)
            speeds = []
            for step in range(80):
                plant.step()
                if step >= 40:
                    speeds.append(plant.v[:, joint].abs())
            limits[joint, column] = torch.stack(speeds).mean(0).median()
    return limits


def wrap_angle(value: torch.Tensor) -> torch.Tensor:
    """Wrap angles [rad] to [-pi, pi]."""
    return torch.atan2(torch.sin(value), torch.cos(value))
