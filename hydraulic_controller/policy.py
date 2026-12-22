"""The trained valve controller: checkpoint, contract and the run-time loop shared by benchmark and demo."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .core import DT, ROOT, HydraulicPlant, limit_gap, model_fingerprint
from .kinematics import CommandGovernor, ExcavatorKinematics

CONTRACT = "controller_contract.json"
VERSION = 3
OBSERVATION = [
    "q (boom, arm, bucket, carriage pitch)",
    "joint rates every 20 ms from now to -0.4 s",
    "sent valve commands every 30 ms from now to -0.6 s",
    "pivot x, z, sin and cos of the bucket angle",
    "pivot twist",
    "admitted reference twist",
    "reference pose minus pose, at most gap_limit",
    "reference twist at each lookahead time minus now",
]


def portable(path: str | Path) -> str:
    """Path relative to this repository when it lies inside it, so checkpoints survive a move or clone."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


class ControllerPolicy:
    """Deterministic actor with the command governor it was trained behind, for a batch of machines."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu", model: str | Path | None = None):
        """``model`` runs the policy on another actuator network than the one it was trained on."""
        from rsl_rl.models import MLPModel
        from tensordict import TensorDict

        checkpoint = Path(checkpoint).resolve()
        self.contract = json.loads((checkpoint.parent / CONTRACT).read_text())
        if self.contract["version"] != VERSION:
            raise ValueError(
                f"Expected controller contract version {VERSION}, got {self.contract['version']}"
            )
        if self.contract["observation"] != OBSERVATION:
            raise ValueError("This controller was trained with other observations")
        trained_on = ROOT / self.contract["model"]
        if model is None and model_fingerprint(trained_on) != self.contract["model_files"]:
            raise ValueError("The actuator model changed since this controller was trained")
        kin = ExcavatorKinematics(ROOT / self.contract["asset"], device)
        if kin.sha256 != self.contract["asset_sha256"]:
            raise ValueError("The robot asset changed since this controller was trained")
        self.kin, self.plant = kin, HydraulicPlant(kin, model or trained_on)
        self.joint_speeds = torch.tensor(self.contract["joint_speeds_rad_s"], device=device)
        self.governor = CommandGovernor(kin, self.joint_speeds, self.contract["governor_margin"])
        self.decimation = round(100 / self.contract["policy_hz"])
        self.lookahead_s = self.contract["lookahead_s"]
        dummy = TensorDict({"policy": torch.zeros(1, self.contract["observation_dim"], device=device)}, [1])
        self.actor = MLPModel(dummy, {"actor": ["policy"]}, "actor", 3, **self.contract["actor"]).to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.actor.load_state_dict(state["actor_state_dict"])
        self.actor.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, s: dict, reference, gap, ahead=None, **_) -> torch.Tensor:
        """Valve commands that move the bucket edge along a reference.

        Args:
            s: Plant state, for its measurements and the commands sent so far.
            reference: Edge twist [m/s, m/s, rad/s] of the reference, shape [N, 3].
            gap: Reference pose minus measured pose of the edge [m, m, rad], shape [N, 3].
            ahead: Reference twist at ``lookahead_s`` from now minus now, shape [N, L, 3]; by default it holds.
        """
        q, rates = self.plant.measure(s)
        command, _ = self.governor(q, rates[:, 0], self.kin.tip_to_pivot(q, reference))
        gap = limit_gap(self.kin.tip_to_pivot(q, gap), self.contract["gap_limit"])
        if ahead is None:
            ahead = reference.new_zeros(len(reference), len(self.lookahead_s), 3)
        observation = self.plant.observe(q, rates, s["command_history"], command, gap, ahead)
        return torch.tanh(self.actor.mlp(self.actor.obs_normalizer(observation))[:, :3])


class JointPID:
    """The robot's joint-space position PID (gains from its control_config.yaml), as a baseline."""

    def __init__(self, kin: ExcavatorKinematics, model: str | Path | None = None, policy_hz: int = 100):
        self.kin = kin
        self.plant = HydraulicPlant(kin, model) if model else HydraulicPlant(kin)
        self.joint_speeds = self.plant.joint_speeds
        self.decimation, self.lookahead_s = 100 // policy_hz, (0.05,)
        self.kp, self.ki = (torch.tensor(g, device=kin.device) for g in ([10.0, 10.0, 5.0], [0.4, 0.4, 0.25]))
        self.integral = 0.0

    def __call__(self, s: dict, reference, gap, ahead=None, q_ref=None) -> torch.Tensor:
        error = q_ref - self.plant.measure(s)[0][:, :3]
        self.integral = (self.integral + self.ki * error * self.decimation * DT).clamp(-1, 1)
        return (self.kp * error + self.integral).clamp(-1, 1)


def write_contract(
    directory: Path, env, actor: dict, smooth_range: tuple[float, float] | None = None
) -> None:
    """Record everything needed to run a checkpoint of ``env``: units m, rad, s; valves in [-1, 1].

    ``smooth_range`` is the benchmarked speed range [mm/s] of ``best.pt``, within which the demo cruises.
    """
    from .sensors import SENSOR_CONTRACT

    contract = {
        "version": VERSION,
        "policy_hz": env.cfg.policy_hz,
        "model": portable(env.cfg.model),
        "model_files": model_fingerprint(env.cfg.model),
        "asset": portable(env.cfg.asset),
        "asset_sha256": env.kin.sha256,
        "sensors": SENSOR_CONTRACT,
        "tracked_point": "bucket pivot, arm joints only",
        "observation_dim": env.get_observations()["policy"].shape[1],
        "observation": OBSERVATION,
        "lookahead_s": [round(tap * env.dt, 2) for tap in env.taps],
        "action": "valves = tanh(output)",
        "joint_speeds_rad_s": env.joint_speeds.tolist(),
        "governor_margin": env.cfg.governor_margin,
        "gap_limit": list(env.gap_limit),
        "smooth_range_mm_s": smooth_range,
        "actor": actor,
    }
    (directory / CONTRACT).write_text(json.dumps(contract, indent=2) + "\n")


DEFAULT_CHECKPOINT = ROOT / "models/controller/model.pt"
