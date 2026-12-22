"""Constant-speed circles: how evenly, how accurately and with how much valve motion does a controller move?

The reference runs around a circle at constant speed with the bucket angle held. Every speed is tested at several
places, in both directions, on the nominal machine and on machines with randomly drawn disturbances. Sensor noise is
always on.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .core import DT, NOMINAL, Disturbances
from .kinematics import ACCELERATION, pivot_joint_rates, wrap_angle


@dataclass(frozen=True)
class BenchmarkCfg:
    speeds_mm_s: tuple[float, ...] = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100)
    radius: float = 0.05  # [m]
    places: int = 16
    seconds: float = 9.0
    settle_s: float = 2.0
    seed: int = 7


METRICS = {
    "ripple_pct": "RMS deviation of the speed along the path from the requested speed, % of it",
    "accel_mm_s2": "RMS change of the velocity error over 50 ms",
    "speed_ratio": "mean speed along the path / requested speed",
    "path_rms_mm": "RMS distance to the circle",
    "path_max_mm": "largest distance to the circle",
    "travel_per_s": "summed valve travel, full strokes per second",
    "reversals_per_s": "valve direction changes larger than 0.02, summed over valves",
    "pitch_max_deg": "largest bucket angle error",
    "failed": "share of runs that hit an end stop or collided",
}
# One number to rank controllers: smooth motion first, then position, valve travel and bucket angle. 1.0 = 10 %
# ripple, 50 mm/s^2, 4 mm, 0.5 strokes/s and 3 degrees at every speed; failures cost 10.
SCORE = {
    "ripple_pct": 0.35 / 10,
    "accel_mm_s2": 0.15 / 50,
    "path_rms_mm": 0.2 / 4,
    "travel_per_s": 0.2 / 0.5,
    "pitch_max_deg": 0.1 / 3,
    "failed": 10.0,
}


def circles(plant, cfg: BenchmarkCfg):
    """Centers and joint poses of fixed circles, reachable all the way around, where the model has motion data."""
    kin, generator = plant.kin, torch.Generator().manual_seed(cfg.seed)
    poses = plant.covered_poses(0.15)
    poses = poses[torch.randperm(len(poses), generator=generator)[:600].to(poses.device)]
    centers, _ = kin.pose_jacobian(poses)
    angle = torch.arange(12, device=kin.device) * math.tau / 12
    ring = torch.stack((angle.cos(), angle.sin(), 0 * angle), 1) * (cfg.radius + 0.01)
    targets = (centers[:, None] + ring).reshape(-1, 3)
    _, reached = kin.inverse(targets, poses.repeat_interleave(12, 0))
    good = reached.reshape(-1, 12).all(1).nonzero().flatten()[: cfg.places]
    if len(good) < cfg.places:
        raise RuntimeError(f"Only {len(good)} reachable circles")
    return centers[good], poses[good]


@torch.no_grad()
def run(
    controller, disturbances: Disturbances, cfg: BenchmarkCfg = BenchmarkCfg(), keep: bool = False
) -> list[dict]:
    """Per-run metrics for every speed x place x direction; ``keep`` also returns the traces."""
    plant, kin, device = controller.plant, controller.plant.kin, controller.plant.device
    centers, seeds = circles(plant, cfg)
    speeds = torch.tensor(cfg.speeds_mm_s, device=device) / 1000
    index = torch.cartesian_prod(
        torch.arange(len(speeds)), torch.arange(cfg.places), torch.tensor([0, 1])
    ).to(device)
    speed, center, turn = speeds[index[:, 0]], centers[index[:, 1]], 1.0 - 2 * index[:, 2]
    phase = index[:, 1] * math.tau * 0.618

    def reference(t: float):
        """Pose [N, 3] and twist [N, 3] at time t, accelerating from rest along the circle."""
        ramp = speed / ACCELERATION
        now = torch.full_like(speed, t)
        rate = speed * (now / ramp).clamp_max(1)
        path = torch.where(now < ramp, 0.5 * ACCELERATION * now.square(), speed * (now - ramp / 2))
        a = phase + turn * path / cfg.radius
        out = torch.stack((a.cos(), a.sin(), 0 * a), 1)
        along = turn[:, None] * torch.stack((-a.sin(), a.cos(), 0 * a), 1)
        return center + cfg.radius * out, rate[:, None] * along

    ticks = round(cfg.seconds / DT)
    q, ok = kin.inverse(reference(0.0)[0], seeds[index[:, 1]], 60)
    # Joint angles along the way, for joint-space controllers and to tell which runs the arm is fast enough for.
    q_refs, need = [q], torch.zeros(len(q), device=device)
    for k in range(ticks):
        pose, twist = reference(k * DT)
        q_refs.append(kin.inverse(pose, q_refs[-1], 2)[0])
        rates = pivot_joint_rates(kin.pose_jacobian(q_refs[-1], "pivot")[1], twist)
        limits = torch.where(rates < 0, controller.joint_speeds[:, 0], controller.joint_speeds[:, 1])
        need = torch.maximum(need, (rates.abs() / limits).amax(1))

    with torch.random.fork_rng(devices=[device] if device != "cpu" else []):
        torch.manual_seed(cfg.seed)
        s = plant.reset(q, disturbances)
        u = torch.zeros(len(q), 3, device=device)
        poses, twists, refs, valves = [], [], [], []
        failed = ~ok
        for k in range(ticks):
            pose_ref, twist_ref = reference(k * DT)
            if k % controller.decimation == 0:
                pose, _ = kin.pose_jacobian(plant.measure(s)[0])
                gap = torch.cat((pose_ref[:, :2] - pose[:, :2], wrap_angle(pose_ref[:, 2:] - pose[:, 2:])), 1)
                ahead = [reference(k * DT + t)[1] - twist_ref for t in controller.lookahead_s]
                u = controller(s, twist_ref, gap, torch.stack(ahead, 1), q_ref=q_refs[k][:, :3])
            s = plant.tick(s, u)
            failed = failed | s["failed"] | kin.colliding(s["q"])
            pose, twist = kin.twist(s["q"], s["v"])
            for log, value in zip((poses, twists, refs, valves), (pose, twist, twist_ref, u)):
                log.append(value)
    pose, twist, ref, u = (torch.stack(x)[round(cfg.settle_s / DT) :] for x in (poses, twists, refs, valves))
    seconds = len(u) * DT
    along = (twist[..., :2] * ref[..., :2]).sum(-1) / speed
    error = twist[..., :2] - ref[..., :2]
    distance = (pose[..., :2] - center[:, :2]).norm(dim=-1) - cfg.radius
    values = {
        "ripple_pct": 100 * (along / speed - 1).square().mean(0).sqrt(),
        "accel_mm_s2": 1000 * ((error[5:] - error[:-5]).norm(dim=-1) / 0.05).square().mean(0).sqrt(),
        "speed_ratio": along.mean(0) / speed,
        "path_rms_mm": 1000 * distance.square().mean(0).sqrt(),
        "path_max_mm": 1000 * distance.abs().amax(0),
        "travel_per_s": u.diff(dim=0).abs().sum((0, 2)) / seconds,
        "reversals_per_s": _reversals(u) / seconds,
        "pitch_max_deg": wrap_angle(pose[..., 2] - center[:, 2]).abs().amax(0).rad2deg(),
        "failed": failed.float(),
        "need": need,
    }
    rows = [
        {"speed_mm_s": cfg.speeds_mm_s[int(i)], "place": int(p), "clockwise": bool(d)}
        | {key: float(value[n]) for key, value in values.items()}
        for n, (i, p, d) in enumerate(index.tolist())
    ]
    if keep:
        return rows, {"pose": pose, "twist": twist, "ref": ref, "u": u, "center": center, "need": need}
    return rows


def _reversals(u: torch.Tensor, threshold: float = 0.02) -> torch.Tensor:
    """Turning points of each valve signal [T, N, 3], ignoring wiggles below ``threshold``."""
    extreme, heading = u[0].clone(), torch.zeros_like(u[0])
    count = torch.zeros_like(u[0])
    for value in u[1:]:
        moved = value - extreme
        turned = (moved.abs() > threshold) & (moved.sign() != heading)
        count += turned & (heading != 0)
        heading = torch.where(turned, moved.sign(), heading)
        extreme = torch.where(turned | (moved * heading > 0), value, extreme)
    return count.sum(1)


def summarize(rows: list[dict]) -> list[dict]:
    """Means per speed over the runs the arm is fast enough for (within 80 % of its full-valve joint speeds)."""
    table = []
    for speed in sorted({row["speed_mm_s"] for row in rows}):
        every = [row for row in rows if row["speed_mm_s"] == speed]
        used = [row for row in every if row["need"] <= 0.8]
        if used:
            means = {key: sum(row[key] for row in used) / len(used) for key in METRICS}
            table.append(
                {"speed_mm_s": speed, "runs": len(used), "reachable": len(used) / len(every)} | means
            )
    return table


def score(table: list[dict]) -> float:
    """Mean of :data:`SCORE` over speeds; lower is better."""
    return sum(weight * row[key] for row in table for key, weight in SCORE.items()) / len(table)


def smooth_range(table: list[dict], tolerance: float = 1.5) -> tuple[float, float] | None:
    """Slowest and fastest speed [mm/s] of the longest run of speeds with nearly the least ripple of all speeds."""
    usable = [row for row in table if row["reachable"] >= 0.25 and row["failed"] == 0]
    if not usable:
        return None
    limit = tolerance * min(row["ripple_pct"] for row in usable)
    best, current = [], []
    for row in table:
        current = [*current, row["speed_mm_s"]] if row in usable and row["ripple_pct"] <= limit else []
        best = max(best, current, key=len)
    return best[0], best[-1]


def evaluate(controller, cfg: BenchmarkCfg = BenchmarkCfg()) -> dict:
    """Benchmark on the nominal and on disturbed machines; ``score`` averages both."""
    noise_only = replace(NOMINAL, gyro_noise=Disturbances().gyro_noise)
    tables = {"nominal": summarize(run(controller, noise_only, cfg))}
    tables["disturbed"] = summarize(run(controller, Disturbances(), cfg))
    return {
        "score": sum(score(table) for table in tables.values()) / len(tables),
        "smooth_range_mm_s": smooth_range(tables["disturbed"]),
        "config": asdict(cfg),
        "tables": tables,
    }


def format_table(table: list[dict]) -> str:
    keys = ["speed_mm_s", "runs", *METRICS]
    lines = ["  ".join(f"{key[:11]:>11}" for key in keys)]
    lines += ["  ".join(f"{row[key]:>11.3g}" for key in keys) for row in table]
    return "\n".join(lines)


def save(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
