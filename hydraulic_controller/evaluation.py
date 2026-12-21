"""Deterministic reduced evaluation of controller checkpoints during training.

The training loop optimizes PPO reward, which is not a task metric. This module runs a reduced
:class:`~hydraulic_controller.benchmark.BenchmarkConfig` (all five plant variants, a subset of held and
trajectory speeds and poses), reuses the deterministic poses and full-valve speed limits across checkpoints,
and scores each checkpoint lexicographically. It also owns the on-disk evaluation log and ``best.json``.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .benchmark import BenchmarkConfig, benchmark_poses, run_held, run_trajectories, summarize
from .core import measure_joint_speed_limits, sha256
from .kinematics import ExcavatorKinematics
from .policy import ControllerPolicy

# All five benchmark plants, one held speed and one trajectory speed at two poses. The held legs and stop
# are shortened to keep periodic evaluation bounded; the steady-state window is still 1.0 s and the stop hold
# is 0.5 s. Speeds, poses and all plant perturbations remain a subset of the full benchmark.
EVALUATION_CONFIG = BenchmarkConfig(
    held_speeds_mm_s=(40.0,),
    trajectory_speeds_mm_s=(60.0,),
    leg_s=1.5,
    stop_s=1.5,
    poses=2,
)

# Lexicographic minimum score, in priority order. Every non-failure component is the worst (maximum)
# median over the per-plant/speed summary rows; non-finite or missing values get NONFINITE_PENALTY.
SCORE_KEYS = (
    "failures",
    "trajectory_ep_max_p90_mm",
    "trajectory_ep_max_mm",
    "trajectory_ep_avg_mm",
    "trajectory_eo_max_deg",
    "held_velocity_rmse_mm_s",
    "held_speed_ratio_error",
    "held_stop_residual_mm_s",
    "held_cross_track_mm_s",
    "held_drift_deg",
    "du_p99",
    "saturation_fraction",
)
NONFINITE_PENALTY = 1e9
SCORE_DESCRIPTION = (
    "Lexicographic minimum in SCORE_KEYS order: (1) total failed held/trajectory conditions, "
    "(2) worst per-plant/speed trajectory tracking errors (ep_max_p90, ep_max, ep_avg, orientation max), "
    "(3) worst held velocity RMSE, speed-ratio error |ratio-1|, stop residual, cross-track error and hold "
    "drift, (4) worst valve chatter du_p99 and saturation fraction. Missing or non-finite metrics are "
    f"penalized as {NONFINITE_PENALTY:g}."
)


@dataclass
class EvaluationContext:
    """Benchmark geometry and speed limits that can be shared by checkpoints from the same run."""

    key: tuple
    kin: ExcavatorKinematics
    poses: torch.Tensor
    limits: torch.Tensor


def _finite_values(rows: list[dict], key: str, transform=None) -> list[float]:
    values = []
    for row in rows:
        if key not in row or row[key] is None:
            continue
        value = float(row[key])
        if not math.isfinite(value):
            continue
        values.append(transform(value) if transform is not None else value)
    return values


def _worst(rows: list[dict], key: str, transform=None) -> float:
    values = _finite_values(rows, key, transform)
    return max(values) if values else NONFINITE_PENALTY


def _failure_count(summary: dict) -> int:
    total = 0
    for family in ("held", "trajectory"):
        for row in summary.get(family, []):
            value = row.get("failures", 0)
            if value is None:
                continue
            number = float(value)
            if math.isfinite(number):
                total += int(number)
    return total


def score_summary(summary: dict) -> dict:
    """Return the documented lexicographic selection score for a ``benchmark.summarize`` result.

    Lower is better. ``key`` is the JSON-serializable list of values in :data:`SCORE_KEYS` order, so two
    scores compare lexicographically with ``score_a["key"] < score_b["key"]``; ``values`` maps the same
    components by name. Failures are summed over all summary rows; every other component is the worst
    (maximum) finite median over the relevant summary rows, with non-finite/missing metrics penalized.
    """
    held = summary.get("held", [])
    trajectories = summary.get("trajectory", [])
    both = held + trajectories
    values = {
        "failures": _failure_count(summary),
        "trajectory_ep_max_p90_mm": _worst(trajectories, "ep_max_p90_mm"),
        "trajectory_ep_max_mm": _worst(trajectories, "ep_max_mm"),
        "trajectory_ep_avg_mm": _worst(trajectories, "ep_avg_mm"),
        "trajectory_eo_max_deg": _worst(trajectories, "eo_max_deg"),
        "held_velocity_rmse_mm_s": _worst(held, "velocity_rmse_mm_s"),
        "held_speed_ratio_error": _worst(held, "speed_ratio", lambda value: abs(value - 1.0)),
        "held_stop_residual_mm_s": _worst(held, "stop_residual_mm_s"),
        "held_cross_track_mm_s": _worst(held, "cross_track_mm_s"),
        "held_drift_deg": _worst(held, "hold_drift_deg"),
        "du_p99": _worst(both, "du_p99"),
        "saturation_fraction": _worst(both, "saturation_fraction"),
    }
    key = [values[name] for name in SCORE_KEYS]
    return {
        "objective": "lexicographic_min",
        "rule": list(SCORE_KEYS),
        "description": SCORE_DESCRIPTION,
        "values": values,
        "key": key,
    }


def evaluation_context_key(policy: ControllerPolicy, cfg: BenchmarkConfig) -> tuple:
    """Identity of the geometry/limits determined by the policy contract and pose count."""
    return (
        str(Path(policy.asset_path).resolve()),
        policy.contract.get("asset_sha256"),
        str(Path(policy.model_path).resolve()),
        tuple(sorted(policy.contract.get("model_files", {}).items())),
        tuple(sorted((name, str(value)) for name, value in asdict(policy.settings).items())),
        policy.tracked_point,
        int(cfg.poses),
    )


def make_evaluation_context(
    policy: ControllerPolicy, cfg: BenchmarkConfig = EVALUATION_CONFIG
) -> EvaluationContext:
    """Build deterministic benchmark poses and full-valve joint speed limits for a policy contract."""
    device = getattr(policy, "device", "cpu")
    kin = ExcavatorKinematics(policy.asset_path, device)
    kin.build_collision_grid()
    poses = benchmark_poses(kin, cfg.poses)
    limits = measure_joint_speed_limits(policy.model_path, kin, poses, policy.settings)
    return EvaluationContext(
        key=evaluation_context_key(policy, cfg),
        kin=kin,
        poses=poses,
        limits=limits,
    )


def _context_for(
    policy: ControllerPolicy,
    cfg: BenchmarkConfig,
    context: EvaluationContext | None,
) -> EvaluationContext:
    if context is None:
        return make_evaluation_context(policy, cfg)
    if isinstance(policy, ControllerPolicy) and context.key != evaluation_context_key(policy, cfg):
        return make_evaluation_context(policy, cfg)
    return context


def _run_evaluation(
    checkpoint: Path,
    policy,
    context: EvaluationContext,
    cfg: BenchmarkConfig,
    started: float,
) -> dict:
    held: list[dict] = []
    trajectories: list[dict] = []
    for plant in cfg.plants:
        held.extend(run_held(policy, context.kin, context.poses, plant, cfg, context.limits))
        rows, _ = run_trajectories(policy, context.kin, context.poses, plant, cfg)
        trajectories.extend(rows)
    summary = summarize(held, trajectories)
    score = score_summary(summary)
    return {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "config": asdict(cfg),
        "joint_speed_limits_rad_s": context.limits.tolist(),
        "held_conditions": len(held),
        "trajectory_conditions": len(trajectories),
        "summary": summary,
        "score": score,
        "elapsed_s": time.perf_counter() - started,
    }


def evaluate_checkpoint(
    checkpoint: str | Path,
    device: str = "cpu",
    cfg: BenchmarkConfig = EVALUATION_CONFIG,
    *,
    policy=None,
    context: EvaluationContext | None = None,
) -> dict:
    """Run the deterministic reduced benchmark on one checkpoint.

    ``policy`` and ``context`` are injectable for tests; both are normally created from ``checkpoint``.
    When a real :class:`ControllerPolicy` is used, a cached ``context`` whose key no longer matches the
    checkpoint contract (model, settings, asset or pose count) is rebuilt automatically.
    """
    started = time.perf_counter()
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    policy = policy if policy is not None else ControllerPolicy(path, device)
    context = _context_for(policy, cfg, context)
    return _run_evaluation(path, policy, context, cfg, started)


class CheckpointEvaluator:
    """Reusable evaluator that keeps poses and speed limits across checkpoints of the same run."""

    def __init__(self, device: str = "cpu", cfg: BenchmarkConfig = EVALUATION_CONFIG):
        self.device = device
        self.cfg = cfg
        self.context: EvaluationContext | None = None

    def evaluate(self, checkpoint: str | Path, *, policy=None) -> dict:
        started = time.perf_counter()
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        policy = policy if policy is not None else ControllerPolicy(path, self.device)
        self.context = _context_for(policy, self.cfg, self.context)
        return _run_evaluation(path, policy, self.context, self.cfg, started)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def _score_key(score: dict) -> list[float]:
    key = score.get("key")
    if not isinstance(key, list) or len(key) != len(SCORE_KEYS):
        raise ValueError("Evaluation score must contain a numeric 'key' list matching SCORE_KEYS")
    numbers = []
    for value in key:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Evaluation score key entries must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Evaluation score key entries must be finite")
        numbers.append(number)
    return numbers


def _load_best(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid best evaluation record in {path}: expected a JSON object")
    try:
        _score_key({"key": payload.get("score")})
    except ValueError as exc:
        raise ValueError(f"Invalid best evaluation record in {path}: {exc}") from exc
    return payload


def load_best_evaluation(log_dir: str | Path) -> dict | None:
    """Return the persisted best evaluation entry, or ``None`` when no checkpoint has been scored yet."""
    return _load_best(Path(log_dir) / "best.json")


def write_evaluation_log(log_dir: str | Path, iteration: int, result: dict) -> dict:
    """Write ``eval/eval_<iteration>.json``, append ``evaluations.jsonl`` and maintain ``best.json``.

    ``best.json`` is only replaced when ``result["score"]["key"]`` is strictly lexicographically smaller than
    the incumbent key. Returns ``{"updated": bool, "best": best_entry}``.
    """
    directory = Path(log_dir)
    score = result["score"]
    candidate = _score_key(score)
    eval_relative = Path("eval") / f"eval_{iteration}.json"
    record = {**result, "iteration": iteration}
    _write_json(directory / eval_relative, record)

    compact_row = {
        "iteration": iteration,
        "checkpoint": result["checkpoint"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "score": candidate,
        "metrics": score["values"],
    }
    if "elapsed_s" in result:
        compact_row["elapsed_s"] = result["elapsed_s"]
    with (directory / "evaluations.jsonl").open("a") as stream:
        stream.write(json.dumps(compact_row, separators=(",", ":")) + "\n")

    best_path = directory / "best.json"
    incumbent = _load_best(best_path)
    if incumbent is not None and not candidate < _score_key({"key": incumbent["score"]}):
        return {"updated": False, "best": incumbent}

    best_entry = {
        "iteration": iteration,
        "checkpoint": result["checkpoint"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "score": candidate,
        "metrics": score["values"],
        "rule": {
            "keys": list(score["rule"]),
            "objective": score.get("objective", "lexicographic_min"),
            "description": score.get("description", SCORE_DESCRIPTION),
        },
        "eval_file": eval_relative.as_posix(),
    }
    if "elapsed_s" in result:
        best_entry["elapsed_s"] = result["elapsed_s"]
    _write_json(best_path, best_entry)
    return {"updated": True, "best": best_entry}
