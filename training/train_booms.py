"""Train and evaluate the boom/arm/bucket/pitch actuator MLP (models/model_booms).

Targets are the same-packet gyro rates from the complete dataset, without label smoothing.

    uv run --project ../.. python -m training.prepare --out runs/booms
    uv run --project ../.. python -m training.train_booms train --out runs/booms --scratch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from actuators.hydraulic_actuator import HydraulicActuatorNet
from training.common import seed_everything

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/model_booms"
DEFAULT_OUT = ROOT / "runs/booms"
MODEL_FILES = ("model_meta.json", "mlp_state_dict.pt", "x_mean.npy", "x_std.npy", "y_mean.npy", "y_std.npy")


def portable_path(path):
    """Store paths inside this repository relative to its root, otherwise as strings."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return portable_path(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_fingerprint(model):
    """SHA-256 of every file that determines inference."""
    return {name: digest(Path(model) / name) for name in MODEL_FILES}


def load_chunks(out, split):
    """Read exactly the immutable chunks assigned by the canonical split manifest."""
    manifest = json.loads((out / "split_manifest.json").read_text())
    expected = {
        Path(row["source"]).name: row["sha256"] for row in manifest["chunks"] if row["split"] == split
    }
    paths = {path.name: path for path in (out / "data" / split).glob("*.npz")}
    if not expected:
        raise FileNotFoundError(f"Prepare {split} data with training.prepare first")
    if paths.keys() != expected.keys():
        raise ValueError(f"{split} files differ from the frozen split manifest")
    chunks = []
    for name in sorted(expected):
        if digest(paths[name]) != expected[name]:
            raise ValueError(f"Prepared chunk checksum mismatch: {name}")
        with np.load(paths[name], allow_pickle=False) as data:
            chunks.append({**{key: data[key] for key in data.files}, "name": paths[name].stem})
    return chunks


CANONICAL_BOOMS_HISTORY = (1, 41, 1, 21, 3)
CANONICAL_BOOMS_JOINTS = 4
CANONICAL_BOOMS_COMMANDS = 3
CANONICAL_BOOMS_IN_DIM = CANONICAL_BOOMS_JOINTS + 41 * CANONICAL_BOOMS_JOINTS + 21 * CANONICAL_BOOMS_COMMANDS
CANONICAL_BOOMS_OUT_DIM = CANONICAL_BOOMS_JOINTS


class Predictor:
    def __init__(self, path, device):
        src = HydraulicActuatorNet(path, device=device, sim_dt=0.01)
        history = (src.hist_q, src.hist_qdot, src.qdot_stride, src.hist_u, src.u_stride)
        if history != CANONICAL_BOOMS_HISTORY:
            raise ValueError(
                f"Canonical actuator training requires the actuator history contract "
                f"{CANONICAL_BOOMS_HISTORY}, got {history}"
            )
        if src.target_mode != "delta_velocity":
            raise ValueError(
                f"Canonical actuator training requires target_mode='delta_velocity', got {src.target_mode!r}"
            )
        if not src._has_q:
            raise ValueError("Canonical actuator training requires include_q=True")
        if src.num_joints != CANONICAL_BOOMS_JOINTS:
            raise ValueError(
                f"Canonical actuator training requires {CANONICAL_BOOMS_JOINTS} joints, got {src.num_joints}"
            )
        if src.num_commands != CANONICAL_BOOMS_COMMANDS:
            raise ValueError(
                f"Canonical actuator training requires {CANONICAL_BOOMS_COMMANDS} commands, "
                f"got {src.num_commands}"
            )
        if src._x_mean.numel() != CANONICAL_BOOMS_IN_DIM or src._x_std.numel() != CANONICAL_BOOMS_IN_DIM:
            raise ValueError(
                f"Canonical actuator training requires {CANONICAL_BOOMS_IN_DIM}-wide input "
                f"normalizers, got x_mean={src._x_mean.numel()}, x_std={src._x_std.numel()}"
            )
        if src._y_mean.numel() != CANONICAL_BOOMS_OUT_DIM or src._y_std.numel() != CANONICAL_BOOMS_OUT_DIM:
            raise ValueError(
                f"Canonical actuator training requires {CANONICAL_BOOMS_OUT_DIM}-wide output "
                f"normalizers, got y_mean={src._y_mean.numel()}, y_std={src._y_std.numel()}"
            )
        net = src._model.net
        in_dim = net[0].in_features
        out_dim = net[-1].out_features
        if (
            in_dim != CANONICAL_BOOMS_IN_DIM
            or out_dim != CANONICAL_BOOMS_OUT_DIM
            or out_dim != src.num_joints
        ):
            raise ValueError(
                f"Canonical actuator training requires model dimensions in={CANONICAL_BOOMS_IN_DIM}, "
                f"out={CANONICAL_BOOMS_OUT_DIM}, got in={in_dim}, out={out_dim}, "
                f"joints={src.num_joints}"
            )
        self.src, self.net = src, src._model

    def next_velocity(self, q, vh, uh):
        src = self.src
        x = torch.cat((q, vh.flatten(1), uh[:, ::3].flatten(1)), 1)
        return vh[:, 0] + self.net((x - src._x_mean) / src._x_std) * src._y_std + src._y_mean


def _padded_histories(values, ids, starts, taps):
    """Gather ``values[ids[:, None] - taps]``, zero-padding taps before each chunk start.

    ``starts`` are the flattened per-chunk start offsets for ``values``. Padding against the
    owning chunk's start keeps history taps from leaking across chunk boundaries while including
    startup rows whose earlier velocity/command history was zero at runtime reset.
    """
    starts = torch.as_tensor(starts, device=ids.device)
    chunk_start = starts[torch.searchsorted(starts, ids, right=True) - 1]
    rows = ids[:, None] - taps
    valid = rows >= chunk_start[:, None]
    return values[rows.clamp_min(0)].masked_fill(~valid.unsqueeze(-1), 0.0)


def stratified_cases(chunks, count, start=200, stride=2000):
    """Deterministically sample synthetic rest/stop cases round-robin across chunks.

    Every chunk contributes its first candidate before any chunk contributes its second, so an
    early or long recording cannot dominate the synthetic checks.
    """
    if count <= 0:
        return []
    positions = [list(range(start, len(c["q"]), stride)) for c in chunks]
    cases = []
    for onset in range(max((len(found) for found in positions), default=0)):
        for chunk, starts in zip(chunks, positions):
            if onset < len(starts):
                cases.append((chunk, starts[onset]))
                if len(cases) >= count:
                    return cases
    return cases


def selection_score(metrics):
    """Lower is better on dev; include carriage pitch so pitch drift cannot be traded away."""
    return (
        metrics.get("path10_deg", 1e12)
        + metrics.get("rest10_deg", 1e12)
        + metrics.get("pitch_path_deg", 1e12)
        + metrics.get("rest10_pitch_deg", 1e12)
    )


def passes_acceptance_guard(baseline_metrics, candidate_metrics):
    """Acceptance rule: improve 10s position, allow <=10% regression elsewhere with floors."""
    if not candidate_metrics.get("finite", False):
        return False
    accepted = candidate_metrics["path10_deg"] < baseline_metrics["path10_deg"]
    for metric, floor in (
        ("rest10_deg", 0.1),
        ("stop_rate_rad_s", 0.005),
        ("pitch_path_deg", 0.1),
        ("rest10_pitch_deg", 0.1),
        ("stop_pitch_rate_rad_s", 0.005),
    ):
        accepted &= candidate_metrics[metric] <= max(floor, baseline_metrics[metric] * 1.1)
    accepted &= candidate_metrics["30"]["endpoint_deg"] <= baseline_metrics["30"]["endpoint_deg"] * 1.1
    accepted &= candidate_metrics["30"]["pitch_endpoint_deg"] <= max(
        0.1, baseline_metrics["30"]["pitch_endpoint_deg"] * 1.1
    )
    return bool(accepted)


def acceptance_rule(acceptance_split):
    if acceptance_split == "test":
        prefix = "Accept on independent test split only"
    elif acceptance_split == "dev_override":
        prefix = "Accept on dev split (--allow_dev_only_acceptance)"
    else:
        prefix = (
            "Baseline selected: independent test split unavailable; enable dev-only acceptance to override"
        )
    return (
        f"{prefix}: candidate must improve 10s position vs baseline and keep <=10% regression on "
        "30s endpoints, rest/hold, stop, and carriage-pitch path/rest/stop "
        "(floors 0.1deg/0.005rad/s)"
    )


def independent_test_available(split_manifest):
    """The test split is independent only when declared and backed by test chunk rows."""
    return bool(split_manifest.get("independent_test_available")) and any(
        row.get("split") == "test" for row in split_manifest.get("chunks", ())
    )


def resolve_acceptance(
    baseline_dev,
    candidate_dev,
    *,
    test_available,
    allow_dev_only_acceptance,
    baseline_test=None,
    candidate_test=None,
):
    """Decide candidate acceptance on the independent test split, or explicitly on dev."""
    if test_available:
        if baseline_test is None or candidate_test is None:
            raise ValueError("Test metrics are required when an independent test split is available")
        accepted = passes_acceptance_guard(baseline_test, candidate_test)
        return {
            "candidate_accepted": accepted,
            "acceptance_split": "test",
            "baseline_metrics": baseline_test,
            "candidate_metrics": candidate_test,
            "note": "Accepted/rejected on the independent test split; dev selected the training checkpoint.",
            "rule": acceptance_rule("test"),
        }
    if allow_dev_only_acceptance:
        accepted = passes_acceptance_guard(baseline_dev, candidate_dev)
        return {
            "candidate_accepted": accepted,
            "acceptance_split": "dev_override",
            "baseline_metrics": baseline_dev,
            "candidate_metrics": candidate_dev,
            "note": "No independent test split; dev-only acceptance explicitly allowed by --allow_dev_only_acceptance.",
            "rule": acceptance_rule("dev_override"),
        }
    return {
        "candidate_accepted": False,
        "acceptance_split": "unavailable",
        "baseline_metrics": baseline_dev,
        "candidate_metrics": candidate_dev,
        "note": (
            "WARNING: no independent test split is available; candidate saved for inspection but "
            "baseline selected. Pass --allow_dev_only_acceptance to accept on dev."
        ),
        "rule": acceptance_rule("unavailable"),
    }


@torch.no_grad()
def evaluate(path, chunks, device, count=24):
    """Common causal-history evaluation for every candidate; no measured state feedback during rollouts."""
    p = Predictor(path, device)
    p.net.eval()
    result = {}
    for seconds in (0.01, 1, 10, 30):
        horizon = max(1, round(seconds * 100))
        candidates = [(c, s) for c in chunks for s in range(100, len(c["q"]) - horizon, max(horizon, 100))]
        ids = np.random.default_rng(731).choice(len(candidates), min(count, len(candidates)), replace=False)
        cases = [candidates[i] for i in ids]
        if not cases:
            raise ValueError(f"No {seconds} s rollout cases")

        def tens(x):
            return torch.tensor(np.stack(x), dtype=torch.float32, device=device)

        q = tens([c["q"][s] for c, s in cases])
        vh = tens([c["v"][s - np.arange(41)] for c, s in cases])
        truth = tens([c["target_q"][s + 1 : s + horizon + 1] for c, s in cases])
        all_u = tens([c["u"][s - 60 : s + horizon] for c, s in cases])
        velocity_target = tens([c["target_v"][s + 1 : s + horizon + 1] for c, s in cases])
        error, rate_error = [], []
        for k in range(horizon):
            uh = all_u[:, k + 60 - torch.arange(61, device=device)]
            v = p.next_velocity(q, vh, uh)
            q = q + 0.01 * v
            vh = torch.cat((v[:, None], vh[:, :-1]), 1)
            error.append((q - truth[:, k]).abs())
            rate_error.append((v - velocity_target[:, k]).square())
        e, ve = torch.stack(error), torch.stack(rate_error)
        if not torch.isfinite(e).all():
            return {"finite": False, "path10_deg": 1e12}
        result[str(seconds)] = {
            "cases": len(cases),
            "path_deg": float(torch.rad2deg(e[:, :, :3].mean())),
            "endpoint_deg": float(torch.rad2deg(e[-1, :, :3].mean())),
            "velocity_rmse_rad_s": ve[:, :, :3].mean().sqrt().item(),
            "pitch_path_deg": float(torch.rad2deg(e[:, :, 3].mean())),
            "pitch_endpoint_deg": float(torch.rad2deg(e[-1, :, 3].mean())),
            "pitch_velocity_rmse_rad_s": ve[:, :, 3].mean().sqrt().item(),
        }
    # Synthetic holds and a commanded stop from measured moving histories.
    cases = stratified_cases(chunks, count)
    if not cases:
        raise ValueError("No synthetic rest/stop cases")
    rest = torch.tensor(np.stack([c["q"][s] for c, s in cases]), device=device)
    rest[:, 3] = 0
    q = torch.cat((rest, rest), 0)
    q0 = q.clone()
    moving = torch.tensor(np.stack([c["v"][s - np.arange(41)] for c, s in cases]), device=device)
    vh = torch.cat((torch.zeros_like(moving), moving), 0)
    uh = torch.tensor(np.stack([c["u"][s - np.arange(61)] for c, s in cases]), device=device)
    uh = torch.cat((torch.zeros_like(uh), uh), 0)
    late_speed, late_pitch_speed = [], []
    for k in range(1000):
        uh = torch.cat((torch.zeros_like(uh[:, :1]), uh[:, :-1]), 1)
        v = p.next_velocity(q, vh, uh)
        q += 0.01 * v
        vh = torch.cat((v[:, None], vh[:, :-1]), 1)
        if k >= 900:
            late_speed.append(v[len(rest) :, :3].square())
            late_pitch_speed.append(v[len(rest) :, 3].square())
    result["finite"] = bool(torch.isfinite(q).all())
    result["rest10_deg"] = float(torch.rad2deg((q[: len(rest), :3] - q0[: len(rest), :3]).abs().mean()))
    result["stop_rate_rad_s"] = float(torch.stack(late_speed).mean().sqrt())
    result["rest10_pitch_deg"] = float(torch.rad2deg((q[: len(rest), 3] - q0[: len(rest), 3]).abs().mean()))
    result["stop_pitch_rate_rad_s"] = float(torch.stack(late_pitch_speed).mean().sqrt())
    result["path10_deg"] = result["10"]["path_deg"]
    result["pitch_path_deg"] = result["10"]["pitch_path_deg"]
    return result


def init_scratch(p, chunks, args):
    """Re-initialise the network and fit its normalisers to the prepared data, then regress one step.

    The historical baseline weights and normalisers were fitted to smoothed labels; a scratch model sees only the
    prepared targets. One-step teacher-forced regression gives the rollout phase a usable start.
    """
    seed_everything(args.seed)
    device = args.device
    for module in p.net.modules():
        if isinstance(module, torch.nn.Linear):
            module.reset_parameters()

    def tensor(key):
        return torch.tensor(np.concatenate([c[key] for c in chunks]), device=device)

    q, v, u = tensor("q"), tensor("target_v"), tensor("u")
    legal, starts, offset = [], [], 0
    for c in chunks:
        starts.append(offset)
        legal.extend(range(offset, offset + len(c["q"]) - 1))
        offset += len(c["q"])
    legal = torch.tensor(legal, device=device)
    taps_v, taps_u = torch.arange(41, device=device), torch.arange(61, device=device)

    def batch(ids):
        vh = _padded_histories(v, ids, starts, taps_v)
        uh = _padded_histories(u, ids, starts, taps_u)
        x = torch.cat((q[ids], vh.flatten(1), uh[:, ::3].flatten(1)), 1)
        return x, v[ids + 1] - v[ids]

    sample = legal[torch.randperm(len(legal), device=device)[:200_000]]
    x, y = batch(sample)
    src = p.src
    src._x_mean, src._x_std = x.mean(0), x.std(0).clamp_min(1e-4)
    src._y_mean, src._y_std = y.mean(0), y.std(0).clamp_min(1e-5)
    pretrain_weight_decay = getattr(args, "pretrain_weight_decay", 1e-5)
    pretrain_grad_clip = getattr(args, "pretrain_grad_clip", 0.0)
    pose_noise = getattr(args, "pose_noise", 0.0)
    opt = torch.optim.AdamW(p.net.parameters(), lr=args.pretrain_lr, weight_decay=pretrain_weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.pretrain_steps, eta_min=args.pretrain_lr * 0.01
    )
    p.net.train()
    for step in range(1, args.pretrain_steps + 1):
        x, y = batch(legal[torch.randint(len(legal), (2048,), device=device)])
        x[:, :4] += pose_noise * torch.randn_like(x[:, :4])
        loss = torch.nn.functional.mse_loss(
            p.net((x - src._x_mean) / src._x_std), (y - src._y_mean) / src._y_std
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        _clip_gradients(p.net.parameters(), pretrain_grad_clip)
        opt.step()
        schedule.step()
        if step % 1000 == 0:
            print(json.dumps({"label": "pretrain", "step": step, "loss": loss.item()}), flush=True)


def covered_poses(chunks, count=8192, cell=0.15, seconds=10.0, seed=0):
    """Recorded joint poses [count, 4] spread evenly over the part of the workspace the model has data for.

    A cell of boom, arm and bucket angles [rad] counts once the arm moved in it for ``seconds``. Controllers train
    only from and toward these poses: elsewhere the network extrapolates and can, for example, predict that an open
    valve does not move the arm.
    """
    q = np.concatenate([c["q"][np.abs(c["target_v"][:, :3]).max(1) > 0.03] for c in chunks])
    _, cells, rows = np.unique(
        np.floor(q[:, :3] / cell).astype(int), axis=0, return_inverse=True, return_counts=True
    )
    cells = cells.ravel()
    weight = np.where(rows >= 100 * seconds, 1.0 / rows, 0.0)[cells]
    pick = np.random.default_rng(seed).choice(len(q), count, p=weight / weight.sum())
    return q[pick].astype(np.float32)


def _clip_gradients(parameters, grad_clip):
    """Clip gradients by global norm only when a positive threshold is configured."""
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)


def make_main_optimizer(net, args):
    """Build the main-phase AdamW optimizer and optional cosine schedule."""
    weight_decay = getattr(args, "weight_decay", 0.0)
    lr_schedule = getattr(args, "lr_schedule", "fixed")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=weight_decay)
    schedule = None
    if lr_schedule == "cosine" and args.steps > 0:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.01)
    return opt, schedule


def rest_loss(rv, scale, rest_weight):
    """Weighted zero-velocity penalty for the measured motion loss."""
    return rest_weight * (rv / scale).square().mean()


def save_candidate(predictor, original, out, step, label, metrics, sensor_contract, provenance=None):
    out.mkdir(parents=True, exist_ok=True)
    src = predictor.src
    provenance = _json_safe(provenance or {})
    baseline = provenance.get("baseline") or portable_path(original)
    baseline_fingerprint = provenance.get("baseline_fingerprint")
    baseline_dir = Path(baseline)
    if not baseline_dir.is_absolute():
        baseline_dir = ROOT / baseline_dir
    if baseline_fingerprint is None and all((baseline_dir / name).is_file() for name in MODEL_FILES):
        baseline_fingerprint = model_fingerprint(baseline_dir)
    provenance.update(
        {
            "dataset_manifest_sha256": provenance.get("dataset_manifest_sha256"),
            "split_manifest_sha256": provenance.get("split_manifest_sha256"),
            "seed": provenance.get("seed"),
            "baseline": portable_path(baseline),
            "baseline_fingerprint": baseline_fingerprint,
            "step": step,
            "label": label,
        }
    )
    meta = json.loads((original / "model_meta.json").read_text())
    meta["version"] = "actuator"
    meta["training"] = {
        **provenance,
        "parent": portable_path(original),
        "input_velocity": "gyro",
        "target_velocity": "gyro",
        "sensor_contract": _json_safe(sensor_contract),
        "step": step,
        "development": _json_safe(metrics),
        "test_seen": False,
        "note": "Canonical raw-gyro training; parent's compiled bound is not guaranteed",
    }
    for name, value in (
        ("x_mean", src._x_mean),
        ("x_std", src._x_std),
        ("y_mean", src._y_mean),
        ("y_std", src._y_std),
    ):
        np.save(out / (name + ".npy"), value.detach().cpu().numpy())
    torch.save(
        {k: v.detach().cpu() for k, v in predictor.net.state_dict().items()}, out / "mlp_state_dict.pt"
    )
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = {
        "source": "training/train_booms.py",
        "test_seen": False,
        **provenance,
        "files": {name: digest(out / name) for name in MODEL_FILES},
    }
    (out / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def train(args):
    """Train a raw-gyro candidate and compare it to the frozen baseline."""
    budget_started = time.perf_counter()
    chunks, dev = load_chunks(args.out, "train"), load_chunks(args.out, "dev")
    split_path = args.out / "split_manifest.json"
    split = json.loads(split_path.read_text())
    test_available = independent_test_available(split)
    test_chunks = load_chunks(args.out, "test") if test_available else None
    baseline_metrics = evaluate(args.model, dev, args.device, args.cases)
    (args.out / "baseline_dev.json").write_text(json.dumps(baseline_metrics, indent=2) + "\n")
    baseline_test_metrics = (
        evaluate(args.model, test_chunks, args.device, args.cases) if test_available else None
    )
    if baseline_test_metrics is not None:
        (args.out / "baseline_test.json").write_text(json.dumps(baseline_test_metrics, indent=2) + "\n")
    baseline_model = args.model.resolve()
    baseline_fingerprint = model_fingerprint(baseline_model)
    selection = {
        "baseline": portable_path(baseline_model),
        "baseline_fingerprint": baseline_fingerprint,
        "baseline_metrics": baseline_metrics,
        "budget": vars(args).copy(),
        "candidates": {},
    }
    provenance = {
        "dataset_manifest_sha256": split["dataset_manifest_sha256"],
        "split_manifest_sha256": digest(split_path),
        "seed": args.seed,
        "baseline": str(baseline_model),
        "baseline_fingerprint": baseline_fingerprint,
    }
    selection["dataset_manifest_sha256"] = provenance["dataset_manifest_sha256"]
    selection["split_manifest_sha256"] = provenance["split_manifest_sha256"]
    selection["budget"] = {k: str(v) if isinstance(v, Path) else v for k, v in selection["budget"].items()}
    label = "actuator"
    seed_everything(args.seed)
    p = Predictor(args.model, args.device)
    p.net.train().requires_grad_(True)
    if args.scratch:
        init_scratch(p, chunks, args)

    def tensor(key):
        return torch.tensor(np.concatenate([c[key] for c in chunks]), device=args.device)

    q, v, target_q, target_v, u = [tensor(k) for k in ("q", "v", "target_q", "target_v", "u")]
    legal, starts, offset = [], [], 0
    for c in chunks:
        starts.append(offset)
        legal.extend(range(offset, offset + len(c["q"]) - args.horizon - 1))
        offset += len(c["q"])
    legal = torch.tensor(legal, device=args.device)
    scale = target_v.std(0).clamp_min(0.003)
    opt, schedule = make_main_optimizer(p.net, args)
    grad_clip = getattr(args, "grad_clip", 2.0)
    rest_weight = getattr(args, "rest_weight", 0.2)
    taps_v, taps_u = torch.arange(41, device=args.device), torch.arange(61, device=args.device)
    best_score, history = float("inf"), []
    out = args.out / "model"
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        ids = legal[torch.randint(len(legal), (args.batch,), device=args.device)]
        qc = q[ids]
        vh = _padded_histories(v, ids, starts, taps_v)
        offset = getattr(args, "pose_noise", 0.0) * torch.randn_like(qc)
        loss = torch.zeros((), device=args.device)
        for k in range(args.horizon):
            uh = _padded_histories(u, ids + k, starts, taps_u)
            vn = p.next_velocity(qc + offset, vh, uh)
            qc = qc + 0.01 * vn
            loss = loss + torch.nn.functional.smooth_l1_loss(vn / scale, target_v[ids + k + 1] / scale)
            loss = loss + 2 * ((qc - target_q[ids + k + 1]) / (scale * 0.01 * args.horizon)).square().mean()
            vh = torch.cat((vn[:, None], vh[:, :-1]), 1)
        # Penalize drift at rest alongside the measured motion loss.
        rv = p.next_velocity(q[ids], torch.zeros_like(vh), torch.zeros(args.batch, 61, 3, device=args.device))
        loss = loss / args.horizon + rest_loss(rv, scale, rest_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        _clip_gradients(p.net.parameters(), grad_clip)
        opt.step()
        if schedule is not None:
            schedule.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{label} training diverged at {step}")
        budget_expired = (
            args.max_seconds is not None and time.perf_counter() - budget_started >= args.max_seconds
        )
        if step % args.eval_every == 0 or step == args.steps or budget_expired:
            # Save a disposable *candidate artifact*, never overwrite the baseline.
            save_candidate(
                p,
                args.model,
                out / "latest",
                step,
                label,
                {},
                split["sensor_contract"],
                provenance=provenance,
            )
            metrics = evaluate(out / "latest", dev, args.device, args.cases)
            score = selection_score(metrics)
            row = {
                "step": step,
                "loss": loss.item(),
                "elapsed_s": time.perf_counter() - started,
                "metrics": metrics,
            }
            history.append(row)
            if metrics["finite"] and score < best_score:
                best_score = score
                save_candidate(
                    p,
                    args.model,
                    out,
                    step,
                    label,
                    metrics,
                    split["sensor_contract"],
                    provenance=provenance,
                )
            (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps({"label": label, **row}), flush=True)
            p.net.train()
        elif step % 25 == 0:
            print(json.dumps({"label": label, "step": step, "loss": loss.item()}), flush=True)
        if budget_expired:
            print(
                f"Time budget reached after {step} rollout steps; saved best and latest weights", flush=True
            )
            break
    np.save(out / "poses.npy", covered_poses(chunks))
    manifest = json.loads((out / "release_manifest.json").read_text())
    manifest["files"]["poses.npy"] = digest(out / "poses.npy")
    (out / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    selection["candidates"][label] = json.loads((out / "model_meta.json").read_text())["training"]
    candidate_dev_metrics = selection["candidates"][label]["development"]
    candidate_test_metrics = evaluate(out, test_chunks, args.device, args.cases) if test_available else None
    decision = resolve_acceptance(
        baseline_metrics,
        candidate_dev_metrics,
        test_available=test_available,
        allow_dev_only_acceptance=args.allow_dev_only_acceptance,
        baseline_test=baseline_test_metrics,
        candidate_test=candidate_test_metrics,
    )
    accepted = decision["candidate_accepted"]
    selection["dev_metrics"] = {"baseline": baseline_metrics, "candidate": candidate_dev_metrics}
    selection["test_metrics"] = (
        {"baseline": baseline_test_metrics, "candidate": candidate_test_metrics} if test_available else None
    )
    selection["acceptance_split"] = decision["acceptance_split"]
    selection["selection_note"] = decision["note"]
    selection["selected"] = str(out.resolve() if accepted else args.model.resolve())
    selection["selected_fingerprint"] = model_fingerprint(Path(selection["selected"]))
    selection["candidate_accepted"] = bool(accepted)
    selection["rule"] = decision["rule"]
    (args.out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    if decision["acceptance_split"] == "unavailable":
        print(decision["note"], file=sys.stderr, flush=True)
    print(
        json.dumps(
            {
                "selected": selection["selected"],
                "candidate_accepted": bool(accepted),
                "acceptance_split": decision["acceptance_split"],
                "note": decision["note"],
            }
        ),
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--split", choices=("development", "test"), default="development")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--max_seconds", type=float, help="Finish and save after this wall time, including pretraining"
    )
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=2.0)
    parser.add_argument("--lr_schedule", choices=("fixed", "cosine"), default="fixed")
    parser.add_argument("--rest_weight", type=float, default=0.2)
    parser.add_argument(
        "--pose_noise",
        type=float,
        default=0.0,
        help="Joint angle offset per training window [rad, std]; keeps the model from memorizing sparse poses",
    )
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument(
        "--scratch",
        action="store_true",
        help="Start from random weights and normalisers fitted to the prepared data, not from --model",
    )
    parser.add_argument(
        "--pretrain_steps", type=int, default=8000, help="One-step regression updates for --scratch"
    )
    parser.add_argument(
        "--allow_dev_only_acceptance",
        action="store_true",
        help="Allow candidate acceptance on dev when no independent test split is available",
    )
    parser.add_argument("--pretrain_lr", type=float, default=1e-3)
    parser.add_argument("--pretrain_weight_decay", type=float, default=1e-5)
    parser.add_argument("--pretrain_grad_clip", type=float, default=0.0)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max_seconds must be positive")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        if (args.out / "selection.json").exists():
            raise FileExistsError("Use a new --out for another experiment; the selection is frozen")
        train(args)
    else:
        selection = json.loads((args.out / "selection.json").read_text())
        split = "test" if args.split == "test" else "dev"
        baseline = Path(selection["baseline"])
        if not baseline.is_absolute():
            baseline = ROOT / baseline
        paths = {
            "baseline": baseline,
            "candidate": args.out / "model",
        }
        paths = {name: path for name, path in paths.items() if name == "baseline" or path.exists()}
        results = {
            name: evaluate(path, load_chunks(args.out, split), args.device, args.cases)
            for name, path in paths.items()
        }
        (args.out / f"evaluation_{split}.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
