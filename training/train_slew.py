"""Train the slew MLP (models/model_slew) from a canonical prepared split.

Uses the frozen recording/collection-group split and verified chunks from ``training.prepare``.
The train and dev splits are disjoint groups (no per-chunk temporal tail holdout); the dev split
drives checkpoint selection and every dev chunk must be long enough for the 10 s free-run
evaluation horizon (``EVAL_LENGTH + 1`` rows). The test split is reported but not used for
selection. Free-run windows start at chunk index 0 as well, with zero-padded velocity and command
history before index 0, so a startup window matches a runtime rollout from reset. Input: the last
11 base gyro-z rates and the last 21 slew commands (every 3rd sample, 0.6 s), newest first,
zero-padded before index 0. Target: the next rate minus the current one. Heading is not an input,
so the model is the same at every slew angle. Gyro rates are read from each recording's IMU file
in the dataset root recorded by the prepared split manifest.

    uv run --project ../.. python -m training.prepare --out runs/slew_data --dev-groups robot:1797853211300375-872133
    uv run --project ../.. python -m training.train_slew --prepared runs/slew_data --out runs/slew

Checkpoints (the calibrated post-regression model at step 0, every ``--eval_every`` fine-tuning
steps, and the final step) are scored on the dev 10 s free-run path error and rest drift. Selection
minimizes ``selection_key(rest_drift, path_error)``, preferring rest drift within ``REST_LIMIT``,
then the lowest dev path error, then the lower rest drift. The selected state is restored and
calibrated at rest before returning. The result is written to ``--out/model`` in the packaged
Slew-V2 metadata schema, recording the prepared group split and selection rule/metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from actuators.hydraulic_actuator import MLP
from training.common import seed_everything

ROOT = Path(__file__).resolve().parents[1]
HV, HU, STRIDE = 11, 21, 3  # gyro taps, command taps, command stride
WARM = (HU - 1) * STRIDE  # command-history prefix samples before each window's first step
EVAL_LENGTH, EVAL_STRIDE = 1000, 250  # 10 s free-run development horizon
MIN_EVAL_ROWS = EVAL_LENGTH + 1  # minimum rows for one dev window starting at index 0
FIT_LENGTH, FIT_STRIDE = 100, 7  # 1 s free-run windows for fine-tuning
REST_LIMIT = 1e-3  # rad/s after 10 s at zero command from rest
SPLITS = ("train", "dev", "test")
MODEL_VERSION = "Slew-V2"
MODEL_FILES = ("model_meta.json", "mlp_state_dict.pt", "x_mean.npy", "x_std.npy", "y_mean.npy", "y_std.npy")
SPLIT_DESCRIPTION = (
    "prepared recording/collection-group split from split_manifest.json (disjoint train/dev/test "
    "groups; no per-chunk temporal tail holdout); dev split drives checkpoint selection"
)
LABEL_DESCRIPTION = "base gyro z (canonical_gyro_dps[:,0,2]), rad/s"
SELECTION_RULE = (
    "minimize (float(rest_drift_rad_s > REST_LIMIT), dev_path_rad, rest_drift_rad_s): prefer rest "
    f"drift within REST_LIMIT (<= {REST_LIMIT:g} rad/s), then lowest 10 s dev path error, then "
    "lower rest drift"
)
SLEW_FIELDS = ("u_rotate", "source_raw_row", "source_control_row", "command_timestamp_s", "state_age_s")
ACTIVITY_THRESHOLD = 0.05
ACTIVITY_MIN_FRACTION = 0.05
TIMESTAMP_TOLERANCE_S = 1e-6


@dataclass(frozen=True)
class SlewSegment:
    """One active prepared slew chunk, with its derived gyro rates and source rows."""

    recording: str
    chunk: str
    split: str
    v: np.ndarray
    u: np.ndarray
    rows: np.ndarray


def _digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_slew_arrays(data: dict, name: str, row: dict) -> dict:
    t = data["t"]
    if t.ndim != 1 or t.size < 1:
        raise ValueError(f"Invalid timestamp shape for {name}")
    n = t.size
    if not np.isfinite(t).all() or (n > 1 and not np.allclose(np.diff(t), 0.01, atol=1e-9, rtol=0)):
        raise ValueError(f"Chunk is not contiguous 100 Hz: {name}")
    missing = [key for key in SLEW_FIELDS if key not in data]
    if missing:
        raise ValueError(f"Chunk missing slew fields ({', '.join(missing)}): {name}")
    arrays = {}
    for key in SLEW_FIELDS:
        value = data[key]
        if value.shape != (n,):
            raise ValueError(f"Invalid {key} shape {value.shape} for {name}")
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError(f"Non-finite or non-numeric {key}: {name}")
        arrays[key] = value
    u_rotate = arrays["u_rotate"]
    if u_rotate.min() < -1.0 or u_rotate.max() > 1.0:
        raise ValueError(f"u_rotate outside [-1, 1]: {name}")
    for key, limit_key in (("source_raw_row", "raw_rows"), ("source_control_row", "control_rows")):
        rows = arrays[key]
        if not np.issubdtype(rows.dtype, np.integer) and not np.array_equal(rows, np.floor(rows)):
            raise ValueError(f"Non-integer {key}: {name}")
        if rows.min() < 0:
            raise ValueError(f"Negative {key}: {name}")
        if np.any(np.diff(rows) < 0):
            raise ValueError(f"Decreasing {key}: {name}")
        limit = row.get(limit_key)
        if limit is not None and rows.max() >= limit:
            raise ValueError(f"{key} outside recorded {limit_key}={limit}: {name}")
    if np.any(np.diff(arrays["command_timestamp_s"]) < -TIMESTAMP_TOLERANCE_S):
        raise ValueError(f"Decreasing command_timestamp_s: {name}")
    if arrays["state_age_s"].min() < 0:
        raise ValueError(f"Negative state_age_s: {name}")
    return arrays


def load(prepared: Path, dataset: Path | None = None) -> dict[str, list[SlewSegment]]:
    """Load active SlewSegments from a frozen prepared split; IMU comes from the dataset root."""
    prepared = Path(prepared)
    manifest_path = prepared / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} missing; run training.prepare first")
    manifest = json.loads(manifest_path.read_text())
    if dataset is None:
        if not manifest.get("dataset"):
            raise ValueError("Prepared manifest has no dataset root; pass --dataset")
        dataset = Path(manifest["dataset"])
    root = Path(dataset).resolve()
    segments: dict[str, list[SlewSegment]] = {split: [] for split in SPLITS}
    gyro_cache: dict[tuple[Path, str | None], np.ndarray] = {}
    for row in manifest.get("chunks", []):
        split = row.get("split")
        if split not in segments:
            raise ValueError(f"Unknown split {split!r} for chunk {row.get('source')}")
        name = Path(row["source"]).name
        chunk_path = prepared / "data" / split / name
        if not chunk_path.is_file():
            raise FileNotFoundError(f"Prepared {split} chunk missing: {chunk_path}")
        if _digest_file(chunk_path) != row.get("sha256"):
            raise ValueError(f"Prepared chunk checksum mismatch: {name}")
        with np.load(chunk_path, allow_pickle=False) as c:
            if "t" not in c.files:
                raise ValueError(f"Chunk missing t: {name}")
            data = {key: c[key] for key in ("t",) + SLEW_FIELDS if key in c.files}
        arrays = _validate_slew_arrays(data, name, row)
        u_rotate = arrays["u_rotate"].astype(np.float32)
        if float(np.mean(np.abs(u_rotate) > ACTIVITY_THRESHOLD)) < ACTIVITY_MIN_FRACTION:
            continue
        rows = arrays["source_raw_row"].astype(np.int64)
        imu_name = row.get("imu")
        if not imu_name:
            raise FileNotFoundError(f"{name} is active but recording {row.get('recording')} has no imu path")
        relative_imu = Path(imu_name)
        if relative_imu.is_absolute():
            raise ValueError(f"IMU path must be relative to the dataset root: {imu_name}")
        imu_path = (root / relative_imu).resolve()
        if not imu_path.is_relative_to(root):
            raise ValueError(f"IMU path escapes dataset root: {imu_name}")
        cache_key = (imu_path, row.get("imu_sha256"))
        if cache_key not in gyro_cache:
            if not imu_path.is_file():
                raise FileNotFoundError(f"{imu_path} missing: download recordings/*/imu.npz (see README)")
            expected_imu = row.get("imu_sha256")
            if expected_imu is not None and _digest_file(imu_path) != expected_imu:
                raise ValueError(f"IMU checksum mismatch: {imu_name}")
            with np.load(imu_path, allow_pickle=False) as imu_data:
                if "canonical_gyro_dps" not in imu_data.files:
                    raise ValueError(f"Missing canonical_gyro_dps: {imu_name}")
                gyro = imu_data["canonical_gyro_dps"]
            if gyro.ndim != 3 or gyro.shape[1:] != (4, 3) or not np.isfinite(gyro).all():
                raise ValueError(f"Invalid canonical_gyro_dps: {imu_name}")
            gyro_cache[cache_key] = gyro
        gyro = gyro_cache[cache_key]
        if rows.size and rows.max() >= gyro.shape[0]:
            raise ValueError(f"source_raw_row out of bounds for {name}: {int(rows.max())} >= {gyro.shape[0]}")
        gz = np.deg2rad(gyro[:, 0, 2].astype(np.float64))
        segments[split].append(
            SlewSegment(
                recording=row.get("recording"),
                chunk=name,
                split=split,
                v=gz[rows].astype(np.float32),
                u=u_rotate,
                rows=rows,
            )
        )
    return segments


def features(v, u, k):
    """Feature rows for indices ``k >= 0`` in runtime order.

    Each row is ``[v[k], ..., v[k-10], u[k], u[k-3], ..., u[k-60]]`` with taps before index 0
    zero-padded, matching the runtime reset buffers. ``k`` may be a scalar or an integer array.
    """
    k = np.asarray(k, dtype=np.int64)
    scalar = k.ndim == 0
    k = np.atleast_1d(k)
    if np.any(k < 0):
        raise ValueError("features indices must be >= 0")
    v, u = np.asarray(v), np.asarray(u)

    def taps(values, offsets):
        valid = offsets >= 0
        gathered = values[np.where(valid, offsets, 0)]
        return np.where(valid, gathered, np.zeros_like(gathered))

    rows = np.concatenate(
        (
            taps(v, k[:, None] - np.arange(HV, dtype=np.int64)[None, :]),
            taps(u, k[:, None] - np.arange(HU, dtype=np.int64)[None, :] * STRIDE),
        ),
        axis=1,
    )
    return rows[0] if scalar else rows


class Slew:
    """MLP plus normalisers, with batched free-run rollout."""

    def __init__(self, hidden, x, y, device):
        self.device, self.hidden = device, hidden
        self.net = MLP(HV + HU, 1, hidden, "tanh").to(device)
        self.xm, self.xs = [torch.tensor(a, device=device) for a in (x.mean(0), x.std(0) + 1e-6)]
        self.ym, self.ys = [torch.tensor(a, device=device) for a in (y.mean(0), y.std(0) + 1e-6)]

    def delta(self, x):
        return self.net((x - self.xm) / self.xs) * self.ys + self.ym

    def rollout(self, v_hist, u, steps):
        """v_hist [B, HV] newest first; u [B, WARM + steps], where u[:, WARM + j] is step j's command."""
        taps = torch.arange(HU, device=self.device) * STRIDE
        out = []
        for j in range(steps):
            nxt = v_hist[:, :1] + self.delta(torch.cat([v_hist, u[:, WARM + j - taps]], 1))
            out.append(nxt)
            v_hist = torch.cat([nxt, v_hist[:, :-1]], 1)
        return torch.cat(out, 1)

    def calibrate_rest(self):
        """Shift the last bias so zero history and zero command predict exactly zero change."""
        with torch.no_grad():
            self.net.net[-1].bias -= (self.delta(torch.zeros(1, HV + HU, device=self.device)) / self.ys)[0]

    def rest_drift(self):
        with torch.no_grad():
            z = torch.zeros(1, WARM + 1000, device=self.device)
            return float(self.rollout(torch.zeros(1, HV, device=self.device), z, 1000).abs().max())


def _segment_arrays(segments):
    """Normalize SlewSegment objects or (v, u) pairs to velocity/command arrays."""
    for segment in segments:
        if isinstance(segment, SlewSegment):
            yield segment.v, segment.u
        else:
            v, u = segment
            yield np.asarray(v), np.asarray(u)


def _window_starts(rows, length, stride):
    return range(0, rows - length, stride)


def window_counts(segments, length, stride):
    """Number of free-run windows each segment (or (v, u) pair) yields."""
    return [len(_window_starts(len(v), length, stride)) for v, _ in _segment_arrays(segments)]


def _segment_labels(segment, index):
    recording = getattr(segment, "recording", None)
    chunk = getattr(segment, "chunk", None)
    return recording or f"segment_{index}", chunk or f"segment_{index}"


def window_summary(segments, length, stride):
    """Per-recording/chunk free-run window counts and totals for one split."""
    counts = window_counts(segments, length, stride)
    rows = [len(v) for v, _ in _segment_arrays(segments)]
    recordings = {}
    for index, (segment, n, count) in enumerate(zip(segments, rows, counts)):
        recording, chunk = _segment_labels(segment, index)
        entry = recordings.setdefault(recording, {"rows": 0, "windows": 0, "chunks": []})
        entry["rows"] += n
        entry["windows"] += count
        entry["chunks"].append({"chunk": chunk, "rows": n, "windows": count})
    return {
        "length": length,
        "stride": stride,
        "chunks": len(segments),
        "rows": sum(rows),
        "windows": sum(counts),
        "recordings": recordings,
    }


def _velocity_histories(v, starts):
    offsets = starts[:, None] - np.arange(HV)[None, :]
    valid = offsets >= 0
    gathered = v[np.where(valid, offsets, 0)]
    return np.where(valid, gathered, np.zeros_like(gathered))


def _command_windows(u, starts, length):
    offsets = starts[:, None] + np.arange(WARM + length)[None, :] - WARM
    valid = offsets >= 0
    gathered = u[np.where(valid, offsets, 0)]
    return np.where(valid, gathered, np.zeros_like(gathered))


def windows(segments, length, stride, device):
    """Free-run windows: (true history, commands, true future velocities) as tensors.

    Windows start at index 0 as well; velocity taps and the command-history prefix before index 0
    are zero-padded so the first window matches a rollout from runtime reset.
    """
    h, us, t = [], [], []
    for v, u in _segment_arrays(segments):
        starts = np.fromiter(_window_starts(len(v), length, stride), dtype=np.int64)
        if starts.size == 0:
            continue
        h.append(_velocity_histories(v, starts))
        us.append(_command_windows(u, starts, length))
        t.append(v[starts[:, None] + 1 + np.arange(length)[None, :]])
    if not h:
        raise ValueError(f"No free-run windows at length={length}, stride={stride}")
    return [torch.tensor(np.concatenate(a), device=device) for a in (h, us, t)]


def path_error(model, wins):
    """Mean |integrated angle error| [rad] over the windows."""
    h, u, t = wins
    with torch.no_grad():
        err = model.rollout(h, u, t.shape[1]) - t
    return float((torch.cumsum(err, 1) * 0.01).abs().mean())


def _train_summary(train_segments, dev_segments):
    return {
        "horizon": {
            "length": EVAL_LENGTH,
            "stride": EVAL_STRIDE,
            "warm": WARM,
            "min_rows": MIN_EVAL_ROWS,
        },
        "train": window_summary(train_segments, EVAL_LENGTH, EVAL_STRIDE),
        "train_finetune": window_summary(train_segments, FIT_LENGTH, FIT_STRIDE),
        "dev": window_summary(dev_segments, EVAL_LENGTH, EVAL_STRIDE),
    }


def _validate_splits(train_segments, dev_segments):
    if not train_segments:
        raise ValueError("Prepared train split has no active slew chunks")
    if not dev_segments:
        raise ValueError("Prepared dev split has no active slew chunks; add a dev recording group")
    train_pairs = list(_segment_arrays(train_segments))
    train_counts = window_counts(train_segments, FIT_LENGTH, FIT_STRIDE)
    if not sum(train_counts):
        details = ", ".join(
            f"{_segment_labels(segment, index)[1]}={len(v)}"
            for index, (segment, (v, _)) in enumerate(zip(train_segments, train_pairs))
        )
        raise ValueError(
            f"Train split yields no free-run windows at length={FIT_LENGTH}, stride={FIT_STRIDE}; "
            f"chunks must have at least {FIT_LENGTH + 1} rows ({details})"
        )
    dev_pairs = list(_segment_arrays(dev_segments))
    dev_counts = window_counts(dev_segments, EVAL_LENGTH, EVAL_STRIDE)
    short = []
    for index, (segment, (v, _), count) in enumerate(zip(dev_segments, dev_pairs, dev_counts)):
        if count == 0:
            short.append(f"{_segment_labels(segment, index)[1]} ({len(v)} rows)")
    if short:
        raise ValueError(
            f"Dev chunk(s) too short for the {EVAL_LENGTH}-sample free-run evaluation "
            f"(stride={EVAL_STRIDE}, need at least {MIN_EVAL_ROWS} rows): {', '.join(short)}"
        )


def selection_key(rest_drift, path_error):
    """Selection ordering key (lower is better): rest-limit penalty, dev path error, rest drift."""
    return (float(rest_drift > REST_LIMIT), path_error, rest_drift)


def _evaluate_checkpoint(model, dev, step, best_key):
    """Calibrate at rest, score on dev windows, log the result, and report whether it wins."""
    model.calibrate_rest()
    score = path_error(model, dev)
    drift = model.rest_drift()
    key = selection_key(drift, score)
    selected = key < best_key
    print(
        json.dumps(
            {
                "step": step,
                "dev_path_rad": round(score, 4),
                "rest_drift_rad_s": round(drift, 6),
                "selected": bool(selected),
            }
        ),
        flush=True,
    )
    return score, drift, key, selected


def _clone_state(model):
    return {name: param.detach().clone() for name, param in model.net.state_dict().items()}


def train(train_segments, dev_segments, args):
    """Fit, fine-tune, and select the slew model, returning ``(model, metrics, train_summary)``.

    Evaluates the calibrated model after regression at step 0, every ``args.eval_every``
    fine-tuning steps, and the final step, including when ``args.steps == 0`` or is not a multiple
    of ``args.eval_every``. Selection minimizes ``selection_key(rest_drift, path_error)`` on the
    dev 10 s free-run windows. The best state is restored and calibrated at rest before returning.
    """
    _validate_splits(train_segments, dev_segments)
    eval_every = int(args.eval_every)
    if eval_every <= 0:
        raise ValueError("eval_every must be a positive integer")
    seed_everything(args.seed)
    weight_decay = getattr(args, "weight_decay", 0.0)
    grad_clip = getattr(args, "grad_clip", 0.0)
    rest_weight = getattr(args, "rest_weight", 1.0)
    pairs = list(_segment_arrays(train_segments))
    k = [np.arange(len(v) - 1) for v, _ in pairs]
    x = np.concatenate([features(v, u, i) for (v, u), i in zip(pairs, k)])
    y = np.concatenate([(v[i + 1] - v[i])[:, None] for (v, _), i in zip(pairs, k)])
    model = Slew(args.hidden, x, y, args.device)
    X, Y = torch.tensor(x, device=args.device), torch.tensor(y, device=args.device)
    rest = torch.zeros(1, HV + HU, device=args.device)

    # 1) One-step regression, with zero change at rest as an extra target.
    opt = torch.optim.AdamW(model.net.parameters(), lr=1e-3, weight_decay=weight_decay)
    for _ in range(args.epochs):
        for idx in torch.randperm(len(X), device=args.device).split(1024):
            loss = (((model.delta(X[idx]) - Y[idx]) / model.ys) ** 2).mean() + rest_weight * (
                (model.delta(rest) / model.ys) ** 2
            ).mean()
            opt.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.net.parameters(), grad_clip)
            opt.step()

    # 2) Free-run fine-tuning over 1 s; keep the best calibrated checkpoint on 10 s dev rollouts.
    H, U, T = windows(train_segments, FIT_LENGTH, FIT_STRIDE, args.device)
    dev = windows(dev_segments, EVAL_LENGTH, EVAL_STRIDE, args.device)
    best_key = (float("inf"), float("inf"), float("inf"))
    score, drift, best_key, _ = _evaluate_checkpoint(model, dev, 0, best_key)
    best_state = _clone_state(model)
    best_metrics = {"dev_path_rad": score, "rest_drift_rad_s": drift, "selection_step": 0}
    opt = torch.optim.AdamW(model.net.parameters(), lr=1e-4, weight_decay=weight_decay)
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(H), (256,), device=args.device)
        err = model.rollout(H[idx], U[idx], FIT_LENGTH) - T[idx]
        loss = (err**2).mean() / model.ys.squeeze() ** 2 + (torch.cumsum(err, 1) * 0.01).abs().mean()
        loss = loss + rest_weight * ((model.delta(rest) / model.ys) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.net.parameters(), grad_clip)
        opt.step()
        if step % eval_every == 0 or step == args.steps:
            score, drift, key, selected = _evaluate_checkpoint(model, dev, step, best_key)
            if selected:
                best_key = key
                best_state = _clone_state(model)
                best_metrics = {
                    "dev_path_rad": score,
                    "rest_drift_rad_s": drift,
                    "selection_step": step,
                }
    model.net.load_state_dict(best_state)
    model.calibrate_rest()
    return (
        model,
        {**best_metrics, "selection_rule": SELECTION_RULE},
        _train_summary(train_segments, dev_segments),
    )


def save(model, out: Path, info: dict):
    """Write the six Slew-V2 model files and metadata JSON with training/selection provenance."""
    out = Path(out)
    if out.exists():
        if not out.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out}")
        if any(out.iterdir()):
            raise FileExistsError(f"Refusing to reuse non-empty output directory: {out}")
    else:
        out.mkdir(parents=True)
    torch.save({k: v.cpu() for k, v in model.net.state_dict().items()}, out / "mlp_state_dict.pt")
    for name, a in (("x_mean", model.xm), ("x_std", model.xs), ("y_mean", model.ym), ("y_std", model.ys)):
        np.save(out / f"{name}.npy", a.cpu().numpy())
    meta = {
        "dt": 0.01,
        "target_mode": "delta_velocity",
        "hist_q": 1,
        "hist_qdot": HV,
        "hist_u": HU,
        "qdot_stride": 1,
        "u_stride": STRIDE,
        "hist_q_sec": 0.0,
        "hist_qdot_sec": HV * 0.01 - 0.01,
        "hist_u_sec": (HU - 1) * STRIDE * 0.01,
        "include_q": False,
        "time_col": "timestamp",
        "u_cols": ["combined_cmd_rotate"],
        "q_cols": ["joint_pos_slew"],
        "qdot_cols": ["joint_vel_slew"],
        "units": {
            "timestamp_raw": "s",
            "joint_position": "rad",
            "joint_velocity": "rad/s",
            "command": "normalized_-1_to_1",
        },
        "model": {
            "hidden": list(model.hidden),
            "activation": "tanh",
            "in_dim": HV + HU,
            "out_dim": 1,
            "target": "delta_velocity",
        },
        "version": MODEL_VERSION,
        "heading_invariant": True,
        "simulation_joint_names": ["revolute_carriage"],
        "training": info,
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = {
        "source": "training/train_slew.py",
        "test_seen_at_release": False,
        "files": {name: _digest_file(out / name) for name in sorted(MODEL_FILES)},
    }
    (out / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return number


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", type=Path, default=ROOT / "runs/slew_data")
    p.add_argument("--dataset", type=Path, default=None, help="Override IMU dataset root from the manifest")
    p.add_argument("--out", type=Path, default=ROOT / "runs/slew")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--epochs", type=int, default=60, help="one-step regression epochs")
    p.add_argument("--steps", type=int, default=2000, help="free-run fine-tuning steps")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=0.0)
    p.add_argument("--rest_weight", type=float, default=1.0)
    p.add_argument(
        "--eval_every",
        type=_positive_int,
        default=100,
        help="checkpoint evaluation interval during free-run fine-tuning (step 0 and final always scored)",
    )
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    segments_by_split = load(args.prepared, args.dataset)
    for split in SPLITS:
        summary = window_summary(segments_by_split[split], EVAL_LENGTH, EVAL_STRIDE)
        print(
            f"{split}: {summary['chunks']} chunks, {summary['rows']} rows, {summary['windows']} eval windows",
            flush=True,
        )
    train_segs, dev_segs = segments_by_split["train"], segments_by_split["dev"]
    model, metrics, train_data = train(train_segs, dev_segs, args)
    drift = metrics["rest_drift_rad_s"]
    manifest = json.loads((args.prepared / "split_manifest.json").read_text())
    dataset_root = args.dataset if args.dataset is not None else Path(manifest["dataset"])
    dataset_manifest = dataset_root / "dataset.json"
    test_data = window_summary(segments_by_split["test"], EVAL_LENGTH, EVAL_STRIDE)
    data_summary = {
        "horizon": train_data["horizon"],
        "train": train_data["train"],
        "train_finetune": train_data["train_finetune"],
        "dev": train_data["dev"],
        "test": test_data,
    }
    recipe = (
        f"one-step Adam 1e-3 x{args.epochs} epochs; free-run fine-tune horizon 1 s, {args.steps} "
        f"steps, lr 1e-4, loss velocity MSE + path error + rest; equilibrium calibration of "
        f"last-layer bias; checkpoints evaluated at step 0, every {args.eval_every} steps, and the "
        "final step"
    )
    selection = (
        f"{metrics['selection_rule']}; evaluated at step 0, every {args.eval_every} fine-tuning "
        f"steps, and the final step"
    )
    info = dict(
        seed=args.seed,
        split=SPLIT_DESCRIPTION,
        label=LABEL_DESCRIPTION,
        recipe=recipe,
        selection_rule=metrics["selection_rule"],
        selection=selection,
        dev_path_rad=metrics["dev_path_rad"],
        rest_drift_rad_s=drift,
        selection_step=metrics["selection_step"],
        dataset_sha256=_digest_file(dataset_manifest) if dataset_manifest.is_file() else None,
        split_manifest_sha256=_digest_file(args.prepared / "split_manifest.json"),
        prepared=str(args.prepared.resolve()),
        split_chunks={split: data_summary[split]["chunks"] for split in SPLITS},
        split_rows={split: data_summary[split]["rows"] for split in SPLITS},
        split_eval_windows={split: data_summary[split]["windows"] for split in SPLITS},
        data_summary=data_summary,
    )
    save(model, args.out / "model", info)
    print(json.dumps(info), flush=True)
    if drift > REST_LIMIT:
        print(f"Warning: drifts {drift:.4f} rad/s at rest; try another --seed", flush=True)


if __name__ == "__main__":
    main()
