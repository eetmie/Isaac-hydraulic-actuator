"""Train the slew MLP (models/model_slew) from a canonical prepared split.

Uses the frozen split and verified chunks from ``training.prepare``. Input: the last 11 base
gyro-z rates and the last 21 slew commands (every 3rd sample, 0.6 s), newest first. Target: the
next rate minus the current one. Heading is not an input, so the model is the same at every slew
angle. Gyro rates are read from each recording's IMU file in the dataset root recorded by the
prepared split manifest.

    uv run --project ../.. python -m training.prepare --out runs/booms
    uv run --project ../.. python -m training.train_slew --prepared runs/booms --out runs/slew

The result is written to ``--out/model`` in the same format as models/model_slew.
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

ROOT = Path(__file__).resolve().parents[1]
HV, HU, STRIDE = 11, 21, 3  # gyro taps, command taps, command stride
WARM = (HU - 1) * STRIDE  # samples of history before the first prediction
REST_LIMIT = 1e-3  # rad/s after 10 s at zero command from rest
SPLITS = ("train", "dev", "test")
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
    """Rows for indices k: [v[k], ..., v[k-10], u[k], u[k-3], ..., u[k-60]] (runtime order)."""
    return np.concatenate(
        [np.stack([v[k - i] for i in range(HV)], 1), np.stack([u[k - i * STRIDE] for i in range(HU)], 1)], 1
    )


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


def windows(segments, length, stride, device):
    """Free-run windows: (true history, commands, true future velocities) as tensors."""
    h, us, t = [], [], []
    for v, u in segments:
        for s in range(WARM, len(v) - length - 1, stride):
            h.append(v[s - np.arange(HV)])
            us.append(u[s - WARM : s + length])
            t.append(v[s + 1 : s + length + 1])
    return [torch.tensor(np.stack(a), device=device) for a in (h, us, t)]


def path_error(model, wins):
    """Mean |integrated angle error| [rad] over the windows."""
    h, u, t = wins
    with torch.no_grad():
        err = model.rollout(h, u, t.shape[1]) - t
    return float((torch.cumsum(err, 1) * 0.01).abs().mean())


def train(segments, args):
    torch.manual_seed(args.seed)
    cut = [int(0.9 * len(v)) for v, _ in segments]
    train_segs = [(v[:c], u[:c]) for (v, u), c in zip(segments, cut)]
    dev_segs = [(v[c:], u[c:]) for (v, u), c in zip(segments, cut)]
    k = [np.arange(WARM, len(v) - 1) for v, _ in train_segs]
    x = np.concatenate([features(v, u, i) for (v, u), i in zip(train_segs, k)])
    y = np.concatenate([(v[i + 1] - v[i])[:, None] for (v, _), i in zip(train_segs, k)])
    model = Slew(args.hidden, x, y, args.device)
    X, Y = torch.tensor(x, device=args.device), torch.tensor(y, device=args.device)
    rest = torch.zeros(1, HV + HU, device=args.device)

    # 1) One-step regression, with zero change at rest as an extra target.
    opt = torch.optim.Adam(model.net.parameters(), 1e-3)
    for _ in range(args.epochs):
        for idx in torch.randperm(len(X), device=args.device).split(1024):
            loss = (((model.delta(X[idx]) - Y[idx]) / model.ys) ** 2).mean() + (
                (model.delta(rest) / model.ys) ** 2
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.calibrate_rest()

    # 2) Free-run fine-tuning over 1 s; keep the best checkpoint on 10 s development rollouts.
    H, U, T = windows(train_segs, 100, 7, args.device)
    dev = windows(dev_segs, 1000, 250, args.device)
    opt = torch.optim.Adam(model.net.parameters(), 1e-4)
    best, state = float("inf"), None
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(H), (256,), device=args.device)
        err = model.rollout(H[idx], U[idx], 100) - T[idx]
        loss = (err**2).mean() / model.ys.squeeze() ** 2 + (torch.cumsum(err, 1) * 0.01).abs().mean()
        loss = loss + ((model.delta(rest) / model.ys) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            model.calibrate_rest()
            score = path_error(model, dev)
            print(json.dumps({"step": step, "dev_path_rad": round(score, 4)}), flush=True)
            if score < best:
                best, state = score, {n: p.clone() for n, p in model.net.state_dict().items()}
    model.net.load_state_dict(state)
    model.calibrate_rest()
    return model, best


def save(model, out: Path, info: dict):
    out.mkdir(parents=True, exist_ok=True)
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
        "units": {"joint_position": "rad", "joint_velocity": "rad/s", "command": "normalized_-1_to_1"},
        "model": {
            "hidden": list(model.hidden),
            "activation": "tanh",
            "in_dim": HV + HU,
            "out_dim": 1,
            "target": "delta_velocity",
        },
        "version": "slew",
        "heading_invariant": True,
        "simulation_joint_names": ["revolute_carriage"],
        "training": info,
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir())}
    (out / "release_manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", type=Path, default=ROOT / "runs/booms")
    p.add_argument("--dataset", type=Path, default=None, help="Override IMU dataset root from the manifest")
    p.add_argument("--out", type=Path, default=ROOT / "runs/slew")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--epochs", type=int, default=60, help="one-step regression epochs")
    p.add_argument("--steps", type=int, default=2000, help="free-run fine-tuning steps")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    segments_by_split = load(args.prepared, args.dataset)
    for split in SPLITS:
        segs = segments_by_split[split]
        print(f"{split}: {len(segs)} chunks, {sum(len(s.v) for s in segs)} rows", flush=True)
    segments = [(s.v, s.u) for s in segments_by_split["train"]]
    if not segments:
        raise ValueError("No active train slew chunks in the prepared split")
    print(f"{len(segments)} slew train chunks, {sum(len(v) for v, _ in segments) / 6000:.1f} min", flush=True)
    model, dev = train(segments, args)
    drift = model.rest_drift()
    manifest = json.loads((args.prepared / "split_manifest.json").read_text())
    dataset_root = args.dataset if args.dataset is not None else Path(manifest["dataset"])
    dataset_manifest = dataset_root / "dataset.json"
    info = dict(
        seed=args.seed,
        dev_path_rad=dev,
        rest_drift_rad_s=drift,
        dataset_sha256=_digest_file(dataset_manifest) if dataset_manifest.is_file() else None,
        split_manifest_sha256=_digest_file(args.prepared / "split_manifest.json"),
        prepared=str(args.prepared.resolve()),
        split_chunks={split: len(segments_by_split[split]) for split in SPLITS},
        split_rows={split: sum(len(s.v) for s in segments_by_split[split]) for split in SPLITS},
    )
    save(model, args.out / "model", info)
    print(json.dumps(info), flush=True)
    if drift > REST_LIMIT:
        print(f"Warning: drifts {drift:.4f} rad/s at rest; try another --seed", flush=True)


if __name__ == "__main__":
    main()
