"""Train the slew MLP (models/model_slew) from the complete dataset.

Uses every recording that drives the slew valve. Input: the last 11 base gyro-z rates and the
last 21 slew commands (every 3rd sample, 0.6 s), newest first. Target: the next rate minus the
current one. Heading is not an input, so the model is the same at every slew angle.

    uv run --project ../.. python -m training.train_slew --out runs/slew

The last 10% of each chunk is held out to pick the checkpoint. The result is written to
``--out/model`` in the same format as models/model_slew.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from actuators.hydraulic_actuator import MLP

ROOT = Path(__file__).resolve().parents[1]
HV, HU, STRIDE = 11, 21, 3  # gyro taps, command taps, command stride
WARM = (HU - 1) * STRIDE  # samples of history before the first prediction
REST_LIMIT = 1e-3  # rad/s after 10 s at zero command from rest


def load(dataset: Path):
    """One (v, u) pair of float32 arrays per slew training chunk; v is base gyro z [rad/s]."""
    manifest = json.loads((dataset / "dataset.json").read_text())
    segments = []
    for rec in manifest["recordings"]:
        chunks = [np.load(dataset / p) for p in rec["training_paths"]]
        if not chunks or max(np.mean(np.abs(c["u_rotate"]) > 0.05) for c in chunks) < 0.05:
            continue  # slew valve not exercised
        imu = dataset / rec["imu"]
        if not imu.exists():
            raise FileNotFoundError(f"{imu} missing: download recordings/*/imu.npz (see README)")
        gz = np.deg2rad(np.load(imu)["canonical_gyro_dps"][:, 0, 2].astype(np.float64))
        for c in chunks:
            segments.append((gz[c["source_raw_row"]].astype(np.float32), c["u_rotate"].astype(np.float32)))
    if not segments:
        raise ValueError("No slew recordings found")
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
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset/complete_dataset")
    p.add_argument("--out", type=Path, default=ROOT / "runs/slew")
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--epochs", type=int, default=60, help="one-step regression epochs")
    p.add_argument("--steps", type=int, default=2000, help="free-run fine-tuning steps")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    segments = load(args.dataset)
    print(f"{len(segments)} slew chunks, {sum(len(v) for v, _ in segments) / 6000:.1f} min", flush=True)
    model, dev = train(segments, args)
    drift = model.rest_drift()
    info = dict(
        seed=args.seed,
        dev_path_rad=dev,
        rest_drift_rad_s=drift,
        dataset_sha256=hashlib.sha256((args.dataset / "dataset.json").read_bytes()).hexdigest(),
    )
    save(model, args.out / "model", info)
    print(json.dumps(info), flush=True)
    if drift > REST_LIMIT:
        print(f"Warning: drifts {drift:.4f} rad/s at rest; try another --seed", flush=True)


if __name__ == "__main__":
    main()
