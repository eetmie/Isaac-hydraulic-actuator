"""Train the slew MLP (models/model_slew) on the recordings which turn the cabin.

    uv run --project ../.. python -m training.train_slew --out runs/slew

The network sees 0.1 s of slew rates and 0.6 s of valve commands and predicts how the rate changes in the next 10 ms.
It does not see the heading, so it is the same at every slew angle. The rate is the gyro z of the base. The network
first learns single steps, then 1 s rollouts on its own predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from actuators.hydraulic_actuator import MLP
from training.data import DATASET, load

ROOT = Path(__file__).resolve().parents[1]
DEV_GROUPS = ["robot:1797853211300375-872133"]  # held out to pick the checkpoint
DT = 0.01
HV, HU, STRIDE = 11, 21, 3  # rate taps, valve taps, ticks between valve taps
WARM = (HU - 1) * STRIDE  # valve history before a window [ticks]


def slew_motion(chunks):
    """(rates [rad/s], valve commands) of every chunk which slews at least 5 % of the time."""
    segments, gyro, path = [], None, None
    for chunk in chunks:
        if np.mean(np.abs(chunk["u_rotate"]) > 0.05) < 0.05:
            continue
        if chunk["imu"] != path:
            path = chunk["imu"]
            with np.load(path) as imu:
                gyro = np.deg2rad(imu["canonical_gyro_dps"][:, 0, 2])
        segments.append(
            (gyro[chunk["source_raw_row"]].astype(np.float32), chunk["u_rotate"].astype(np.float32))
        )
    return segments


def windows(segments, length, stride, device):
    """Newest-first rate histories, valves from ``WARM`` before the start, and the rates which follow.

    Histories are zero before the start of a chunk, like after a reset.
    """
    histories, valves, targets = [], [], []
    for v, u in segments:
        starts = np.arange(0, len(v) - length, stride)[:, None]
        padded_v, padded_u = np.r_[np.zeros(HV - 1, v.dtype), v], np.r_[np.zeros(WARM, u.dtype), u]
        histories.append(padded_v[starts + HV - 1 - np.arange(HV)])
        valves.append(padded_u[starts + np.arange(WARM + length)])
        targets.append(v[starts + 1 + np.arange(length)])
    if not sum(map(len, targets)):
        raise ValueError(f"No slew chunk is longer than {length * DT:g} s")
    return [torch.tensor(np.concatenate(x), device=device) for x in (histories, valves, targets)]


class Slew:
    """The network and its normalisers, in batches."""

    def __init__(self, hidden, x, y):
        self.hidden = list(hidden)
        self.net = MLP(HV + HU, 1, hidden, "tanh").to(x.device)
        self.x_mean, self.x_std = x.mean(0), x.std(0, correction=0) + 1e-6
        self.y_mean, self.y_std = y.mean(0), y.std(0, correction=0) + 1e-6

    def delta(self, x):
        return self.net((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean

    def rollout(self, history, u):
        """Rates [N, T] from rate histories [N, HV] and valves [N, WARM + T]."""
        taps = WARM - torch.arange(HU, device=u.device) * STRIDE
        rates = []
        for k in range(u.shape[1] - WARM):
            v = history[:, :1] + self.delta(torch.cat((history, u[:, k + taps]), 1))
            rates.append(v)
            history = torch.cat((v, history[:, :-1]), 1)
        return torch.cat(rates, 1)

    @torch.no_grad()
    def stop_at_rest(self):
        """Shift the last bias so that no motion and closed valves predict exactly no motion."""
        self.net.net[-1].bias -= (self.delta(torch.zeros_like(self.x_mean)[None]) / self.y_std)[0]


@torch.no_grad()
def angle_error(model, data):
    """Mean slew angle error [deg] of rollouts which only see the valves."""
    history, u, target = data
    return torch.rad2deg(((model.rollout(history, u) - target).cumsum(1) * DT).abs().mean()).item()


def train(segments, dev_segments, hidden=(64, 64), epochs=60, steps=2000, seed=3, device="cuda:0"):
    """The model with the lowest 10 s angle error on the held-out recordings, and that error [deg]."""
    torch.manual_seed(seed)
    history, u, target = windows(segments, 1, 1, device)
    x = torch.cat((history, u[:, WARM - torch.arange(HU, device=device) * STRIDE]), 1)
    y = target - history[:, :1]
    model = Slew(hidden, x, y)
    rest = torch.zeros_like(x[:1])

    def update(opt, loss):
        loss = loss + (model.delta(rest) / model.y_std).square().mean()  # and stand still at rest
        opt.zero_grad()
        loss.backward()
        opt.step()

    opt = torch.optim.AdamW(model.net.parameters(), lr=1e-3, weight_decay=0.0)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), device=device).split(1024):
            update(opt, ((model.delta(x[ids]) - y[ids]) / model.y_std).square().mean())

    history, u, target = windows(segments, 100, 7, device)
    dev = windows(dev_segments, 1000, 250, device)
    best, best_state = float("inf"), None
    opt = torch.optim.AdamW(model.net.parameters(), lr=1e-4, weight_decay=0.0)
    for step in range(steps + 1):
        if step:
            ids = torch.randint(len(history), (256,), device=device)
            error = model.rollout(history[ids], u[ids]) - target[ids]
            update(opt, (error / model.y_std).square().mean() + (error.cumsum(1) * DT).abs().mean())
        if step % 100 == 0 or step == steps:
            model.stop_at_rest()
            error = angle_error(model, dev)
            print(f"rollouts {step}/{steps}: dev angle error {error:.2f} deg over 10 s", flush=True)
            if error < best:  # never true for NaN
                best = error
                best_state = {key: value.clone() for key, value in model.net.state_dict().items()}
    if best_state is None:
        raise FloatingPointError("Training diverged")
    model.net.load_state_dict(best_state)
    return model, best


def save(model, out, training):
    """Write what ``HydraulicActuatorNet`` loads; ``training`` is only for the reader."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("x_mean", "x_std", "y_mean", "y_std"):
        np.save(out / f"{name}.npy", getattr(model, name).cpu().numpy())
    torch.save({key: value.cpu() for key, value in model.net.state_dict().items()}, out / "mlp_state_dict.pt")
    meta = {
        "version": "slew",
        "dt": DT,
        "target_mode": "delta_velocity",
        "include_q": False,
        "hist_q": 1,
        "hist_qdot": HV,
        "qdot_stride": 1,
        "hist_u": HU,
        "u_stride": STRIDE,
        "q_cols": ["joint_pos_slew"],
        "qdot_cols": ["joint_vel_slew"],
        "u_cols": ["combined_cmd_rotate"],
        "simulation_joint_names": ["revolute_carriage"],
        "model": {
            "hidden": model.hidden,
            "activation": "tanh",
            "in_dim": HV + HU,
            "out_dim": 1,
            "target": "delta_velocity",
        },
        "training": training,
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/slew", help="New model directory")
    parser.add_argument(
        "--dev", nargs="+", default=DEV_GROUPS, help="Collection groups that pick the checkpoint"
    )
    parser.add_argument("--hidden", nargs="+", type=int, default=[64, 64], help="Layer sizes")
    parser.add_argument("--epochs", type=int, default=60, help="Passes over the single steps")
    parser.add_argument("--steps", type=int, default=2000, help="Rollout updates")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (args.out / "model_meta.json").exists():
        parser.error(f"{args.out} already has a model; choose another --out")
    split = load(args.dataset, args.dev)
    segments, dev = slew_motion(split["train"]), slew_motion(split["dev"])
    model, error = train(segments, dev, args.hidden, args.epochs, args.steps, args.seed, args.device)
    save(model, args.out, dict(seed=args.seed, held_out=args.dev, dev_deg_10s=error))
    print(f"dev: angle error {error:.2f} deg over 10 s")


if __name__ == "__main__":
    main()
