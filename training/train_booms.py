"""Train the boom, arm, bucket and carriage pitch MLP (models/model_booms) on the recordings.

    uv run --project ../.. python -m training.train_booms --out runs/booms

The network sees the joint angles, 0.4 s of joint rates and 0.6 s of valve commands, and predicts how the rates change
in the next 10 ms. It first learns single steps, then 1 s rollouts on its own predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss, smooth_l1_loss

from actuators.hydraulic_actuator import MLP, HydraulicActuatorNet
from training.data import DATASET, load

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/model_booms"
# Held out: one session to pick the checkpoint, one normal and one slow session to test it.
DEV_GROUPS = ["robot:1792603617494646-pid-67749"]
TEST_GROUPS = ["robot:1792676310556861-26765", "robot:1795021372535796-811282"]
DT = 0.01
V_TAPS, U_TAPS = 41, 61  # history the network sees [ticks]; of the valve history every 3rd tick
HORIZON = 100  # training rollout [ticks]
POSE_NOISE = 0.1  # joint angle offset per training window [rad]; keeps the model from memorizing sparse poses
LAYOUT = dict(target_mode="delta_velocity", include_q=True, hist_q=1, hist_qdot=41, qdot_stride=1, hist_u=21, u_stride=3)  # fmt: skip


class Predictor:
    """The runtime network, for batches. ``hidden`` replaces it with an untrained one of that size."""

    def __init__(self, path, device, hidden=None):
        self.src = HydraulicActuatorNet(path, device=device, sim_dt=DT)
        meta = self.src.meta
        different = {key: meta[key] for key, value in LAYOUT.items() if meta[key] != value}
        if different or (self.src.num_joints, self.src.num_commands) != (4, 3):
            raise ValueError(f"{path} does not have the inputs of model_booms: {different}")
        if hidden is not None:
            meta["model"] |= {"hidden": list(hidden), "activation": "elu"}
            self.src._model = MLP(meta["model"]["in_dim"], 4, hidden, "elu").to(device)
        self.net = self.src._model

    def next_velocity(self, q, vh, uh):
        """Rates after 10 ms, from angles [N, 4] and newest-first rate [N, 41, 4] and valve [N, 61, 3] histories."""
        x = torch.cat((q, vh.flatten(1), uh[:, ::3].flatten(1)), 1)
        return (
            vh[:, 0] + self.net((x - self.src._x_mean) / self.src._x_std) * self.src._y_std + self.src._y_mean
        )


class Windows:
    """All chunks on the GPU, with histories that are zero before the start of a chunk, like after a reset."""

    def __init__(self, chunks, device):
        self.q, self.v, self.u = [
            torch.tensor(np.concatenate([c[key] for c in chunks]), device=device) for key in ("q", "v", "u")
        ]
        self.lengths = [len(c["q"]) for c in chunks]
        self.starts = torch.tensor(np.cumsum([0, *self.lengths[:-1]]), device=device)

    def rows(self, ahead):
        """Rows with at least ``ahead`` more rows in their chunk."""
        return torch.cat(
            [torch.arange(s, s + n - ahead, device=s.device) for s, n in zip(self.starts, self.lengths)]
        )

    def history(self, values, ids, taps):
        start = self.starts[torch.searchsorted(self.starts, ids, right=True) - 1]
        rows = ids[:, None] - torch.arange(taps, device=ids.device)
        return values[rows.clamp_min(0)].masked_fill((rows < start[:, None]).unsqueeze(-1), 0.0)


def learn_steps(p, data, steps):
    """Set the normalisers and regress single steps, which gives the rollouts a usable start."""
    device, src = data.q.device, p.src
    rows = data.rows(1)

    def batch(ids):
        vh, uh = data.history(data.v, ids, V_TAPS), data.history(data.u, ids, U_TAPS)
        x = torch.cat((data.q[ids], vh.flatten(1), uh[:, ::3].flatten(1)), 1)
        return x, data.v[ids + 1] - data.v[ids]

    x, y = batch(rows[torch.randperm(len(rows), device=device)[:200_000]])
    src._x_mean, src._x_std = x.mean(0), x.std(0).clamp_min(1e-4)
    src._y_mean, src._y_std = y.mean(0), y.std(0).clamp_min(1e-5)
    opt = torch.optim.AdamW(p.net.parameters(), lr=1e-3, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    for step in range(1, steps + 1):
        x, y = batch(rows[torch.randint(len(rows), (2048,), device=device)])
        x[:, :4] += POSE_NOISE * torch.randn_like(x[:, :4])
        loss = mse_loss(p.net((x - src._x_mean) / src._x_std), (y - src._y_mean) / src._y_std)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if step % 5000 == 0:
            print(f"single steps {step}/{steps}: loss {loss.item():.3f}", flush=True)


def rollout_loss(p, data, ids):
    """Angle and rate errors of 1 s rollouts from rows ``ids``, plus motion predicted at rest."""
    scale = data.v.std(0).clamp_min(0.003)
    q, vh = data.q[ids], data.history(data.v, ids, V_TAPS)
    offset = POSE_NOISE * torch.randn_like(q)
    loss = 0.0
    for k in range(1, HORIZON + 1):
        v = p.next_velocity(q + offset, vh, data.history(data.u, ids + k - 1, U_TAPS))
        q = q + DT * v
        vh = torch.cat((v[:, None], vh[:, :-1]), 1)
        loss = loss + smooth_l1_loss(v / scale, data.v[ids + k] / scale)
        loss = loss + 2 * ((q - data.q[ids + k]) / (scale * DT * HORIZON)).square().mean()
    rest = p.next_velocity(
        data.q[ids], torch.zeros_like(vh), torch.zeros(len(ids), U_TAPS, 3, device=q.device)
    )
    return loss / HORIZON + 0.2 * (rest / scale).square().mean()


@torch.no_grad()
def evaluate(p, chunks, count=48):
    """Mean joint angle error [deg] of rollouts that only see the valves, and drift in 10 s with closed valves."""
    device = p.src.device

    def stack(rows):
        return torch.tensor(np.stack(rows), device=device)

    result = {}
    for seconds in (1, 10, 30):
        steps = seconds * 100
        cases = [(c, s) for c in chunks for s in range(100, len(c["q"]) - steps, steps)]
        if not cases:
            raise ValueError(f"No held-out chunk is longer than {seconds} s")
        picked = np.random.default_rng(731).choice(len(cases), min(count, len(cases)), replace=False)
        cases = [cases[i] for i in picked]
        q = stack([c["q"][s] for c, s in cases])
        vh = stack([c["v"][s - np.arange(V_TAPS)] for c, s in cases])
        truth = stack([c["q"][s + 1 : s + steps + 1] for c, s in cases])
        u = stack([c["u"][s - U_TAPS + 1 : s + steps] for c, s in cases])
        error = torch.zeros(4, device=device)
        for k in range(steps):
            v = p.next_velocity(q, vh, u[:, k : k + U_TAPS].flip(1))
            q = q + DT * v
            vh = torch.cat((v[:, None], vh[:, :-1]), 1)
            error += (q - truth[:, k]).abs().mean(0) / steps
        error = torch.rad2deg(error)
        result |= {f"{seconds}s": error[:3].mean().item(), f"{seconds}s_pitch": error[3].item()}
    # Poses spread over the chunks, so that a long one does not dominate.
    starts = sorted((s, i) for i, c in enumerate(chunks) for s in range(200, len(c["q"]), 2000))[:count]
    q = stack([chunks[i]["q"][s] for s, i in starts])
    q[:, 3] = 0
    start, vh = q, torch.zeros(len(q), V_TAPS, 4, device=device)
    for _ in range(1000):
        v = p.next_velocity(q, vh, torch.zeros(len(q), U_TAPS, 3, device=device))
        q = q + DT * v
        vh = torch.cat((v[:, None], vh[:, :-1]), 1)
    drift = torch.rad2deg((q - start).abs().mean(0))
    return result | {"rest": drift[:3].mean().item(), "rest_pitch": drift[3].item()}


def describe(errors):
    return (
        f"joint angle error {errors['1s']:.2f} / {errors['10s']:.2f} / {errors['30s']:.2f} deg over 1 / 10 / 30 s, "
        f"drift at rest {errors['rest']:.2f} deg in 10 s"
    )


def covered_poses(chunks, count=8192, cell=0.15, seconds=10.0):
    """Recorded joint poses [count, 4] spread evenly over the part of the workspace the model has data for.

    A cell of boom, arm and bucket angles [rad] counts once the arm moved in it for ``seconds``. Controllers train
    only from and toward these poses: elsewhere the network extrapolates and can, for example, predict that an open
    valve does not move the arm.
    """
    q = np.concatenate([c["q"][np.abs(c["v"][:, :3]).max(1) > 0.03] for c in chunks])
    _, cells, rows = np.unique(
        np.floor(q[:, :3] / cell).astype(int), axis=0, return_inverse=True, return_counts=True
    )
    weight = np.where(rows >= 100 * seconds, 1.0 / rows, 0.0)[cells.ravel()]
    return q[np.random.default_rng(0).choice(len(q), count, p=weight / weight.sum())].astype(np.float32)


def save(p, out, training):
    """Write what ``HydraulicActuatorNet`` loads; ``training`` is only for the reader."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("x_mean", "x_std", "y_mean", "y_std"):
        np.save(out / f"{name}.npy", getattr(p.src, f"_{name}").cpu().numpy())
    torch.save({key: value.cpu() for key, value in p.net.state_dict().items()}, out / "mlp_state_dict.pt")
    (out / "model_meta.json").write_text(json.dumps(p.src.meta | {"training": training}, indent=2) + "\n")


def train(args, split):
    torch.manual_seed(args.seed)
    data = Windows(split["train"], args.device)
    p = Predictor(args.model or DEFAULT_MODEL, args.device, None if args.model else args.hidden)
    p.net.train()
    if not args.model:
        learn_steps(p, data, args.pretrain_steps)
    rows = data.rows(HORIZON + 1)
    opt = torch.optim.AdamW(p.net.parameters(), lr=args.lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.01)
    best = float("inf")
    for step in range(1, args.steps + 1):
        loss = rollout_loss(p, data, rows[torch.randint(len(rows), (1024,), device=args.device)])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p.net.parameters(), 2.0)
        opt.step()
        schedule.step()
        if step % 500 == 0 or step == args.steps:
            errors = evaluate(p, split["dev"])
            score = errors["10s"] + errors["10s_pitch"] + errors["rest"] + errors["rest_pitch"]
            print(f"rollouts {step}/{args.steps}: loss {loss.item():.4f}, dev {describe(errors)}", flush=True)
            if score < best:  # never true for NaN
                best = score
                save(p, args.out, dict(seed=args.seed, step=step, held_out=args.dev + args.test, dev=errors))
    if best == float("inf"):
        raise FloatingPointError("Training diverged")
    np.save(args.out / "poses.npy", covered_poses(split["train"]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/booms", help="New model directory")
    parser.add_argument("--evaluate", type=Path, metavar="MODEL", help="Only score this model")
    parser.add_argument("--model", type=Path, help="Continue from this model instead of from scratch")
    parser.add_argument("--live", nargs="*", type=Path, default=[], help="Robot runs with a ticks.csv to add")
    parser.add_argument(
        "--dev", nargs="+", default=DEV_GROUPS, help="Collection groups that pick the checkpoint"
    )
    parser.add_argument(
        "--test", nargs="*", default=TEST_GROUPS, help="Collection groups for the final score"
    )
    parser.add_argument("--hidden", nargs="+", type=int, default=[256, 256], help="Layer sizes")
    parser.add_argument(
        "--pretrain_steps", type=int, default=20000, help="Single-step updates before the rollouts"
    )
    parser.add_argument("--steps", type=int, default=5000, help="Rollout updates")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.evaluate and (args.out / "model_meta.json").exists():
        parser.error(f"{args.out} already has a model; choose another --out")
    split = load(args.dataset, args.dev, args.test, args.live)
    if not args.evaluate:
        train(args, split)
    p = Predictor(args.evaluate or args.out, args.device)
    for name in ("dev", "test"):
        if split[name]:
            print(f"{name}: {describe(evaluate(p, split[name]))}")


if __name__ == "__main__":
    main()
