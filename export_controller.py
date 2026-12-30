"""Write the trained controller for the robot's ``kaivuri-policy-collect``.

    uv run --project ../.. python export_controller.py --out ../kaivuriprokkis/native_stack/controller

``controller.json`` describes ``controller.bin``: the network, the arm geometry, the self-collision table and a set
of reference cases which the robot program replays at every start.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hydraulic_controller.core import DT
from hydraulic_controller.kinematics import ACCELERATION, JOINT_MARGIN, CommandGovernor
from hydraulic_controller.policy import DEFAULT_CHECKPOINT, ControllerPolicy


@torch.no_grad()
def reference_cases(policy: ControllerPolicy, count: int = 64) -> dict[str, torch.Tensor]:
    """Random inputs and the valve commands the training code gives for them."""
    kin, plant, contract = policy.kin, policy.plant, policy.contract
    rng = torch.Generator().manual_seed(0)
    q = kin.sample_poses(count, generator=rng)
    q[:, 3] = 0.06 * torch.rand(count, generator=rng) - 0.03
    rates = 0.2 * torch.randn(count, plant.v_taps, 4, generator=rng)
    sent = 2 * torch.rand(count, plant.u_taps, 3, generator=rng) - 1
    twist = torch.randn(count, 3, generator=rng) * torch.tensor([0.05, 0.05, 0.2])
    gap = torch.randn(count, 3, generator=rng) * torch.tensor([0.02, 0.02, 0.06])
    ahead = 0.02 * torch.randn(count, len(policy.lookahead_s), 3, generator=rng)
    s = plant.reset(q) | {"command_history": sent}
    s["v_measured"][:, : plant.v_taps] = rates
    valves = policy(s, twist, gap, ahead)
    assert contract["observation_dim"] == plant.observation_dim + 3 * len(policy.lookahead_s)
    pose = kin.pose_jacobian(q)[0]
    return dict(q=q, rates=rates, sent=sent, twist=twist, gap=gap, ahead=ahead, pose=pose, valves=valves)


def export(checkpoint: Path, out: Path) -> Path:
    policy = ControllerPolicy(checkpoint)
    kin, actor, contract = policy.kin, policy.actor, policy.contract
    linear = [layer for layer in actor.mlp if isinstance(layer, torch.nn.Linear)]
    normalizer = actor.obs_normalizer
    arrays = {f"weight{i}": layer.weight for i, layer in enumerate(linear)}
    arrays |= {f"bias{i}": layer.bias for i, layer in enumerate(linear)}
    arrays |= {"input_mean": normalizer._mean[0], "input_scale": normalizer._std[0] + normalizer.eps}
    arrays |= {f"case_{name}": value for name, value in reference_cases(policy).items()}
    layout, chunks, offset = {}, [], 0
    for name, value in arrays.items():
        data = value.detach().cpu().numpy().astype("<f4")
        layout[name] = {"offset": offset, "shape": list(data.shape)}
        chunks.append(data.tobytes())
        offset += data.size
    grid = kin._grid.cpu().numpy()
    binary = b"".join(chunks) + np.packbits(grid.ravel(), bitorder="little").tobytes()
    description = {
        "format": "hydraulic-controller-v1",
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary).hexdigest(),
        "model_files": contract["model_files"],
        "sensors": contract["sensors"],
        "layers": len(linear),
        "arrays": layout,
        "floats": offset,
        "collision_cells": grid.shape[0],
        "geometry": {
            "base": kin.base.tolist(),
            "links": kin.links.tolist(),
            "angle0": kin.angle0,
            "limits": kin.limits.tolist(),
        },
        "policy_ticks": policy.decimation,
        "tick_s": DT,
        "lookahead_s": list(policy.lookahead_s),
        "gap_limit": contract["gap_limit"],
        "acceleration": ACCELERATION,
        "smooth_range_mm_s": contract["smooth_range_mm_s"],
        "governor": {
            "joint_speeds": contract["joint_speeds_rad_s"],
            "margin": contract["governor_margin"],
            "joint_margin": JOINT_MARGIN,
            "lookahead_s": CommandGovernor.LOOKAHEAD_S,
            "steps": CommandGovernor.STEPS,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "controller.bin").write_bytes(binary)
    (out / "controller.json").write_text(json.dumps(description, indent=1) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"Wrote {export(args.checkpoint, args.out).resolve()}")
