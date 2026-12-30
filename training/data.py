"""Load the Hugging Face dataset as 100 Hz chunks, split into recordings to train on and recordings held out."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

DATASET = Path(__file__).resolve().parents[1] / "dataset/complete_dataset"


def load(dataset, dev=(), test=(), live=()):
    """Chunks for "train", "dev" and "test". A collection group, one driving session, is never divided between them.

    Each chunk has ``q`` [rad] and ``v`` [rad/s] for boom, arm, bucket and pitch, their valves ``u``, the slew valve
    ``u_rotate``, ``source_raw_row`` in the IMU file ``imu``, and its ``name`` and ``group``.
    ``live`` directories hold a ``ticks.csv`` from a controller run on the robot; each is a group ``live:<name>``.
    """
    dataset = Path(dataset)
    chunks = []
    for recording in json.loads((dataset / "dataset.json").read_text())["recordings"]:
        for name in recording["training_paths"]:
            with np.load(dataset / name) as data:
                chunk = {key: data[key] for key in ("q", "v", "u", "u_rotate", "source_raw_row")}
            chunk |= dict(
                name=Path(name).stem, group=recording["collection_group"], imu=dataset / recording["imu"]
            )
            chunks.append(chunk)
    for run in map(Path, live):
        chunks += [chunk | dict(name=run.name, group=f"live:{run.name}") for chunk in live_chunks(run)]
    unknown = {*dev, *test} - {chunk["group"] for chunk in chunks}
    if unknown or set(dev) & set(test):
        raise ValueError(f"Held-out groups must exist and be in one split only: {sorted(unknown)}")
    split = {"train": [], "dev": [], "test": []}
    for chunk in chunks:
        split["dev" if chunk["group"] in dev else "test" if chunk["group"] in test else "train"].append(chunk)
    return split


def live_chunks(run, max_gap=3, min_rows=300):
    """Contiguous 100 Hz chunks of a robot run; up to ``max_gap - 1`` lost ticks in a row are interpolated."""
    with (run / "ticks.csv").open(newline="") as stream:
        header, *rows = csv.reader(stream)
    column = dict(zip(header, np.array(rows, dtype=float).T))
    tick = column["tick"].astype(int)
    chunks = []
    for part in np.split(np.arange(len(tick)), np.flatnonzero(np.diff(tick) > max_gap) + 1):
        ticks = np.arange(tick[part[0]], tick[part[-1]] + 1)
        if len(ticks) < min_rows:
            continue
        held = part[np.searchsorted(tick[part], ticks, side="right") - 1]
        joints = ("boom", "arm", "bucket", "pitch")
        q, v = (
            np.stack([np.interp(ticks, tick[part], column[f"{name}_{j}"][part]) for j in joints], 1)
            for name in ("q", "v")
        )
        u = np.stack([column[f"applied_{j}"][held] for j in joints[:3]], 1)
        chunks.append({key: x.astype(np.float32) for key, x in dict(q=q, v=v, u=u).items()})
    return chunks
