"""Prepare manifest-grouped canonical NPZ data for training.train_booms and training.train_slew.

Run from the actuator repository with the parent Isaac Lab environment:
uv run --project ../.. python -m training.prepare --out runs/booms

``--live`` adds logs of controller runs on the robot (directories with a ``ticks.csv`` from the robot's
``tools/ppo_live.py``). Each is a collection group of its own, named ``live:<directory>``. They carry no slew data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Recordings the released model_booms never trained on: one to pick the checkpoint, one normal and one slow to test it.
DEV_GROUPS = ["robot:1792603617494646-pid-67749"]
TEST_GROUPS = ["robot:1792676310556861-26765", "robot:1795021372535796-811282"]
SLEW_FIELDS = ("u_rotate", "source_raw_row", "source_control_row", "command_timestamp_s", "state_age_s")
TIMESTAMP_TOLERANCE_S = 1e-6


def _digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_slew_fields(chunk, name: str, n: int, recording: dict) -> dict | None:
    """Validate all-or-nothing slew fields; return them for IMU row-bound checks."""
    present = [key for key in SLEW_FIELDS if key in chunk.files]
    if not present:
        return None
    missing = [key for key in SLEW_FIELDS if key not in chunk.files]
    if missing:
        raise ValueError(f"Incomplete slew fields (missing {', '.join(missing)}): {name}")
    arrays = {}
    for key in SLEW_FIELDS:
        value = chunk[key]
        if value.shape != (n,):
            raise ValueError(f"Invalid {key} shape {value.shape}: {name}")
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
        limit = recording.get(limit_key)
        if limit is not None and rows.max() >= limit:
            raise ValueError(f"{key} outside recording {limit_key}={limit}: {name}")
    if np.any(np.diff(arrays["command_timestamp_s"]) < -TIMESTAMP_TOLERANCE_S):
        raise ValueError(f"Decreasing command_timestamp_s: {name}")
    if arrays["state_age_s"].min() < 0:
        raise ValueError(f"Negative state_age_s: {name}")
    return arrays


def live_chunks(run: Path, max_gap: int = 3, min_rows: int = 300) -> list[dict[str, np.ndarray]]:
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
        arrays = {"t": (ticks - ticks[0]) * 0.01}
        arrays |= {k: x.astype(np.float32) for k, x in dict(q=q, v=v, target_q=q, target_v=v, u=u).items()}
        chunks.append(arrays)
    return chunks


def prepare(root: Path, out: Path, dev_groups: list[str], test_groups: list[str], live=()) -> dict:
    """Keep collection groups whole and verify each chunk before copying it."""
    manifest_path = root / "dataset.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != "kaivuri-complete-actuator-v1" or manifest["training_hz"] != 100:
        raise ValueError("Expected the canonical complete actuator dataset at 100 Hz")
    live = {f"live:{run.name}": run for run in live}
    available = {r["collection_group"] for r in manifest["recordings"]} | live.keys()
    dev, test = set(dev_groups), set(test_groups)
    if not dev or dev & test or not (dev | test) <= available or not available - dev - test:
        raise ValueError("Require disjoint known train/dev/test groups and nonempty train/dev")
    if (out / "data").exists() or (out / "split_manifest.json").exists():
        raise FileExistsError("Use a fresh output directory to preserve the frozen split")

    root_resolved = root.resolve()
    seen_sources, seen_basenames = {}, {}
    for rec in manifest["recordings"]:
        for name in rec["training_paths"]:
            source = (root / name).resolve()
            if not source.is_relative_to(root_resolved):
                raise ValueError(f"Chunk escapes dataset root: {name}")
            if source in seen_sources:
                raise ValueError(f"Duplicate source path in manifest: {name} and {seen_sources[source]}")
            basename = source.name
            if basename in seen_basenames:
                raise ValueError(
                    f"Basename collision across manifest training_paths: "
                    f"{seen_basenames[basename]} and {name}"
                )
            seen_sources[source] = name
            seen_basenames[basename] = name

    rows, imu_cache = [], {}
    output_hashes = manifest.get("output_sha256", {})
    for rec in manifest["recordings"]:
        group = rec["collection_group"]
        split = "dev" if group in dev else "test" if group in test else "train"
        imu_name = rec.get("imu")
        imu_sha256 = imu_m = None
        if imu_name is not None:
            imu_path = (root / imu_name).resolve()
            if not imu_path.is_relative_to(root_resolved):
                raise ValueError(f"IMU path escapes dataset root: {imu_name}")
            if imu_name not in imu_cache:
                if imu_path.exists():
                    imu_sha256 = _digest_file(imu_path)
                    expected = output_hashes.get(imu_name)
                    if expected is not None and imu_sha256 != expected:
                        raise ValueError(f"IMU checksum mismatch: {imu_name}")
                    with np.load(imu_path, allow_pickle=False) as imu_data:
                        if "canonical_gyro_dps" not in imu_data.files:
                            raise ValueError(f"Missing canonical_gyro_dps: {imu_name}")
                        gyro = imu_data["canonical_gyro_dps"]
                        if gyro.ndim != 3 or gyro.shape[1:] != (4, 3) or not np.isfinite(gyro).all():
                            raise ValueError(f"Invalid canonical_gyro_dps: {imu_name}")
                        if gyro.shape[0] < 1:
                            raise ValueError(f"Empty canonical_gyro_dps: {imu_name}")
                        imu_m = gyro.shape[0]
                else:
                    imu_sha256, imu_m = None, None
                imu_cache[imu_name] = (imu_sha256, imu_m)
            else:
                imu_sha256, imu_m = imu_cache[imu_name]
        for name in rec["training_paths"]:
            source = root / name
            digest = _digest_file(source)
            if digest != output_hashes.get(name):
                raise ValueError(f"Chunk checksum mismatch: {name}")
            with np.load(source, allow_pickle=False) as c:
                t = c["t"]
                if t.ndim != 1 or t.size < 300:
                    raise ValueError(f"Invalid timestamp array shape: {name}")
                n = t.size
                if not np.isfinite(t).all() or not np.allclose(np.diff(t), 0.01, atol=1e-9, rtol=0):
                    raise ValueError(f"Non-contiguous 100 Hz chunk: {name}")
                for key, width in (("q", 4), ("v", 4), ("target_q", 4), ("target_v", 4), ("u", 3)):
                    if c[key].shape != (n, width) or not np.isfinite(c[key]).all():
                        raise ValueError(f"Invalid {key}: {name}")
                if not np.array_equal(c["q"], c["target_q"]) or not np.array_equal(c["v"], c["target_v"]):
                    raise ValueError(f"Expected unsmoothed canonical targets: {name}")
                slew = _validate_slew_fields(c, name, n, rec)
            if slew is not None and imu_m is not None and slew["source_raw_row"].max() >= imu_m:
                raise ValueError(f"source_raw_row outside IMU rows ({imu_m}): {name}")
            rows.append(
                dict(
                    source=name,
                    split=split,
                    recording=rec["id"],
                    collection_group=group,
                    generation=rec["generation"],
                    rows=n,
                    sha256=digest,
                    imu=imu_name,
                    imu_sha256=imu_sha256,
                    raw_rows=rec.get("raw_rows"),
                    control_rows=rec.get("control_rows"),
                )
            )
    # Validate the entire input before creating the prepared corpus.
    for row in rows:
        destination = out / "data" / row["split"] / Path(row["source"]).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / row["source"], destination)
    for group, run in live.items():
        split = "dev" if group in dev else "test" if group in test else "train"
        for i, arrays in enumerate(live_chunks(run)):
            destination = out / "data" / split / f"live_{run.name}_{i:03d}.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez(destination, **arrays)
            rows.append(
                dict(
                    source=f"live/{destination.name}",
                    split=split,
                    recording=run.name,
                    collection_group=group,
                    generation="live",
                    rows=len(arrays["t"]),
                    sha256=_digest_file(destination),
                    imu=None,
                )
            )
    report = dict(
        dataset_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        dataset=str(root.resolve()),
        sensor_contract=manifest["sensor_contract"],
        split_unit="collection_group",
        target="canonical same-packet gyro; no smoothing",
        groups={"train": sorted(available - dev - test), "dev": sorted(dev), "test": sorted(test)},
        chunks=rows,
    )
    (out / "split_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset/complete_dataset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev-groups", nargs="+", default=DEV_GROUPS)
    parser.add_argument("--test-groups", nargs="*", default=TEST_GROUPS)
    parser.add_argument(
        "--live", nargs="*", type=Path, default=[], help="Robot run directories with ticks.csv"
    )
    args = parser.parse_args()
    report = prepare(args.dataset, args.out, args.dev_groups, args.test_groups, args.live)
    print(
        json.dumps(
            {
                "groups": report["groups"],
                "rows": {
                    split: sum(c["rows"] for c in report["chunks"] if c["split"] == split)
                    for split in ("train", "dev", "test")
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
