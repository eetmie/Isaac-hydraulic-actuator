"""Add committed kaivuri-mlp-collect strips to dataset/complete_dataset, then revalidate it.

Ports the robot_gen2 path of the removed builder (86a63da^:training/dataset_build/
expand_gen2_dataset.py) so new native strips get the same arrays, chunks and checks
as the 2026-10/11 robot recordings. Run from the actuator repository:

    uv run --project ../.. python -m training.dataset_add add drive_log_EXACT.csv [...]
    uv run --project ../.. python -m training.dataset_add validate

`add` builds a hard-linked staging copy, verifies it, then swaps it in and keeps the
old tree as `complete_dataset.prev` (hard links, so nearly free). Existing files are
never written in place. `--pump-not-recorded` is for strips recorded with the pump
channel left at minimum while hydraulic power came from elsewhere (2026-12-21 slew):
pump_on is then ignored for validity and the recording says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from training.drive_logs import native_manifest
from training.offline_fusion import replay

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset/complete_dataset"
ROLES = ("base", "boom", "arm", "bucket")
DT, MAX_AGE, GAP_S = 0.01, 0.03, 0.01
MOUNT = 2 * np.arctan2([0, 0.12057, 0.0087265, 0], [1, 0.9927048, 0.9999619, 1])
CARRIAGE_ZERO = -0.004821687005460262
PUMP_NOTE = "pump channel at minimum; hydraulic power confirmed by operator (pump_on not a validity gate)"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    Path(path).unlink(missing_ok=True)  # never write through a hard link shared with the old tree
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def unwrap(values):
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite device clock")
    return v + np.cumsum(np.r_[0, np.diff(v) < -(2**31)]) * 2**32


def runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edge[::2], edge[1::2]))


def positions(quats):
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    pitch = np.arctan2(-2 * (x * z - w * y), 1 - 2 * (x * x + y * y)) - MOUNT
    relative = np.arctan2(np.sin(np.diff(pitch, axis=-1)), np.cos(np.diff(pitch, axis=-1)))
    return np.concatenate([relative, pitch[..., :1] - CARRIAGE_ZERO], axis=-1).astype(np.float32)


def rates(gyro):
    g = np.asarray(gyro)[..., 1]
    return np.deg2rad(np.concatenate([np.diff(g, axis=-1), g[..., :1]], axis=-1)).astype(np.float32)


def column_arrays(frame):
    arrays = {}
    for col in frame:
        s = frame[col]
        arrays[col] = s.to_numpy() if pd.api.types.is_numeric_dtype(s) else s.fillna("").to_numpy(dtype=str)
        if arrays[col].dtype.kind == "O":
            raise ValueError(f"Object array in numeric input: {col}")
    return arrays


def frozen_mask(t, g, a):
    frozen = np.zeros(len(t), bool)
    for role in range(4):
        same = np.r_[False, (np.diff(np.c_[g[:, role], a[:, role]], axis=0) == 0).all(axis=1)]
        for lo, hi in runs(same):
            lo = max(0, lo - 1)
            if t[hi - 1] - t[lo] >= 100000:
                frozen[lo:hi] = True
    return frozen


def aligned_drive(d, clock, raw_q, gyro, raw_valid, gate_pump):
    """Use the packet explicitly named by the logged pose, never a future packet."""
    state = d.state_imu_ts_us.to_numpy(dtype=float)
    ok = np.isfinite(state) & (state >= 0)
    if not ok.any():
        raise ValueError("No valid recorded pose timestamps")
    unwrapped = np.full(len(state), np.nan)
    unwrapped[ok] = unwrap(state[ok])
    unwrapped += round((clock[0] - unwrapped[np.flatnonzero(ok)[0]]) / 2**32) * 2**32
    ids = np.clip(np.searchsorted(clock, unwrapped, side="right") - 1, 0, len(clock) - 1)
    matched = ok & (clock[ids] == unwrapped)
    valid = matched & raw_valid[ids]
    for col in ("cmd_age_s", "state_age_s"):
        v = d[col].to_numpy()
        valid &= np.isfinite(v) & (v >= 0) & (v <= MAX_AGE)
    valid &= d.cmd_stale.to_numpy() == 0
    commands = d[[f"combined_cmd_{n}" for n in ("rotate", "lift", "tilt", "scoop")]].to_numpy()
    valid &= np.isfinite(commands).all(axis=1) & (np.abs(commands) <= 1.000001).all(axis=1)
    gates = ("pump_on", "pump_enabled") if gate_pump else ()
    for col in (*gates, "write_ok", "imu_valid", "input_valid", "controller_valid"):
        if col in d:
            valid &= d[col].to_numpy() == 1
    q, v = positions(raw_q[ids]), rates(gyro[ids])
    q[~matched] = np.nan
    v[~matched] = np.nan
    return ids, matched, valid, q, v, commands


def training_chunks(d, valid, q, v, commands, raw_ids):
    stamp = d.timestamp.to_numpy()
    if np.any(np.diff(stamp) <= 0):
        raise ValueError("Non-increasing control clock")
    connected = (np.diff(stamp) <= MAX_AGE) & (np.diff(d.sample_idx.to_numpy()) == 1)
    for lo, hi in runs(valid):
        cuts = [lo, *list(lo + 1 + np.flatnonzero(~connected[lo : hi - 1])), hi]
        for start, stop in zip(cuts[:-1], cuts[1:]):
            ticks = np.arange(np.ceil(stamp[start] / DT) * DT, stamp[stop - 1] + 1e-9, DT)
            if len(ticks) < 321:
                continue
            rows = np.searchsorted(stamp, ticks, side="right") - 1
            age = ticks - stamp[rows]
            fresh = (d.cmd_age_s.to_numpy()[rows] + age <= MAX_AGE) & (
                d.state_age_s.to_numpy()[rows] + age <= MAX_AGE
            )
            for a, b in runs(fresh):
                a, b = a + 10, b - 10  # same edge trim as training.drive_logs
                if b - a < 300:
                    continue
                take = rows[a:b]
                yield dict(
                    t=ticks[a:b],
                    q=q[take],
                    v=v[take],
                    u=commands[take, 1:].astype(np.float32),
                    target_q=q[take],
                    target_v=v[take],
                    u_rotate=commands[take, 0].astype(np.float32),
                    source_control_row=take,
                    source_raw_row=raw_ids[take],
                    command_timestamp_s=stamp[take],
                    state_age_s=d.state_age_s.to_numpy()[take] + age[a:b],
                )


def process(manifest, stage, drive, pump_recorded, robot_dir, source_folder=None):
    """One native strip -> recordings/<id>/{imu,control}.npz, chunks and sidecars (robot_gen2 path)."""
    native = native_manifest(drive, required=True)
    assert native["complete"] and not native["dry_pwm"] and not native["dropped"]
    sensor = native["sensor_contract"]
    assert sensor["roles"] == list(ROLES) and sensor["axis_aligned_y"]
    assert np.allclose(sensor["mount_pitch_rad"], MOUNT, atol=1e-8, rtol=0)
    assert abs(sensor["carriage_pitch_zero_rad"] - CARRIAGE_ZERO) < 1e-8
    rec_id = drive.stem.removeprefix("drive_log_")
    raw_path = drive.with_name(f"imu_raw_{rec_id}.csv")
    dh, rh = sha(drive), sha(raw_path)
    if any(
        r["input_sha256"] == {"drive": dh, "raw": rh} or r["id"] == rec_id for r in manifest["recordings"]
    ):
        raise ValueError(f"{rec_id} is already in the dataset")
    d, r = pd.read_csv(drive), pd.read_csv(raw_path)
    folder = stage / "recordings" / rec_id
    folder.mkdir(parents=True)
    original_q = np.stack([r[[f"imu_{x}_q{c}" for c in "wxyz"]].to_numpy() for x in ROLES], 1)
    g = np.stack([r[[f"imu_{x}_g{c}_dps" for c in "xyz"]].to_numpy() for x in ROLES], 1)
    a = np.stack([r[[f"imu_{x}_a{c}_g" for c in "xyz"]].to_numpy() for x in ROLES], 1)
    assert all(np.isfinite(v).all() for v in (original_q, g, a))
    assert np.all(np.linalg.norm(original_q, axis=-1) > 0.5)
    accel_norm = np.linalg.norm(a, axis=-1)
    missing, low_g = (accel_norm == 0).any(axis=1), (accel_norm <= 0.1).any(axis=1)
    t = unwrap(r.device_ts_us.to_numpy())
    assert np.all(np.diff(t) > 0)
    cuts = np.r_[0, np.flatnonzero(np.diff(t) > GAP_S * 1e6) + 1, len(t)]
    q = original_q.astype(np.float32)  # robot gen2 attitudes are preserved, not replayed
    clipping = (np.abs(a) >= 4.0 - 4 * 4.0 / 32768).any(axis=(1, 2)) | (
        np.abs(g) >= 573.44 * (1 - 2 / 32768)
    ).any(axis=(1, 2))
    frozen = frozen_mask(t, g, a)
    raw_valid = ~clipping & ~frozen & ~missing
    raw = column_arrays(r)
    raw.update(
        device_ts_us_unwrapped=t.astype(np.uint64),
        canonical_quat_wxyz=q,
        canonical_gyro_dps=g.astype(np.float32),
        canonical_accel_g=a.astype(np.float32),
        fusion_flags=np.full((len(t), 4), 255, np.uint8),
        fusion_settled=np.ones(len(t), bool),
        clipping=clipping,
        frozen=frozen,
        low_gravity=low_g,
        missing_sensor_data=missing,
        valid=raw_valid,
    )
    np.savez_compressed(folder / "imu.npz", **raw)
    ids, matched, valid, cq, cv, commands = aligned_drive(d, t, q, g, raw_valid, pump_recorded)
    valid &= d.dry_pwm.to_numpy() == 0
    availability = (d.post_write_ns.to_numpy() - r.host_read_ns.to_numpy()[ids]) / 1e9
    valid &= np.isfinite(availability) & (availability >= 0) & (availability <= MAX_AGE)
    td = d.copy()
    td["state_age_s"] = np.maximum(d.state_age_s.to_numpy(), availability)
    control = column_arrays(d)
    control.update(
        canonical_q=cq,
        canonical_v=cv,
        canonical_imu_row=np.where(matched, ids, -1),
        canonical_state_age_s=td.state_age_s.to_numpy(),
        valid=valid,
        canonical_availability_age_s=availability,
    )
    np.savez_compressed(folder / "control.npz", **control)
    paths, used = [], 0
    for i, chunk in enumerate(training_chunks(td, valid, cq, cv, commands, ids)):
        dst = stage / "training/unsplit" / f"{rec_id}_{i:03d}.npz"
        np.savez_compressed(dst, **chunk)
        paths.append(str(dst.relative_to(stage)))
        used += len(chunk["t"])
    sidecars = [f"session_{rec_id}.json", f"excitation_{rec_id}.json", *native.get("attachments", {})]
    for name in sidecars:
        shutil.copy2(drive.parent / name, folder / name)
    # Offline comparison with the maintained audited replay, as recorded for earlier robot strips.
    replayed, _, _ = replay(t, g, a, original_q, settling_seconds=0)
    diff = positions(replayed) - positions(original_q)
    keep = np.zeros(len(t), bool)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        keep[lo:hi] = (t[lo:hi] - t[lo]) >= 30e6
    error = np.degrees(np.abs(np.arctan2(np.sin(diff), np.cos(diff))))[keep]
    fusion = manifest["fusion_target"]
    rec = dict(
        id=rec_id,
        generation="robot_gen2",
        source_folder=source_folder or f"robot_{Path(robot_dir).name}",
        input_drive=f"pikkumasi2tb:{robot_dir}/{drive.name}",
        input_raw=f"pikkumasi2tb:{robot_dir}/{raw_path.name}",
        input_sha256={"drive": dh, "raw": rh},
        gyro_scale_applied=1.0,
        validation_named=False,
        processing_generation="gen2",
        fusion="recorded_gen2_preserved",
        fusion_settings=dict(
            gain=fusion["ahrsGain"],
            rejection_deg=fusion["ahrsAccelRejection"],
            recovery_s=fusion["ahrsRecoveryPeriodS"],
        ),
        raw_rows=len(r),
        control_rows=len(d),
        duration_s=float(d.timestamp.iloc[-1] - d.timestamp.iloc[0]),
        raw_gap_count=len(cuts) - 2,
        settling_excluded_raw_rows=0,
        clipped_raw_rows=int(clipping.sum()),
        frozen_raw_rows=int(frozen.sum()),
        transient_low_gravity_rows=int(low_g.sum()),
        missing_sensor_rows=int(missing.sum()),
        matched_control_rows=int(matched.sum()),
        valid_control_rows=int(valid.sum()),
        training_usable_s=used * DT,
        training_paths=paths,
        sidecars=sidecars,
        imu=str((folder / "imu.npz").relative_to(stage)),
        control=str((folder / "control.npz").relative_to(stage)),
        source_session_id=native["collection_id"],
        collector=native["collector"],
        native_manifest_complete=True,
        collection_group="robot:" + native["collection_id"],
        pump_state_recorded=pump_recorded,
        # None: strip shorter than the 30 s replay settle, nothing to compare.
        offline_vs_recorded_p99_deg=np.percentile(error, 99, axis=0).tolist() if len(error) else None,
    )
    if not pump_recorded:
        rec["pump_note"] = PUMP_NOTE
    write_json(folder / "recording.json", rec)
    manifest["recordings"].append(rec)
    print(rec_id, "training min", round(used * DT / 60, 3), "chunks", len(paths), flush=True)


def validate(root):
    """The removed validate_gen2_dataset.py checks, without its fixed recording counts."""
    manifest = json.loads((root / "dataset.json").read_text())
    assert (
        manifest["normalized_generation"] == "gen2" and manifest["fusion_target"]["ahrsAccelRejection"] == 5
    )
    for name, expected in manifest["output_sha256"].items():
        if name != "validation.json":  # rewritten by this check
            assert sha(root / name) == expected, name
    count = rows = flagged = 0
    min_age, max_age, peak = float("inf"), 0.0, 0.0
    per_gen = {}
    for rec in manifest["recordings"]:
        assert rec["processing_generation"] == "gen2"
        assert rec["fusion_settings"] == {"gain": 0.5, "rejection_deg": 5.0, "recovery_s": 2.0}
        raw = np.load(root / rec["imu"], allow_pickle=False)
        control = np.load(root / rec["control"], allow_pickle=False)
        assert (
            len(raw["device_ts_us"]) == rec["raw_rows"] and len(control["timestamp"]) == rec["control_rows"]
        )
        assert np.all(np.diff(raw["device_ts_us_unwrapped"]) > 0)
        quat, gyro, accel = raw["canonical_quat_wxyz"], raw["canonical_gyro_dps"], raw["canonical_accel_g"]
        assert quat.shape == (rec["raw_rows"], 4, 4) and gyro.shape == accel.shape == (rec["raw_rows"], 4, 3)
        assert all(np.isfinite(x).all() for x in (quat, gyro, accel))
        peak = max(peak, float(np.abs(gyro).max()))
        assert np.max(np.abs(np.linalg.norm(quat, axis=-1) - 1)) < 0.002
        oq = np.stack([np.stack([raw[f"imu_{x}_q{c}"] for c in "wxyz"], -1) for x in manifest["roles"]], 1)
        og = np.stack([np.stack([raw[f"imu_{x}_g{c}_dps"] for c in "xyz"], -1) for x in manifest["roles"]], 1)
        assert np.allclose(gyro, og * rec["gyro_scale_applied"], atol=2e-5)
        if rec["fusion"] == "recorded_gen2_preserved":
            assert np.array_equal(quat, oq.astype(np.float32)) and np.all(raw["fusion_flags"] == 255)
        else:
            assert np.all(raw["fusion_flags"] < 4)
        assert not np.any(raw["valid"] & raw["clipping"])
        flagged += int(raw["clipping"].sum())
        used = 0
        for name in rec["training_paths"]:
            chunk = np.load(root / name, allow_pickle=False)
            t = chunk["t"]
            n, ci, ri = len(t), chunk["source_control_row"], chunk["source_raw_row"]
            assert n >= 300 and np.allclose(np.diff(t), 0.01, atol=1e-9)
            assert chunk["q"].shape == chunk["v"].shape == (n, 4) and chunk["u"].shape == (n, 3)
            assert all(np.isfinite(chunk[k]).all() for k in ("q", "v", "u", "target_q", "target_v"))
            assert np.array_equal(chunk["q"], chunk["target_q"]) and np.array_equal(
                chunk["v"], chunk["target_v"]
            )
            assert np.all(control["valid"][ci]) and np.all(raw["valid"][ri]) and not np.any(raw["frozen"][ri])
            if rec["generation"] == "robot_gen2":
                if rec.get("pump_state_recorded", True):
                    assert np.all(control["pump_on"][ci] == 1)
                assert np.all(control["write_ok"][ci] == 1) and np.all(control["dry_pwm"][ci] == 0)
                availability = (control["post_write_ns"][ci] - raw["host_read_ns"][ri]) / 1e9
                assert np.all(availability >= 0)
                assert np.all(availability + t - control["timestamp"][ci] <= 0.030000001)
            assert np.array_equal(control["canonical_imu_row"][ci], ri)
            assert np.array_equal(control["canonical_q"][ci], chunk["q"])
            assert np.array_equal(control["canonical_v"][ci], chunk["v"])
            assert np.allclose(
                chunk["u"],
                np.stack([control[f"combined_cmd_{k}"][ci] for k in ("lift", "tilt", "scoop")], -1),
                atol=1e-7,
            )
            assert np.allclose(chunk["u_rotate"], control["combined_cmd_rotate"][ci], atol=1e-7)
            assert np.array_equal(chunk["command_timestamp_s"], control["timestamp"][ci])
            age = t - chunk["command_timestamp_s"]
            assert np.all(age >= -1e-12) and np.all(age + control["cmd_age_s"][ci] <= 0.030000001)
            assert np.all(chunk["state_age_s"] <= 0.030000001) and np.all(np.abs(chunk["u"]) <= 1.000001)
            expected_v = np.deg2rad(np.c_[np.diff(gyro[ri, :, 1], axis=1), gyro[ri, 0, 1]])
            assert np.allclose(expected_v, chunk["v"], atol=1e-6)
            min_age, max_age = min(min_age, float(age.min())), max(max_age, float(age.max()))
            used += n
            count += 1
        assert abs(used * 0.01 - rec["training_usable_s"]) < 1e-5
        rows += used
        g = per_gen.setdefault(rec["generation"], dict(recordings=0, training_rows=0))
        g["recordings"] += 1
        g["training_rows"] += used
        raw.close()
        control.close()
    assert abs(rows * 0.01 / 60 - manifest["summary"]["training_minutes"]) < 1e-8
    return dict(
        passed=True,
        recordings=len(manifest["recordings"]),
        chunks=count,
        training_rows=rows,
        training_minutes=rows * 0.01 / 60,
        near_saturation_frames=flagged,
        earliest_command_hold_age_s=min_age,
        latest_command_hold_age_s=max_age,
        output_files_hash_verified=len(manifest["output_sha256"]),
        per_generation=per_gen,
        peak_canonical_gyro_dps=peak,
        checks=[
            "Every output SHA-256",
            "Complete finite synchronized raw channels",
            "V1 gyro unit correction",
            "V2 fused quaternions preserved",
            "100 Hz contiguous training clocks",
            "No future command hold",
            "Fresh state and command availability",
            "Recorded-packet identity",
            "No unsettled or saturation-flagged training samples",
            "Unsmooth same-packet relative gyro velocity targets",
        ],
    )


def finalize(root, manifest):
    """Summary, README stats, hashes, validation.json and SHA256SUMS for a staged tree."""
    recs = manifest["recordings"]
    manifest["summary"].update(
        unique_recordings=len(recs),
        recorded_minutes=sum(r["duration_s"] for r in recs) / 60,
        training_minutes=sum(r["training_usable_s"] for r in recs) / 60,
        raw_frames=sum(r["raw_rows"] for r in recs),
    )
    chunks = sum(len(r["training_paths"]) for r in recs)
    rows = round(sum(r["training_usable_s"] for r in recs) * 100)
    readme = root / "README.md"
    text, n = re.subn(
        r"\*\*[\d.]+ minutes recorded, [\d.]+ minutes usable for training\*\* \(\d+ recordings, [\d,]+ rows at 100 Hz\)",
        f"**{manifest['summary']['recorded_minutes']:.1f} minutes recorded, {manifest['summary']['training_minutes']:.1f} "
        f"minutes usable for training** ({len(recs)} recordings, {rows:,} rows at 100 Hz)",
        readme.read_text(),
    )
    text, m = re.subn(
        r"\d+ contiguous 100 Hz training chunks", f"{chunks} contiguous 100 Hz training chunks", text
    )
    assert n == m == 1, "README stats line changed; update the pattern"
    readme.unlink()
    readme.write_text(text)
    hashes = {k: v for k, v in manifest["output_sha256"].items() if (root / k).exists()}
    for path in root.rglob("*"):
        rel = str(path.relative_to(root))
        if (
            path.is_file()
            and rel not in ("dataset.json", "SHA256SUMS")
            and (rel not in hashes or rel == "README.md")
        ):
            hashes[rel] = sha(path)
    manifest["output_sha256"] = hashes
    write_json(root / "dataset.json", manifest)
    write_json(root / "validation.json", validate(root))
    manifest["output_sha256"]["validation.json"] = sha(root / "validation.json")
    write_json(root / "dataset.json", manifest)
    sums = root / "SHA256SUMS"
    sums.unlink(missing_ok=True)
    lines = [f"{v}  {k}\n" for k, v in manifest["output_sha256"].items()]
    sums.write_text("".join(lines) + f"{sha(root / 'dataset.json')}  dataset.json\n")


def add(root, drives, pump_recorded, robot_dir, source_folder=None):
    manifest = json.loads((root / "dataset.json").read_text())
    for name, expected in manifest["output_sha256"].items():
        assert sha(root / name) == expected, f"dataset differs from its manifest: {name}"
    stage, prev = root.with_name(".complete_dataset.add.partial"), root.with_name(root.name + ".prev")
    if stage.exists() or prev.exists():
        raise FileExistsError(f"remove {stage} / {prev} first")
    shutil.copytree(root, stage, copy_function=os.link)
    for drive in drives:
        process(
            manifest,
            stage,
            drive.resolve(),
            pump_recorded,
            robot_dir or f"/home/joel/actuator-data/{drive.resolve().parent.name}",
            source_folder,
        )
    finalize(stage, manifest)
    os.rename(root, prev)
    os.rename(stage, root)
    print(json.dumps(manifest["summary"]), f"\nprevious tree kept at {prev}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=DATASET)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("logs", type=Path, nargs="+", help="drive_log_*.csv of committed strips")
    a.add_argument("--pump-not-recorded", action="store_true", help="do not gate validity on pump_on")
    a.add_argument(
        "--robot-dir", help="source folder on the robot, for provenance (default ~/actuator-data/<folder>)"
    )
    a.add_argument("--source-folder", help="manifest source_folder (default robot_<robot folder name>)")
    sub.add_parser("validate")
    args = p.parse_args()
    if args.cmd == "add":
        add(args.dataset, args.logs, not args.pump_not_recorded, args.robot_dir, args.source_folder)
    else:
        print(json.dumps(validate(args.dataset), indent=2))


if __name__ == "__main__":
    main()
