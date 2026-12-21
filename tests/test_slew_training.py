import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from actuators import HydraulicActuatorNet
from tests.test_release import ROOT
from training.prepare import prepare
from training.train_slew import HU, HV, WARM, Slew, load


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _make_chunk(n=300, *, active=True):
    t = np.arange(n, dtype=np.float64) * 0.01
    q = np.zeros((n, 4), dtype=np.float32)
    u_rotate = np.zeros(n, dtype=np.float32)
    if active:
        u_rotate[:20] = 0.6
    else:
        u_rotate[:5] = 0.04
    rows = np.arange(n, dtype=np.int64)
    return dict(
        t=t,
        q=q,
        v=q.copy(),
        target_q=q.copy(),
        target_v=q.copy(),
        u=np.zeros((n, 3), dtype=np.float32),
        u_rotate=u_rotate,
        source_raw_row=rows,
        source_control_row=rows.copy(),
        command_timestamp_s=t.copy(),
        state_age_s=np.full(n, 0.01, dtype=np.float64),
    )


def _simple_recordings():
    return [
        dict(id="r_train", group="train", chunks=[dict(name="train_a.npz", data=_make_chunk())]),
        dict(id="r_dev", group="dev", chunks=[dict(name="dev_a.npz", data=_make_chunk())]),
        dict(id="r_test", group="test", chunks=[dict(name="test_a.npz", data=_make_chunk())]),
    ]


def _prepared(tmp_path, recordings, dev_groups=("dev",), test_groups=("test",), imu_rows=400):
    root = tmp_path / "dataset"
    root.mkdir(parents=True)
    hashes, manifest_recordings = {}, []
    for rec in recordings:
        rec_id, group = rec["id"], rec["group"]
        imu_name = f"{rec_id}/imu.npz"
        if rec.get("write_imu", True):
            (root / imu_name).parent.mkdir(parents=True, exist_ok=True)
            gyro = np.zeros((imu_rows, 4, 3), dtype=np.float32)
            gyro[:, 0, 2] = np.arange(imu_rows, dtype=np.float32) * 0.5 + rec.get("gyro_offset", 0.0)
            np.savez(root / imu_name, canonical_gyro_dps=gyro)
            hashes[imu_name] = _sha(root / imu_name)
        names = []
        for index, chunk in enumerate(rec["chunks"]):
            name = chunk.get("name", f"{rec_id}_chunk_{index}.npz")
            np.savez(root / name, **chunk["data"])
            hashes[name] = _sha(root / name)
            names.append(name)
        manifest_recordings.append(
            dict(
                id=rec_id,
                generation="v1",
                collection_group=group,
                training_paths=names,
                imu=imu_name,
                raw_rows=rec.get("raw_rows", imu_rows),
                control_rows=rec.get("control_rows", imu_rows),
            )
        )
    manifest = dict(
        format="kaivuri-complete-actuator-v1",
        training_hz=100,
        sensor_contract={},
        recordings=manifest_recordings,
        output_sha256=hashes,
    )
    (root / "dataset.json").write_text(json.dumps(manifest))
    out = tmp_path / "prepared"
    prepare(root, out, list(dev_groups), list(test_groups))
    return root, out


def _tamper_prepared_chunk(out, split, name, updates, row_updates=None):
    manifest_path = out / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    row = next(r for r in manifest["chunks"] if Path(r["source"]).name == name)
    path = out / "data" / split / name
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays.update(updates)
    np.savez(path, **arrays)
    row["sha256"] = _sha(path)
    if row_updates:
        row.update(row_updates)
    manifest_path.write_text(json.dumps(manifest))


def test_training_rollout_matches_the_runtime_on_the_shipped_model():
    folder = ROOT / "models/model_slew"
    runtime = HydraulicActuatorNet(folder, device="cpu", sim_dt=0.01)
    model = Slew([64, 64], np.zeros((2, HV + HU), np.float32), np.zeros((2, 1), np.float32), "cpu")
    model.net.load_state_dict(torch.load(folder / "mlp_state_dict.pt", weights_only=True))
    model.xm, model.xs, model.ym, model.ys = (
        torch.tensor(np.load(folder / f"{n}.npy")).float() for n in ("x_mean", "x_std", "y_mean", "y_std")
    )
    u = np.clip(np.cumsum(np.random.default_rng(0).normal(0, 0.05, 400)), -1, 1).astype(np.float32)
    v, q, expected = np.zeros(1, np.float32), np.zeros(1, np.float32), []
    for k in range(len(u)):
        v = runtime.predict_velocity(q, v, u[k : k + 1])
        q = q + 0.01 * v
        expected.append(v[0])
    with torch.no_grad():
        got = model.rollout(
            torch.zeros(1, HV), torch.tensor(np.r_[np.zeros(WARM, np.float32), u])[None], len(u)
        )
    np.testing.assert_allclose(got[0].numpy(), expected, atol=1e-5)


def test_load_returns_grouped_segments_and_derives_velocity(tmp_path):
    root, out = _prepared(tmp_path, _simple_recordings())
    grouped = load(out)
    assert set(grouped) == {"train", "dev", "test"}
    assert [s.chunk for s in grouped["train"]] == ["train_a.npz"]
    assert [s.chunk for s in grouped["dev"]] == ["dev_a.npz"]
    assert [s.chunk for s in grouped["test"]] == ["test_a.npz"]
    assert {s.split for s in grouped["train"]} == {"train"}
    assert load(out, dataset=root)["dev"][0].chunk == "dev_a.npz"
    segment = grouped["dev"][0]
    assert segment.recording == "r_dev" and segment.split == "dev"
    assert segment.v.dtype == np.float32 and segment.u.dtype == np.float32
    assert segment.rows.dtype == np.int64
    with np.load(root / "r_dev/imu.npz", allow_pickle=False) as imu:
        gyro = imu["canonical_gyro_dps"]
    rows = np.arange(300, dtype=np.int64)
    expected = np.deg2rad(gyro[:, 0, 2].astype(np.float64))[rows].astype(np.float32)
    np.testing.assert_array_equal(segment.v, expected)
    np.testing.assert_array_equal(segment.rows, rows)
    np.testing.assert_array_equal(
        segment.u, np.r_[np.full(20, 0.6, dtype=np.float32), np.zeros(280, dtype=np.float32)]
    )


def test_load_rejects_missing_manifest_and_tampered_or_missing_chunk(tmp_path):
    with pytest.raises(FileNotFoundError, match="split_manifest"):
        load(tmp_path / "absent")
    root, out = _prepared(tmp_path / "case1", _simple_recordings())
    with (out / "data/train/train_a.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load(out)
    root2, out2 = _prepared(tmp_path / "case2", _simple_recordings())
    (out2 / "data/dev/dev_a.npz").unlink()
    with pytest.raises(FileNotFoundError, match="chunk missing"):
        load(out2)


def test_load_rejects_missing_imu_for_active_chunk(tmp_path):
    recordings = [
        dict(id="r_train", group="train", write_imu=False, chunks=[dict(data=_make_chunk())]),
        dict(id="r_dev", group="dev", chunks=[dict(data=_make_chunk())]),
    ]
    root, out = _prepared(tmp_path, recordings, test_groups=())
    with pytest.raises(FileNotFoundError, match="imu.npz"):
        load(out)


def test_load_rejects_bad_imu_checksum_and_shape(tmp_path):
    root, out = _prepared(tmp_path / "checksum", _simple_recordings())
    np.savez(root / "r_train/imu.npz", canonical_gyro_dps=np.zeros((400, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="IMU checksum"):
        load(out)
    root2, out2 = _prepared(tmp_path / "shape", _simple_recordings())
    imu = root2 / "r_train/imu.npz"
    np.savez(imu, canonical_gyro_dps=np.zeros((400, 4, 2), dtype=np.float32))
    manifest_path = out2 / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["chunks"][0]["imu_sha256"] = _sha(imu)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="canonical_gyro_dps"):
        load(out2)


def test_load_rejects_source_rows_out_of_bounds(tmp_path):
    root, out = _prepared(tmp_path, _simple_recordings())
    data = _make_chunk()
    rows = data["source_raw_row"].copy()
    rows[-1] = 450
    _tamper_prepared_chunk(out, "train", "train_a.npz", {"source_raw_row": rows}, {"raw_rows": 500})
    with pytest.raises(ValueError, match="out of bounds"):
        load(out)


@pytest.mark.parametrize(
    "kind,match",
    [
        ("rows", "Decreasing source_raw_row"),
        ("negative_rows", "Negative source_raw_row"),
        ("timestamp", "Decreasing command_timestamp_s"),
        ("range", "outside"),
        ("shape", "shape"),
        ("t_gap", "not contiguous 100 Hz"),
    ],
)
def test_load_rejects_invalid_prepared_chunk(tmp_path, kind, match):
    root, out = _prepared(tmp_path, _simple_recordings())
    data = _make_chunk()
    if kind == "rows":
        rows = data["source_raw_row"].copy()
        rows[10] = 5
        data["source_raw_row"] = rows
    elif kind == "negative_rows":
        rows = data["source_raw_row"].copy()
        rows[0] = -1
        data["source_raw_row"] = rows
    elif kind == "timestamp":
        timestamp = data["command_timestamp_s"].copy()
        timestamp[10] -= 1.0
        data["command_timestamp_s"] = timestamp
    elif kind == "range":
        u_rotate = data["u_rotate"].copy()
        u_rotate[0] = 1.5
        data["u_rotate"] = u_rotate
    elif kind == "shape":
        data["u_rotate"] = data["u_rotate"][:-1]
    elif kind == "t_gap":
        t = data["t"].copy()
        t[10] += 0.02
        data["t"] = t
    _tamper_prepared_chunk(out, "train", "train_a.npz", data)
    with pytest.raises(ValueError, match=match):
        load(out)


def test_activity_filter_is_per_chunk(tmp_path):
    recordings = [
        dict(
            id="r_mixed",
            group="train",
            chunks=[
                dict(name="active.npz", data=_make_chunk(active=True)),
                dict(name="inactive.npz", data=_make_chunk(active=False)),
            ],
        ),
        dict(id="r_dev", group="dev", chunks=[dict(name="dev_a.npz", data=_make_chunk())]),
    ]
    root, out = _prepared(tmp_path, recordings, dev_groups=("dev",), test_groups=())
    grouped = load(out)
    assert [s.chunk for s in grouped["train"]] == ["active.npz"]
    assert [s.chunk for s in grouped["dev"]] == ["dev_a.npz"]
    assert grouped["test"] == []


def test_load_closes_npz_handles_and_keeps_arrays(tmp_path):
    root, out = _prepared(tmp_path, _simple_recordings())
    grouped = load(out)
    files = list((out / "data").glob("**/*.npz")) + list(root.glob("**/imu.npz"))
    fd_dir = Path("/proc/self/fd")
    if fd_dir.exists():
        open_paths = set()
        for entry in fd_dir.iterdir():
            try:
                open_paths.add(Path(os.readlink(entry)).resolve())
            except OSError:
                pass
        assert all(path.resolve() not in open_paths for path in files)
    flat = [segment for split in ("train", "dev", "test") for segment in grouped[split]]
    expected = [(segment.v.copy(), segment.u.copy(), segment.rows.copy()) for segment in flat]
    for path in files:
        path.unlink()
    for segment, (v, u, rows) in zip(flat, expected):
        np.testing.assert_array_equal(segment.v, v)
        np.testing.assert_array_equal(segment.u, u)
        np.testing.assert_array_equal(segment.rows, rows)
