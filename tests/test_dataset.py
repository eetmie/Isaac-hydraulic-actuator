"""The canonical adapter must preserve collection boundaries and reject corrupt data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from training.prepare import prepare


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    recordings, hashes = [], {}
    for i, group in enumerate(("first", "first", "second", "third")):
        name = f"chunk_{i}.npz"
        q = np.zeros((300, 4), dtype=np.float32)
        np.savez(root / name, q=q, v=q, target_q=q, target_v=q, u=q[:, :3], t=np.arange(300) * 0.01)
        hashes[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        recordings.append(
            dict(
                id=f"recording_{i}",
                generation="v1" if i < 2 else "v2",
                collection_group=group,
                training_paths=[name],
            )
        )
    manifest = dict(
        format="kaivuri-complete-actuator-v1",
        training_hz=100,
        sensor_contract={},
        recordings=recordings,
        output_sha256=hashes,
    )
    (root / "dataset.json").write_text(json.dumps(manifest))
    return root


def _slew_chunk(i, n=300):
    t = np.arange(n, dtype=np.float64) * 0.01
    q = np.zeros((n, 4), dtype=np.float32)
    rows = np.arange(n, dtype=np.int64) + i * 10
    return dict(
        t=t,
        q=q,
        v=q.copy(),
        target_q=q.copy(),
        target_v=q.copy(),
        u=np.zeros((n, 3), dtype=np.float32),
        u_rotate=np.full(n, 0.5, dtype=np.float32),
        source_raw_row=rows,
        source_control_row=rows.copy(),
        command_timestamp_s=t.copy(),
        state_age_s=np.full(n, 0.005, dtype=np.float64),
    )


def slew_corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    gyro = np.zeros((400, 4, 3), dtype=np.float32)
    gyro[:, 0, 2] = np.linspace(0.0, 200.0, 400, dtype=np.float32)
    recordings, hashes = [], {}
    for i, group in enumerate(("first", "first", "second", "third")):
        imu_name = f"recording_{i}/imu.npz"
        (root / imu_name).parent.mkdir(parents=True, exist_ok=True)
        np.savez(root / imu_name, canonical_gyro_dps=gyro + i)
        hashes[imu_name] = _digest(root / imu_name)
        name = f"chunk_{i}.npz"
        np.savez(root / name, **_slew_chunk(i))
        hashes[name] = _digest(root / name)
        recordings.append(
            dict(
                id=f"recording_{i}",
                generation="v1" if i < 2 else "v2",
                collection_group=group,
                training_paths=[name],
                imu=imu_name,
                raw_rows=400,
                control_rows=400,
            )
        )
    manifest = dict(
        format="kaivuri-complete-actuator-v1",
        training_hz=100,
        sensor_contract={},
        recordings=recordings,
        output_sha256=hashes,
    )
    (root / "dataset.json").write_text(json.dumps(manifest))
    return root


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _resave_chunk(root, manifest, name, arrays):
    np.savez(root / name, **arrays)
    manifest["output_sha256"][name] = _digest(root / name)
    (root / "dataset.json").write_text(json.dumps(manifest))


def _mutate_slew(arrays, kind):
    if kind == "missing_field":
        del arrays["state_age_s"]
    elif kind == "shape":
        arrays["u_rotate"] = arrays["u_rotate"][:-1]
    elif kind == "range":
        u = arrays["u_rotate"].copy()
        u[0] = 1.5
        arrays["u_rotate"] = u
    elif kind == "nonfinite":
        age = arrays["state_age_s"].copy()
        age[0] = np.nan
        arrays["state_age_s"] = age
    elif kind == "negative_age":
        age = arrays["state_age_s"].copy()
        age[0] = -0.1
        arrays["state_age_s"] = age
    elif kind == "decreasing_rows":
        rows = arrays["source_raw_row"].copy()
        rows[5] = rows[4] - 1
        arrays["source_raw_row"] = rows
    elif kind == "negative_rows":
        rows = arrays["source_raw_row"].copy()
        rows[0] = -1
        arrays["source_raw_row"] = rows
    elif kind == "noninteger_rows":
        rows = arrays["source_raw_row"].astype(np.float64)
        rows[0] = 0.5
        arrays["source_raw_row"] = rows
    elif kind == "row_bound":
        rows = arrays["source_raw_row"].copy()
        rows[-1] = 400
        arrays["source_raw_row"] = rows
    elif kind == "timestamp_decrease":
        timestamp = arrays["command_timestamp_s"].copy()
        timestamp[5] -= 1.0
        arrays["command_timestamp_s"] = timestamp
    elif kind == "t_gap":
        t = arrays["t"].copy()
        t[10] += 0.02
        arrays["t"] = t
    elif kind == "t_nonfinite":
        t = arrays["t"].copy()
        t[10] = np.nan
        arrays["t"] = t
    else:
        raise AssertionError(kind)


def test_collection_groups_and_canonical_arrays_stay_intact(tmp_path):
    root = corpus(tmp_path)
    out = tmp_path / "run"
    report = prepare(root, out, ["second"], ["third"])
    assert report["groups"] == {"train": ["first"], "dev": ["second"], "test": ["third"]}
    for row in report["chunks"]:
        assert row["split"] == {"first": "train", "second": "dev", "third": "test"}[row["collection_group"]]
        assert (out / "data" / row["split"] / row["source"]).read_bytes() == (
            root / row["source"]
        ).read_bytes()
    with pytest.raises(FileExistsError):
        prepare(root, out, ["second"], ["third"])


@pytest.mark.parametrize(
    "dev,test", [(["unknown"], []), (["second"], ["second"]), (["first", "second", "third"], []), ([], [])]
)
def test_invalid_group_assignments_are_rejected(tmp_path, dev, test):
    with pytest.raises(ValueError):
        prepare(corpus(tmp_path), tmp_path / "run", dev, test)


def test_checksum_failure_creates_no_prepared_data(tmp_path):
    root = corpus(tmp_path)
    with (root / "chunk_3.npz").open("ab") as stream:
        stream.write(b"changed")
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="checksum"):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


def test_prepare_records_splits_imu_and_raw_bounds(tmp_path):
    root = slew_corpus(tmp_path)
    out = tmp_path / "run"
    report = prepare(root, out, ["second"], ["third"])
    manifest = json.loads((root / "dataset.json").read_text())
    for row in report["chunks"]:
        index = row["recording"].split("_")[1]
        imu_name = f"recording_{index}/imu.npz"
        assert row["imu"] == imu_name
        assert row["imu_sha256"] == manifest["output_sha256"][imu_name]
        assert row["raw_rows"] == 400 and row["control_rows"] == 400
        assert row["split"] == {"first": "train", "second": "dev", "third": "test"}[row["collection_group"]]


def test_prepare_records_missing_imu_with_null_digest(tmp_path):
    root = slew_corpus(tmp_path)
    (root / "recording_0/imu.npz").unlink()
    report = prepare(root, tmp_path / "run", ["second"], [])
    row0 = next(row for row in report["chunks"] if row["recording"] == "recording_0")
    assert row0["imu"] == "recording_0/imu.npz"
    assert row0["imu_sha256"] is None
    assert all(row["imu_sha256"] is not None for row in report["chunks"] if row["recording"] != "recording_0")


def test_duplicate_source_path_is_rejected(tmp_path):
    root = slew_corpus(tmp_path)
    manifest = json.loads((root / "dataset.json").read_text())
    manifest["recordings"][1]["training_paths"] = ["chunk_0.npz"]
    (root / "dataset.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="Duplicate source path"):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


def test_basename_collision_is_rejected(tmp_path):
    root = slew_corpus(tmp_path)
    manifest = json.loads((root / "dataset.json").read_text())
    alt = root / "alt" / "chunk_0.npz"
    alt.parent.mkdir()
    alt.write_bytes((root / "chunk_0.npz").read_bytes())
    manifest["recordings"][2]["training_paths"].append("alt/chunk_0.npz")
    manifest["output_sha256"]["alt/chunk_0.npz"] = manifest["output_sha256"]["chunk_0.npz"]
    (root / "dataset.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="Basename collision"):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


@pytest.mark.parametrize(
    "kind",
    [
        "missing_field",
        "shape",
        "range",
        "nonfinite",
        "negative_age",
        "decreasing_rows",
        "negative_rows",
        "noninteger_rows",
        "row_bound",
        "timestamp_decrease",
        "t_gap",
        "t_nonfinite",
    ],
)
def test_invalid_slew_fields_create_no_output(tmp_path, kind):
    root = slew_corpus(tmp_path)
    manifest = json.loads((root / "dataset.json").read_text())
    name = "chunk_3.npz"
    arrays = _load_npz(root / name)
    _mutate_slew(arrays, kind)
    _resave_chunk(root, manifest, name, arrays)
    out = tmp_path / "run"
    with pytest.raises(ValueError):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


def test_source_rows_beyond_imu_rows_create_no_output(tmp_path):
    root = slew_corpus(tmp_path)
    manifest = json.loads((root / "dataset.json").read_text())
    imu_name = "recording_3/imu.npz"
    np.savez(root / imu_name, canonical_gyro_dps=np.zeros((250, 4, 3), dtype=np.float32))
    manifest["output_sha256"][imu_name] = _digest(root / imu_name)
    (root / "dataset.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="IMU rows"):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


def test_bad_imu_checksum_creates_no_output(tmp_path):
    root = slew_corpus(tmp_path)
    manifest = json.loads((root / "dataset.json").read_text())
    manifest["output_sha256"]["recording_1/imu.npz"] = "0" * 64
    (root / "dataset.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="IMU checksum"):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


def test_bad_imu_shape_creates_no_output(tmp_path):
    root = slew_corpus(tmp_path)
    manifest = json.loads((root / "dataset.json").read_text())
    imu_name = "recording_1/imu.npz"
    np.savez(root / imu_name, canonical_gyro_dps=np.zeros((400, 4, 2), dtype=np.float32))
    manifest["output_sha256"][imu_name] = _digest(root / imu_name)
    (root / "dataset.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="canonical_gyro_dps"):
        prepare(root, out, ["second"], [])
    assert not (out / "data").exists()


def test_trainer_rejects_a_prepared_chunk_changed_after_split_freezing(tmp_path):
    from training.train_booms import load_chunks

    root = corpus(tmp_path)
    out = tmp_path / "run"
    prepare(root, out, ["second"], ["third"])
    assert len(load_chunks(out, "train")) == 2
    with (out / "data/train/chunk_1.npz").open("ab") as stream:
        stream.write(b"changed after preparation")
    with pytest.raises(ValueError, match="checksum"):
        load_chunks(out, "train")
