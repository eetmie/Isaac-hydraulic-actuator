import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from actuators import HydraulicActuatorNet
from tests.test_release import ROOT
from training.prepare import prepare
from training.train_slew import (
    EVAL_LENGTH,
    EVAL_STRIDE,
    FIT_LENGTH,
    FIT_STRIDE,
    HU,
    HV,
    LABEL_DESCRIPTION,
    MIN_EVAL_ROWS,
    MODEL_VERSION,
    REST_LIMIT,
    SELECTION_RULE,
    SPLIT_DESCRIPTION,
    WARM,
    Slew,
    SlewSegment,
    build_parser,
    features,
    load,
    main,
    save,
    selection_key,
    train,
    window_counts,
    window_summary,
    windows,
)


def _shipped_slew_model():
    folder = ROOT / "models/model_slew"
    model = Slew([64, 64], np.zeros((2, HV + HU), np.float32), np.zeros((2, 1), np.float32), "cpu")
    model.net.load_state_dict(torch.load(folder / "mlp_state_dict.pt", weights_only=True))
    model.xm, model.xs, model.ym, model.ys = (
        torch.tensor(np.load(folder / f"{n}.npy")).float() for n in ("x_mean", "x_std", "y_mean", "y_std")
    )
    return folder, model


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _segment(recording, chunk, rows, *, split, seed=0):
    rng = np.random.default_rng(seed)
    u = np.clip(np.cumsum(rng.normal(0, 0.05, rows)), -1, 1).astype(np.float32)
    v = np.sin(np.arange(rows) * 0.03 + seed).astype(np.float32) + rng.normal(0, 0.01, rows).astype(
        np.float32
    )
    return SlewSegment(recording=recording, chunk=chunk, split=split, v=v, u=u, rows=np.arange(rows))


def _train_args(**overrides):
    values = dict(
        hidden=[4],
        seed=0,
        epochs=1,
        steps=2,
        eval_every=100,
        device="cpu",
        weight_decay=0.0,
        grad_clip=0.0,
        rest_weight=1.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _evaluation_logs(text):
    logs = []
    for line in text.splitlines():
        if line.startswith("{"):
            entry = json.loads(line)
            if "selected" in entry:
                logs.append(entry)
    return logs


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
    folder, model = _shipped_slew_model()
    runtime = HydraulicActuatorNet(folder, device="cpu", sim_dt=0.01)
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


def test_features_zero_pads_startup_history_and_matches_runtime_first_step():
    folder, model = _shipped_slew_model()
    runtime = HydraulicActuatorNet(folder, device="cpu", sim_dt=0.01)
    rng = np.random.default_rng(5)
    v = rng.normal(0, 0.1, 8).astype(np.float32)
    u = rng.uniform(-0.5, 0.5, 8).astype(np.float32)
    feature = features(v, u, 0)
    expected = np.r_[v[0], np.zeros(HV - 1, np.float32), u[0], np.zeros(HU - 1, np.float32)]
    np.testing.assert_array_equal(feature, expected)
    np.testing.assert_array_equal(features(v, u, np.arange(3))[0], feature)
    np.testing.assert_array_equal(features(v, u, 1)[:HV], np.r_[v[1], v[0], np.zeros(HV - 2, np.float32)])
    runtime.reset()
    actual = runtime.predict_velocity(np.zeros(1, np.float32), v[0:1], u[0:1])[0]
    with torch.no_grad():
        predicted = (torch.tensor(v[0:1]) + model.delta(torch.from_numpy(feature)[None]))[0].item()
    np.testing.assert_allclose(predicted, actual, atol=1e-5)


def test_windows_starting_at_zero_match_runtime_from_reset():
    folder, model = _shipped_slew_model()
    runtime = HydraulicActuatorNet(folder, device="cpu", sim_dt=0.01)
    segment = _segment("rec_start", "start", FIT_LENGTH + 1, split="train", seed=6)
    h, us, target = windows([segment], FIT_LENGTH, FIT_STRIDE, "cpu")
    assert h.shape == (1, HV)
    assert us.shape == (1, WARM + FIT_LENGTH)
    assert target.shape == (1, FIT_LENGTH)
    expected_h = np.r_[segment.v[0], np.zeros(HV - 1, np.float32)]
    expected_u = np.r_[np.zeros(WARM, np.float32), segment.u[:FIT_LENGTH]]
    np.testing.assert_array_equal(h[0].numpy(), expected_h)
    np.testing.assert_array_equal(us[0].numpy(), expected_u)
    np.testing.assert_array_equal(target[0].numpy(), segment.v[1 : FIT_LENGTH + 1])
    runtime.reset()
    p = segment.v[0:1].astype(np.float32)
    q = np.zeros(1, np.float32)
    expected = []
    for k in range(FIT_LENGTH):
        p_next = runtime.predict_velocity(q, p, segment.u[k : k + 1])
        q = q + 0.01 * p_next
        expected.append(p_next[0])
        p = p_next
    with torch.no_grad():
        got = model.rollout(h, us, FIT_LENGTH)[0]
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-5)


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


def test_window_counts_report_per_recording_chunk_and_match_windows():
    rows_a1, rows_a2, rows_b1 = MIN_EVAL_ROWS, MIN_EVAL_ROWS + EVAL_STRIDE, MIN_EVAL_ROWS - 1
    segments = [
        _segment("rec_a", "a1", rows_a1, split="dev"),
        _segment("rec_a", "a2", rows_a2, split="dev"),
        _segment("rec_b", "b1", rows_b1, split="dev"),
    ]
    assert window_counts(segments, EVAL_LENGTH, EVAL_STRIDE) == [1, 2, 0]
    assert window_counts([(s.v, s.u) for s in segments[:2]], EVAL_LENGTH, EVAL_STRIDE) == [1, 2]
    summary = window_summary(segments, EVAL_LENGTH, EVAL_STRIDE)
    assert summary["chunks"] == 3
    assert summary["rows"] == rows_a1 + rows_a2 + rows_b1
    assert summary["windows"] == 3
    assert summary["recordings"]["rec_a"] == {
        "rows": rows_a1 + rows_a2,
        "windows": 3,
        "chunks": [
            {"chunk": "a1", "rows": rows_a1, "windows": 1},
            {"chunk": "a2", "rows": rows_a2, "windows": 2},
        ],
    }
    assert summary["recordings"]["rec_b"]["windows"] == 0
    h, us, target = windows(segments[:2], EVAL_LENGTH, EVAL_STRIDE, "cpu")
    assert h.shape == (3, HV)
    assert us.shape == (3, WARM + EVAL_LENGTH)
    assert target.shape == (3, EVAL_LENGTH)


def test_train_rejects_empty_and_short_splits_with_clear_errors():
    train_segment = _segment("r_train", "train_a", 300, split="train")
    dev_ok = _segment("r_dev", "dev_ok", MIN_EVAL_ROWS, split="dev")
    dev_short = _segment("r_dev", "dev_short", MIN_EVAL_ROWS - 1, split="dev")
    with pytest.raises(ValueError, match="train split"):
        train([], [dev_ok], _train_args())
    with pytest.raises(ValueError, match="dev split"):
        train([train_segment], [], _train_args())
    with pytest.raises(ValueError, match="dev_short") as exc:
        train([train_segment], [dev_ok, dev_short], _train_args())
    message = str(exc.value)
    assert str(MIN_EVAL_ROWS - 1) in message and str(MIN_EVAL_ROWS) in message
    assert "dev_ok" not in message
    too_short_train = _segment("r_train", "train_short", FIT_LENGTH, split="train")
    with pytest.raises(ValueError, match="Train split yields no free-run windows") as train_exc:
        train([too_short_train], [dev_ok], _train_args())
    assert str(FIT_LENGTH + 1) in str(train_exc.value)


def test_train_uses_provided_dev_split_for_selection(monkeypatch):
    train_segment = _segment("r_train", "train_a", 300, split="train", seed=1)
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev", seed=2)
    seen = []

    def fake_path_error(model, wins):
        seen.append(wins)
        return 0.25

    monkeypatch.setattr("training.train_slew.path_error", fake_path_error)
    _, metrics, summary = train([train_segment], [dev_segment], _train_args(seed=5))
    assert metrics["dev_path_rad"] == 0.25
    assert np.isfinite(metrics["rest_drift_rad_s"])
    assert metrics["selection_step"] in (0, 2)
    assert metrics["selection_rule"] == SELECTION_RULE
    assert len(seen) == 2
    expected = windows([dev_segment], EVAL_LENGTH, EVAL_STRIDE, "cpu")
    for got, want in zip(seen[0], expected):
        torch.testing.assert_close(got, want)
    assert summary["horizon"] == {
        "length": EVAL_LENGTH,
        "stride": EVAL_STRIDE,
        "warm": WARM,
        "min_rows": MIN_EVAL_ROWS,
    }
    assert summary["train"]["chunks"] == 1 and summary["train"]["rows"] == 300
    assert summary["train_finetune"]["windows"] == window_counts([train_segment], FIT_LENGTH, FIT_STRIDE)[0]
    assert summary["dev"]["windows"] == 1
    assert summary["dev"]["recordings"]["r_dev"]["chunks"] == [
        {"chunk": "dev_a", "rows": MIN_EVAL_ROWS, "windows": 1}
    ]


def test_tiny_train_run_is_deterministic():
    train_segment = _segment("r_train", "train_a", 220, split="train", seed=3)
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev", seed=4)
    first, first_metrics, first_summary = train([train_segment], [dev_segment], _train_args(seed=7))
    second, second_metrics, second_summary = train([train_segment], [dev_segment], _train_args(seed=7))
    assert np.isfinite(first_metrics["dev_path_rad"])
    assert first_metrics == second_metrics
    assert first_summary == second_summary
    first_state, second_state = first.net.state_dict(), second.net.state_dict()
    assert first_state.keys() == second_state.keys()
    for key in first_state:
        torch.testing.assert_close(first_state[key], second_state[key], rtol=0, atol=0)


def test_selection_key_orders_rest_limit_then_path_error_then_rest_drift():
    assert selection_key(0.0, 0.3) == (0.0, 0.3, 0.0)
    assert selection_key(REST_LIMIT, 0.3) == (0.0, 0.3, REST_LIMIT)
    over = REST_LIMIT + 0.2
    assert selection_key(over, 0.3) == (1.0, 0.3, over)
    assert selection_key(REST_LIMIT, 0.5) < selection_key(over, 0.01)
    assert selection_key(0.0009, 0.01) < selection_key(0.0001, 0.02)
    assert selection_key(0.0001, 0.02) < selection_key(0.0002, 0.02)
    assert selection_key(REST_LIMIT + 0.01, 0.02) < selection_key(REST_LIMIT + 0.02, 0.02)


@pytest.mark.parametrize(
    "steps,eval_every,expected_steps",
    [
        (0, 100, [0]),
        (1, 100, [0, 1]),
        (5, 2, [0, 2, 4, 5]),
    ],
)
def test_train_evaluates_step_zero_every_eval_every_and_final(
    monkeypatch, capsys, steps, eval_every, expected_steps
):
    train_segment = _segment("r_train", "train_a", 220, split="train", seed=3)
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev", seed=4)
    calls = []

    def fake_path_error(model, wins):
        calls.append(wins)
        return 0.1

    monkeypatch.setattr("training.train_slew.path_error", fake_path_error)
    monkeypatch.setattr("training.train_slew.Slew.rest_drift", lambda self: 0.0)
    model, metrics, _ = train(
        [train_segment], [dev_segment], _train_args(seed=7, steps=steps, eval_every=eval_every)
    )
    logs = _evaluation_logs(capsys.readouterr().out)
    assert [entry["step"] for entry in logs] == expected_steps
    assert len(calls) == len(expected_steps)
    for entry in logs:
        assert set(entry) == {"step", "dev_path_rad", "rest_drift_rad_s", "selected"}
        assert entry["dev_path_rad"] == 0.1
        assert entry["rest_drift_rad_s"] == 0.0
    assert logs[0]["selected"] is True
    assert all(not entry["selected"] for entry in logs[1:])
    assert metrics == {
        "dev_path_rad": 0.1,
        "rest_drift_rad_s": 0.0,
        "selection_step": 0,
        "selection_rule": SELECTION_RULE,
    }
    assert all(torch.isfinite(p).all() for p in model.net.parameters())


def test_train_selection_prefers_rest_within_limit_over_lower_dev_path_error(monkeypatch, capsys):
    train_segment = _segment("r_train", "train_a", 220, split="train", seed=1)
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev", seed=2)
    path_values = iter([0.01, 0.05])
    drift_values = iter([REST_LIMIT * 100, 0.0])
    monkeypatch.setattr("training.train_slew.path_error", lambda model, wins: next(path_values))
    monkeypatch.setattr("training.train_slew.Slew.rest_drift", lambda self: next(drift_values))
    _, metrics, _ = train([train_segment], [dev_segment], _train_args(seed=5, steps=1, eval_every=100))
    logs = _evaluation_logs(capsys.readouterr().out)
    assert [entry["step"] for entry in logs] == [0, 1]
    assert [entry["selected"] for entry in logs] == [True, True]
    assert metrics["selection_step"] == 1
    assert metrics["dev_path_rad"] == 0.05
    assert metrics["rest_drift_rad_s"] == 0.0
    assert metrics["selection_rule"] == SELECTION_RULE


@pytest.mark.parametrize("eval_every", [0, -1])
def test_train_rejects_non_positive_eval_every(eval_every):
    train_segment = _segment("r_train", "train_a", 220, split="train", seed=1)
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev", seed=2)
    with pytest.raises(ValueError, match="eval_every"):
        train([train_segment], [dev_segment], _train_args(eval_every=eval_every))


def test_main_rejects_non_positive_eval_every(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_slew", "--eval_every", "0"])
    with pytest.raises(SystemExit):
        main()


def test_save_writes_slew_v2_metadata_and_all_model_files(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, HV + HU)).astype(np.float32)
    y = rng.normal(size=(8, 1)).astype(np.float32)
    model = Slew([4], x, y, "cpu")
    info = {
        "seed": 3,
        "split": SPLIT_DESCRIPTION,
        "label": LABEL_DESCRIPTION,
        "selection_rule": SELECTION_RULE,
        "selection": f"{SELECTION_RULE}; evaluated at step 0",
        "dev_path_rad": 0.02,
        "rest_drift_rad_s": 0.0,
        "selection_step": 0,
    }
    out = tmp_path / "model"
    save(model, out, info)
    assert {path.name for path in out.iterdir()} == {
        "model_meta.json",
        "mlp_state_dict.pt",
        "release_manifest.json",
        "x_mean.npy",
        "x_std.npy",
        "y_mean.npy",
        "y_std.npy",
    }
    meta = json.loads((out / "model_meta.json").read_text())
    assert MODEL_VERSION == "Slew-V2"
    assert meta["version"] == MODEL_VERSION
    assert meta["units"] == {
        "timestamp_raw": "s",
        "joint_position": "rad",
        "joint_velocity": "rad/s",
        "command": "normalized_-1_to_1",
    }
    for key in (
        "dt",
        "target_mode",
        "hist_q",
        "hist_qdot",
        "hist_u",
        "qdot_stride",
        "u_stride",
        "hist_q_sec",
        "hist_qdot_sec",
        "hist_u_sec",
        "include_q",
        "time_col",
        "u_cols",
        "q_cols",
        "qdot_cols",
        "model",
        "heading_invariant",
        "simulation_joint_names",
    ):
        assert key in meta
    assert meta["model"]["hidden"] == [4]
    assert meta["model"]["in_dim"] == HV + HU
    assert meta["training"] == info
    assert "heightmap" not in json.dumps(meta).lower()


@pytest.mark.parametrize(
    "drift,warns",
    [(REST_LIMIT * 2, True), (REST_LIMIT, False)],
)
def test_main_warns_when_selected_rest_drift_exceeds_limit(monkeypatch, tmp_path, capsys, drift, warns):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "dataset.json").write_text(json.dumps({"format": "test"}))
    (prepared / "split_manifest.json").write_text(json.dumps({"dataset": str(dataset)}))
    train_segment = _segment("r_train", "train_a", 300, split="train")
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev")
    segments = {"train": [train_segment], "dev": [dev_segment], "test": []}
    metrics = {
        "dev_path_rad": 0.02,
        "rest_drift_rad_s": drift,
        "selection_step": 0,
        "selection_rule": SELECTION_RULE,
    }
    summary = {
        "horizon": {
            "length": EVAL_LENGTH,
            "stride": EVAL_STRIDE,
            "warm": WARM,
            "min_rows": MIN_EVAL_ROWS,
        },
        "train": window_summary([train_segment], EVAL_LENGTH, EVAL_STRIDE),
        "train_finetune": window_summary([train_segment], FIT_LENGTH, FIT_STRIDE),
        "dev": window_summary([dev_segment], EVAL_LENGTH, EVAL_STRIDE),
    }
    sentinel_model = object()
    captured = {}

    def fake_load(prepared_path, dataset_path=None):
        return segments

    def fake_train(train_segs, dev_segs, args):
        return sentinel_model, metrics, summary

    def fake_save(model, out, info):
        captured.update(model=model, out=out, info=info)

    monkeypatch.setattr("training.train_slew.load", fake_load)
    monkeypatch.setattr("training.train_slew.train", fake_train)
    monkeypatch.setattr("training.train_slew.save", fake_save)
    out_dir = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_slew", "--prepared", str(prepared), "--out", str(out_dir), "--steps", "0"],
    )
    main()
    text = capsys.readouterr().out
    if warns:
        assert f"Warning: drifts {drift:.4f} rad/s at rest" in text
    else:
        assert "Warning:" not in text
    info = captured["info"]
    assert captured["model"] is sentinel_model
    assert captured["out"] == out_dir / "model"
    assert info["dev_path_rad"] == 0.02
    assert info["rest_drift_rad_s"] == drift
    assert info["selection_step"] == 0
    assert info["selection_rule"] == SELECTION_RULE
    assert info["split"] == SPLIT_DESCRIPTION
    assert "prepared" in info["split"] and "group" in info["split"]
    assert "heightmap" not in json.dumps(info).lower()


def test_parser_defaults_preserve_historical_slew_training_settings():
    args = build_parser().parse_args([])
    assert args.seed == 3
    assert args.epochs == 60
    assert args.steps == 2000
    assert args.weight_decay == 0.0
    assert args.grad_clip == 0.0
    assert args.rest_weight == 1.0
    assert args.eval_every == 100

    overridden = build_parser().parse_args(
        ["--weight_decay", "0.01", "--grad_clip", "1.5", "--rest_weight", "0.25"]
    )
    assert overridden.weight_decay == 0.01
    assert overridden.grad_clip == 1.5
    assert overridden.rest_weight == 0.25


def test_train_accepts_optimizer_and_rest_knobs():
    train_segment = _segment("r_train", "train_a", 220, split="train", seed=3)
    dev_segment = _segment("r_dev", "dev_a", MIN_EVAL_ROWS, split="dev", seed=4)
    baseline, baseline_metrics, _ = train(
        [train_segment], [dev_segment], _train_args(seed=7, epochs=1, steps=1)
    )
    tuned, tuned_metrics, _ = train(
        [train_segment],
        [dev_segment],
        _train_args(
            seed=7,
            epochs=1,
            steps=1,
            weight_decay=0.05,
            grad_clip=0.5,
            rest_weight=0.0,
        ),
    )
    assert np.isfinite(tuned_metrics["dev_path_rad"])
    assert np.isfinite(baseline_metrics["dev_path_rad"])
    assert all(torch.isfinite(p).all() for p in tuned.net.parameters())
    assert any(
        not torch.equal(a, b)
        for a, b in zip(baseline.net.state_dict().values(), tuned.net.state_dict().values())
    )
