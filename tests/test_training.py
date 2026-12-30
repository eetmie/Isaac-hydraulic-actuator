"""The trainers: splits, and networks which see in training what they see at runtime."""

import json

import numpy as np
import pytest
import torch

from actuators import HydraulicActuatorNet
from training import train_booms, train_slew
from training.data import load


def chunk(rows=1300, seed=0):
    rng = np.random.default_rng(seed)
    valves = np.clip(np.cumsum(rng.normal(0, 0.05, (rows, 4)), 0), -1, 1).astype(np.float32)
    v = rng.normal(0, 0.1, (rows, 4)).astype(np.float32)
    return dict(q=np.cumsum(v, 0) * 0.01, v=v, u=valves[:, :3], u_rotate=valves[:, 3])


@pytest.fixture
def dataset(tmp_path):
    recordings = []
    for i, group in enumerate(("a", "a", "b", "c")):
        data = chunk(seed=i)
        np.savez(tmp_path / f"chunk_{i}.npz", source_raw_row=np.arange(1300) + 5, **data)
        gyro = np.zeros((1310, 4, 3), np.float32)
        gyro[:, 0, 2] = np.arange(1310)
        np.savez(tmp_path / f"imu_{i}.npz", canonical_gyro_dps=gyro)
        recordings.append(dict(collection_group=group, training_paths=[f"chunk_{i}.npz"], imu=f"imu_{i}.npz"))
    (tmp_path / "dataset.json").write_text(json.dumps(dict(recordings=recordings)))
    return tmp_path


def test_groups_stay_whole_and_unknown_or_shared_groups_are_refused(dataset):
    split = load(dataset, dev=["b"], test=["c"])
    names = {key: [c["name"] for c in chunks] for key, chunks in split.items()}
    assert names == {"train": ["chunk_0", "chunk_1"], "dev": ["chunk_2"], "test": ["chunk_3"]}
    for dev, test in ((["typo"], []), (["b"], ["b"])):
        with pytest.raises(ValueError, match="Held-out groups"):
            load(dataset, dev, test)


def test_robot_runs_are_a_group_and_long_gaps_split_them(dataset):
    joints = ("boom", "arm", "bucket", "pitch")
    header = ["tick", *(f"{k}_{j}" for k in "qv" for j in joints), *(f"applied_{j}" for j in joints[:3])]
    ticks = [t for t in range(700) if t != 100 and not 320 <= t < 330]
    run = dataset / "run1"
    run.mkdir()
    (run / "ticks.csv").write_text("\n".join([",".join(header), *(",".join([str(t)] * 12) for t in ticks)]))
    live = load(dataset, dev=["live:run1"], live=[run])["dev"]
    assert [len(c["q"]) for c in live] == [320, 370]
    assert live[0]["q"][100, 0] == 100 and live[0]["u"][100, 0] == 99  # angles interpolate, valves hold


def test_slew_rate_comes_from_the_base_gyro_rows_of_the_chunk(dataset):
    segments = train_slew.slew_motion(load(dataset)["train"])
    assert len(segments) == 4
    np.testing.assert_allclose(segments[0][0], np.deg2rad(np.arange(1300) + 5), rtol=1e-6)


@torch.no_grad()
def test_booms_training_sees_the_same_histories_as_the_runtime():
    runtime = HydraulicActuatorNet(train_booms.DEFAULT_MODEL, device="cpu", sim_dt=0.01)
    p = train_booms.Predictor(train_booms.DEFAULT_MODEL, "cpu")
    chunks = [chunk(110, 1), chunk(110, 2)]
    data = train_booms.Windows(chunks, "cpu")
    ids = torch.arange(110, 220)  # the second chunk must not see the first
    predicted = p.next_velocity(data.q[ids], data.history(data.v, ids, 41), data.history(data.u, ids, 61))
    c = chunks[1]
    actual = [runtime.predict_velocity(c["q"][i], c["v"][i], c["u"][i]) for i in range(110)]
    np.testing.assert_allclose(predicted.numpy(), actual, atol=5e-6)
    assert data.rows(100).tolist() == [*range(10), *range(110, 120)]


def test_a_small_booms_training_learns_and_saves_a_loadable_model(tmp_path, monkeypatch):
    monkeypatch.setattr(train_booms, "HORIZON", 5)
    p = train_booms.Predictor(train_booms.DEFAULT_MODEL, "cpu", hidden=[16])
    data = train_booms.Windows([chunk()], "cpu")
    torch.manual_seed(0)
    train_booms.learn_steps(p, data, 50)
    ids = data.rows(6)[::50]
    opt = torch.optim.Adam(p.net.parameters(), lr=1e-3)
    losses = []
    for _ in range(30):
        loss = train_booms.rollout_loss(p, data, ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    train_booms.save(p, tmp_path / "model", {})
    again = train_booms.Predictor(tmp_path / "model", "cpu")
    inputs = torch.zeros(2, 4), torch.zeros(2, 41, 4), torch.ones(2, 61, 3)
    torch.testing.assert_close(again.next_velocity(*inputs), p.next_velocity(*inputs))


def test_evaluate_measures_the_error_of_a_model_that_never_moves(monkeypatch):
    p = train_booms.Predictor(train_booms.DEFAULT_MODEL, "cpu")
    monkeypatch.setattr(p, "next_velocity", lambda q, vh, uh: torch.zeros_like(q))
    c = chunk(3200)
    c["q"] = np.repeat(np.arange(3200, dtype=np.float32)[:, None] * 1e-3, 4, 1)
    errors = train_booms.evaluate(p, [c])
    assert errors["1s"] == pytest.approx(np.degrees(50.5e-3), rel=1e-3)  # mean of 1 to 100 mrad
    assert errors["rest"] == errors["rest_pitch"] == 0


def test_slew_training_stands_still_at_rest_and_matches_the_runtime(tmp_path):
    c = chunk()
    segments = [(np.convolve(c["u_rotate"], np.ones(20) / 20)[:1300].astype(np.float32), c["u_rotate"])]
    model, error = train_slew.train(segments, segments, hidden=[8], epochs=2, steps=3, device="cpu")
    assert np.isfinite(error)
    with torch.no_grad():
        still = model.rollout(torch.zeros(1, train_slew.HV), torch.zeros(1, train_slew.WARM + 200))
    assert still.abs().max() < 1e-5
    train_slew.save(model, tmp_path, {})
    runtime = HydraulicActuatorNet(tmp_path, device="cpu", sim_dt=0.01)
    history, u, target = train_slew.windows(segments, 100, 100, "cpu")
    assert torch.equal(target[1], torch.tensor(segments[0][0][101:201]))
    v, actual = segments[0][0][:1], []
    for k in range(100):
        v = runtime.predict_velocity(np.zeros(1), v, segments[0][1][k : k + 1])
        actual.append(v[0])
    with torch.no_grad():
        np.testing.assert_allclose(model.rollout(history[:1], u[:1])[0].numpy(), actual, atol=1e-5)


@pytest.mark.parametrize("key, value", [("target_mode", "velocity"), ("include_q", False), ("hist_qdot", 40)])
def test_models_with_other_inputs_are_refused(tmp_path, key, value):
    p = train_booms.Predictor(train_booms.DEFAULT_MODEL, "cpu")
    p.src.meta[key] = value
    train_booms.save(p, tmp_path, {})
    with pytest.raises(ValueError, match=key):
        train_booms.Predictor(tmp_path, "cpu")
