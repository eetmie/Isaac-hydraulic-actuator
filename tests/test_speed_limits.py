"""The speed map must describe what the plant really does, not just what the solver believes."""

from pathlib import Path

import pytest
import torch

import hydraulic_controller.speed_limits as speed_limits
from hydraulic_controller.core import DEFAULT_ASSET, DEFAULT_MODEL, HOME, HydraulicPlant
from hydraulic_controller.kinematics import ExcavatorKinematics
from hydraulic_controller.speed_limits import (
    SpeedMapConfig,
    SpeedTable,
    achievable_tip_speeds,
    curve_summary,
    direction_vectors,
    on_direction,
)

needs_model = pytest.mark.skipif(
    not Path(DEFAULT_MODEL).exists(), reason="Actuator model artifact is not installed"
)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def test_on_direction_rejects_sideways_and_turning_twists():
    cfg = SpeedMapConfig()
    directions = direction_vectors([0, 90], "cpu")
    twist = torch.tensor(
        [
            [0.05, 0.004, 0.0],  # +X within 10% cross
            [0.05, 0.010, 0.0],  # +X with 20% cross
            [0.05, 0.0, 0.05],  # +X but the bucket turns 1 rad per metre
            [-0.05, 0.0, 0.0],  # backwards
        ]
    )
    along, ok = on_direction(twist, directions, cfg)
    assert along[0, 0].item() == pytest.approx(0.05)
    assert ok[:, 0].tolist() == [True, False, False, False]
    assert not ok[:, 1].any()


def test_curve_summary_finds_the_deadband_edge():
    u = torch.linspace(-1, 1, 201)
    speed = (
        torch.where(u.abs() > 0.3, (u.abs() - 0.3) / 0.7, 0.0)
        * u.sign()
        * torch.tensor([[0.2], [0.4], [0.8]])
    )
    summary = curve_summary(u, speed)
    for joint in ("boom", "arm", "bucket"):
        assert summary[f"{joint}_pos"]["deadband_u"] == pytest.approx(0.37, abs=0.011)  # 10% of full speed
        assert summary[f"{joint}_neg"]["deadband_u"] == pytest.approx(0.37, abs=0.011)
    assert summary["bucket_pos"]["full_valve_deg_s"] == pytest.approx(45.84, rel=1e-3)


INFERENCE_FILES = (
    "model_meta.json",
    "mlp_state_dict.pt",
    "x_mean.npy",
    "x_std.npy",
    "y_mean.npy",
    "y_std.npy",
)


class _FakeKin:
    """Only the geometry path and joint limits are needed when achievable_tip_speeds is stubbed."""

    def __init__(self, path: Path):
        self.path = path
        self.limits = torch.tensor([[-1.0, 1.0]] * 3)


def _make_model(path: Path) -> Path:
    path.mkdir(parents=True)
    for name in INFERENCE_FILES:
        (path / name).write_bytes(f"{path.name}:{name}".encode())
    return path


def _stub_achievable(monkeypatch, value: float = 1.0):
    calls = []

    def fake(model, kin, poses, vectors, cfg):
        calls.append(Path(model))
        p, d = len(poses), len(vectors)
        return (
            torch.full((p, d), value, device=poses.device),
            torch.zeros(p, d, 3, device=poses.device),
        )

    monkeypatch.setattr(speed_limits, "achievable_tip_speeds", fake)
    return calls


@pytest.mark.parametrize("changed_file", ("x_std.npy", "model_meta.json"))
def test_speed_table_cache_invalidates_on_non_weight_model_files(tmp_path, monkeypatch, changed_file):
    model = _make_model(tmp_path / "primary")
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"asset")
    kin = _FakeKin(asset)
    cache = tmp_path / "cache"
    calls = _stub_achievable(monkeypatch)

    SpeedTable.load_or_build(model, kin, cache, points=2, directions=4)
    SpeedTable.load_or_build(model, kin, cache, points=2, directions=4)
    assert len(calls) == 1
    assert len(list(cache.glob("*.pt"))) == 1

    weights = (model / "mlp_state_dict.pt").read_bytes()
    (model / changed_file).write_bytes(b"modified")
    assert (model / "mlp_state_dict.pt").read_bytes() == weights

    SpeedTable.load_or_build(model, kin, cache, points=2, directions=4)
    assert len(calls) == 2
    assert len(list(cache.glob("*.pt"))) == 2


def test_speed_table_cache_invalidates_on_extra_models(tmp_path, monkeypatch):
    primary = _make_model(tmp_path / "primary")
    extra = _make_model(tmp_path / "extra")
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"asset")
    kin = _FakeKin(asset)
    cache = tmp_path / "cache"
    calls = _stub_achievable(monkeypatch)

    SpeedTable.load_or_build(primary, kin, cache, points=2, directions=4)
    SpeedTable.load_or_build(primary, kin, cache, points=2, directions=4)
    assert len(calls) == 1
    assert len(list(cache.glob("*.pt"))) == 1

    SpeedTable.load_or_build(primary, kin, cache, points=2, directions=4, extra_models=(extra,))
    assert len(calls) == 3  # primary and extra
    assert len(list(cache.glob("*.pt"))) == 2
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in cache.glob("*.pt")]
    assert any(payload["models"] == [str(primary), str(extra)] for payload in payloads)

    SpeedTable.load_or_build(primary, kin, cache, points=2, directions=4, extra_models=(extra,))
    assert len(calls) == 3  # cache hit
    (extra / "y_std.npy").write_bytes(b"modified")
    SpeedTable.load_or_build(primary, kin, cache, points=2, directions=4, extra_models=(extra,))
    assert len(calls) == 5
    assert len(list(cache.glob("*.pt"))) == 3


def test_speed_table_build_takes_elementwise_minimum_over_models(tmp_path, monkeypatch):
    primary = _make_model(tmp_path / "primary")
    extra = _make_model(tmp_path / "extra")
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"asset")
    kin = _FakeKin(asset)
    points, directions = 2, 4

    def fake_speed(model, p: int, d: int) -> torch.Tensor:
        rows = torch.arange(p, dtype=torch.float32)[:, None]
        cols = torch.arange(d, dtype=torch.float32)[None, :]
        if Path(model) == primary:
            return 1.0 + rows + 0.25 * cols
        return 4.0 - 0.5 * rows - 0.25 * cols

    def fake(model, kin, poses, vectors, cfg):
        p, d = len(poses), len(vectors)
        speed = fake_speed(model, p, d).to(poses.device)
        return speed, torch.zeros(p, d, 3, device=poses.device)

    monkeypatch.setattr(speed_limits, "achievable_tip_speeds", fake)
    p, d = points**3, directions
    expected_primary = fake_speed(primary, p, d).reshape(points, points, points, directions)
    expected_extra = fake_speed(extra, p, d).reshape(points, points, points, directions)

    single = SpeedTable.build(primary, kin, points=points, directions=directions)
    both = SpeedTable.build(primary, kin, points=points, directions=directions, extra_models=(extra,))
    torch.testing.assert_close(single.speed, expected_primary)
    torch.testing.assert_close(both.speed, torch.minimum(expected_primary, expected_extra))
    assert not torch.allclose(both.speed, expected_primary)


@needs_model
def test_solved_valves_move_the_free_plant_as_promised():
    """Replaying the solved steady valves on an unpinned plant must go the requested way at about that speed."""
    cfg = SpeedMapConfig(directions_deg=(270, 0), random_valves=64)
    kin = ExcavatorKinematics(DEFAULT_ASSET, DEVICE)
    home = torch.tensor([HOME], device=DEVICE)
    directions = direction_vectors(cfg.directions_deg, DEVICE)
    speed, valves = achievable_tip_speeds(DEFAULT_MODEL, kin, home, directions, cfg)
    assert (speed[0] > 0.02).all()  # -Z and +X are both reachable from HOME (~155 and ~40 mm/s)

    plant = HydraulicPlant(DEFAULT_MODEL, kin, 2, DEVICE)
    plant.reset(torch.arange(2, device=DEVICE), home.repeat(2, 1))
    twists = []
    for step in range(45):
        plant.u_cmd.copy_(valves[0])
        plant.step()
        if step >= 20:  # past the ~0.2 s valve/flow rise
            twists.append(plant.tip_state()[1])
    twist = torch.stack(twists).mean(0)
    along = (twist[:, :2] * directions).sum(1)
    cross = (twist[:, :2] - along[:, None] * directions).norm(dim=1)
    # The free tip leaves the pose the speed was measured at (the arm turns ~5 deg by the end of the window).
    assert torch.allclose(along, speed[0], rtol=0.3)
    assert (cross <= 0.3 * along).all()
