"""The digging demo: scoop paths, the load of the soil on the joints, and one short dig in Newton."""

import numpy as np
import pytest
import torch

from hydraulic_controller.digging import HOME, Load, Soil, SoilBox, path_error, scoop
from hydraulic_controller.kinematics import ExcavatorKinematics
from hydraulic_controller.trajectory import DrawingSession


@pytest.fixture(scope="module")
def kin():
    return ExcavatorKinematics()


def flat(x):
    return np.full_like(np.asarray(x, dtype=float), -0.08)


def test_scoops_dig_like_a_digging_cycle(kin):
    for seed in range(8):
        path, q = scoop(np.random.default_rng(seed), kin, flat)
        assert np.array_equal(path, scoop(np.random.default_rng(seed), kin, flat)[0])
        start = kin.pose_jacobian(q)[0][0].numpy()
        assert np.allclose(start[:2], path[0, :2], atol=1e-3)
        steps = np.diff(path[:, :2], axis=0)
        assert np.allclose(np.linalg.norm(steps, axis=1), 0.004)
        assert path[0, 1] > -0.06 and path[-1, 1] > -0.06  # starts and ends above the soil
        assert -0.17 < path[:, 1].min() < -0.13
        # The edge goes in along the blade, then both only turn upwards, with the blade below the direction of travel.
        travel, blade = np.arctan2(steps[:, 1], -steps[:, 0]), path[:-1, 2] + np.pi
        assert np.allclose(travel[0], blade[0])
        assert (np.diff(travel) > -1e-9).all() and (np.diff(blade) > -1e-9).all()
        assert (travel > blade - 1e-9).all()


def test_load_slows_only_joints_that_push_against_it(kin):
    q, v = torch.tensor([HOME]), torch.tensor([[0.1, 0.1, 0.1, 0.0]])
    boom = kin._joints(q)[1][0, 1]
    # 10 N m on every joint: a pure torque has the same moment about each of them.
    load = Load(kin, (40.0, 20.0, 10.0))
    for _ in range(100):
        slowed = load(q, v, np.zeros(2), -10.0)
    assert torch.allclose(slowed, torch.tensor([[0.75, 0.5, 0.0]]).sqrt(), atol=1e-3)
    assert torch.equal(load(q, -v, np.zeros(2), -10.0), torch.ones(1, 3))
    # A force through the boom joint turns the joints beyond it, but not the boom.
    load, force = Load(kin), np.array([0.0, 5.0])
    for _ in range(100):
        load(q, v, force, float(boom[1] * force[0] - boom[0] * force[1]))
    assert abs(load.torque[0]) < 1e-5 and load.torque[1:].abs().min() > 0.1


def test_target_turns_the_bucket_and_waits_for_a_held_arm():
    path = np.column_stack((np.linspace(0, 0.2, 21), np.zeros(21), np.linspace(0, 1.0, 21)))
    session = DrawingSession(path[0], 0.04, patience=0.02)
    session.submit(path, path[0, :2])
    for _ in range(200):  # the arm never moves
        twist, gap, _ = session.request(path[0], 0.05, (0.1,))
    assert not twist.any() and 0.02 < gap[0] < 0.023
    for _ in range(200):  # the arm follows perfectly
        session.request(session.pose, 0.05, (0.1,))
    assert session.phase == "hold" and np.allclose(session.pose, path[-1])


def test_path_error_is_the_distance_from_the_path():
    path = np.column_stack((np.linspace(0, 0.3, 61), np.zeros(61), np.linspace(0, 0.6, 61)))
    distance, angle = path_error(path, np.array([0.15, 0.004, 0.2]), 0.17)
    assert distance == pytest.approx(0.004, abs=1e-4)
    assert angle == pytest.approx(0.1, abs=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the soil needs a GPU")
def test_soil_pushes_back_only_where_the_bucket_digs(kin):
    pytest.importorskip("newton")
    box = SoilBox(kin.path)
    rng = np.random.default_rng(1)
    surface = box.reset(rng, Soil("sand", (0.6, 0.5, 0.3), 1600.0, 0.8, 100.0, 8e3, 0))
    path, q = scoop(rng, kin, surface)
    box.start(q[0])
    forces = []
    for pose in path[: int(0.6 * len(path)) : 1]:
        q = kin.inverse(torch.tensor(pose[None], dtype=torch.float32), q, 5)[0]
        force, _ = box.step(q[0])
        forces.append(force)
    points = box.state.particle_q.numpy()
    assert np.isfinite(points).all() and points[:, 2].min() > -0.01
    assert np.abs(forces[:3]).max() < 0.01  # still in the air
    assert 5 < np.mean(forces[-10:], axis=0)[0] < 200  # dragged towards the machine, pushed away from it
