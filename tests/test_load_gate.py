"""core.LoadGate: bounded, pressure-limited slowdown under external load; identity without one."""

import math

import pytest
import torch

from hydraulic_controller.core import DEFAULT_MODEL, HydraulicPlant, LoadGate
from hydraulic_controller.kinematics import ExcavatorKinematics
from hydraulic_controller.observations import MeasuredHistory


def gate(stall=100.0, lag=0.0, boost=1.0):
    g = LoadGate(1, "cpu")
    g.stall[:] = stall
    g.lag[:] = lag
    g.max_boost[:] = boost
    return g


def test_sqrt_law_direction_and_stall():
    v = torch.tensor([[1.0, -1.0, 1.0]])
    # Boom opposed at 75 % of stall, arm aided (load along its motion), bucket opposed beyond stall.
    s = gate(boost=1.2)(torch.tensor([[-75.0, -50.0, -500.0]]), v, 0.01)
    torch.testing.assert_close(s, torch.tensor([[0.5, 1.2, 0.0]]))  # sqrt(1 - 0.75); aid capped; stalled


def test_lag_is_a_bounded_release_ramp():
    g = gate(lag=0.03)
    v = torch.ones(1, 3)
    for _ in range(100):
        g(torch.full((1, 3), -1e9), v, 0.01)
    assert g(torch.full((1, 3), -1e9), v, 0.01).max() < 1e-3  # float32 rounding under the sqrt
    ramp = [g(torch.zeros(1, 3), v, 0.01)[0, 0].item() for _ in range(30)]
    assert all(b >= a for a, b in zip(ramp, ramp[1:])) and ramp[0] < 0.6 and ramp[-1] > 0.99


@pytest.mark.parametrize("load", [1e38, -1e38])
def test_huge_finite_load_stays_bounded(load):
    for stall in (100.0, math.inf):
        s = gate(stall, boost=1.3)(torch.full((1, 3), load), torch.tensor([[1.0, -1.0, 0.0]]), 0.01)
        assert torch.isfinite(s).all() and (s >= 0).all() and (s <= 1.3 + 1e-6).all()


@pytest.mark.parametrize(
    "load, setting",
    [
        (math.nan, {}),
        (math.inf, {}),
        (0.0, {"stall": 0.0}),
        (0.0, {"stall": math.nan}),
        (0.0, {"lag": -0.01}),
        (0.0, {"boost": 0.9}),
    ],
)
def test_bad_load_or_settings_raise(load, setting):
    with pytest.raises(ValueError):
        gate(**setting)(torch.full((1, 3), load), torch.ones(1, 3), 0.01)


@pytest.fixture(scope="module")
def kin():
    return ExcavatorKinematics()


def drive(plant, steps, load=None):
    torch.manual_seed(3)
    trace = []
    for step in range(steps):
        if step % 7 == 0:
            plant.begin_action(torch.randn(plant.count, 3))
        if load is not None:
            plant.load.copy_(load(step))
        plant.step()
        trace.append(plant.q.clone())
    return torch.stack(trace)


def test_zero_load_or_unset_stall_is_the_free_plant(kin):
    free = drive(HydraulicPlant(DEFAULT_MODEL, kin, 3, "cpu"), 120)
    loads = torch.randn(120, 3, 3, generator=torch.Generator().manual_seed(1)) * 1e6  # keep the valve RNG
    unset = drive(HydraulicPlant(DEFAULT_MODEL, kin, 3, "cpu"), 120, lambda step: loads[step])
    stalled = HydraulicPlant(DEFAULT_MODEL, kin, 3, "cpu")
    stalled.load_gate.stall[:] = 50.0
    unloaded = drive(stalled, 120, lambda _: torch.zeros(3, 3))
    assert torch.equal(free, unset) and torch.equal(free, unloaded)


def test_loaded_history_and_observations_stay_physical(kin):
    plant = HydraulicPlant(DEFAULT_MODEL, kin, 2, "cpu")
    plant.load_gate.stall[:] = 50.0
    plant.speed_scale[:, :3] = 0.8
    measured = MeasuredHistory(2, "cpu")
    measured.reset(torch.arange(2), plant.q)
    torch.manual_seed(5)
    for step in range(90):
        torch.testing.assert_close(measured.observe(kin, torch.zeros(2, 3)), plant.observe(torch.zeros(2, 3)))
        if step % 5 == 0:
            plant.begin_action(torch.randn(2, 3))
        plant.load.copy_(torch.randn(2, 3) * 60)
        plant.step()
        measured.push(plant.q, plant.v, plant.u_cmd)
        # Physical speed never exceeds the free speed the network keeps as its own history.
        assert (plant.v[:, :3].abs() <= (plant._v_model * plant.speed_scale)[:, :3].abs() + 1e-6).all()
