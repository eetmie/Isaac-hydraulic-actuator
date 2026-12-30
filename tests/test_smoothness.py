"""Smoothness is measured in physical units and without hold-sample bias."""

import pytest
import torch

from hydraulic_controller_v1.smoothness import metrics


def test_smoothness_measures_physical_acceleration_and_actual_valve_steps():
    t = torch.arange(201, dtype=torch.float64) * 0.01
    pose = torch.zeros(201, 1, 3, dtype=torch.float64)
    pose[:, 0, 0] = t.square()  # independently known acceleration: 2 m/s², jerk: 0
    pose[:, 0, 2] = 0.05 * t.square()  # angular acceleration: 0.1 rad/s²
    for hz in (10, 100):
        interval = 100 // hz
        valves = torch.zeros_like(pose)
        valves[:, 0, 0] = (torch.arange(201) // interval) * interval * 0.001
        result = metrics(dict(tip=pose, tip_target=pose, u=valves), hz)
        assert result["motion_accel_rms_m_s2"].item() == pytest.approx(2.0)
        assert result["motion_jerk_rms_m_s3"].item() < 1e-7
        assert result["motion_pitch_accel_rms_deg_s2"].item() == pytest.approx(5.72957795)
        assert result["valve_step_p99"].item() == pytest.approx(0.001 * interval, abs=1e-7)


def test_stationary_reference_reports_no_motion_score_and_retains_holding_hunt():
    pose = torch.zeros(201, 1, 3)
    pose[-100:, 0, 0] = torch.arange(100) % 2 * 0.002
    result = metrics(dict(tip=pose, tip_target=pose * 0, u=pose * 0), 20)
    assert torch.isnan(result["motion_accel_rms_m_s2"]).all()
    assert result["hold_tip_p2p_mm"].item() == pytest.approx(2.0)
