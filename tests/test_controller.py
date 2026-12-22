"""Behaviour shared by controller training, benchmark, robot runtime and demo, on small CPU batches."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from actuators import HydraulicActuatorNet
from hydraulic_controller.benchmark import METRICS, _reversals, score, smooth_range
from hydraulic_controller.core import DEFAULT_MODEL, NOMINAL, Disturbances, HydraulicPlant
from hydraulic_controller.env import EnvCfg, HydraulicEnv
from hydraulic_controller.kinematics import (
    ACCELERATION,
    DRAWING_BOX,
    CommandGovernor,
    ExcavatorKinematics,
    pivot_joint_rates,
)
from hydraulic_controller.trajectory import (
    DrawingSession,
    StrokeUnreachableError,
    simplify_stroke,
    smooth_stroke,
    validate_stroke,
)

ROOT = Path(__file__).resolve().parents[1]
HOME = torch.tensor([[-0.5498, 1.2549, -0.7540, 0.0]])


@pytest.fixture(scope="module")
def kin():
    return ExcavatorKinematics()


@pytest.fixture(scope="module")
def plant(kin):
    return HydraulicPlant(kin)


def make_env(**settings) -> HydraulicEnv:
    return HydraulicEnv(EnvCfg(num_envs=32, device="cpu", **settings), compile=False)


# ---- Kinematics and governor ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("point", ["tip", "pivot"])
def test_jacobian_is_the_derivative_of_the_pose(kin, point):
    q = kin.sample_poses(64).double()
    _, jacobian = kin.pose_jacobian(q, point)
    for joint in range(4):
        step = torch.zeros(4, dtype=torch.float64)
        step[joint] = 1e-5
        numeric = (kin.pose_jacobian(q + step, point)[0] - kin.pose_jacobian(q - step, point)[0]) / 2e-5
        assert torch.allclose(numeric, jacobian[:, :, joint], atol=1e-5)


def test_pivot_and_tip_twists_describe_the_same_rigid_bucket(kin):
    q, v = kin.sample_poses(64), torch.randn(64, 4)
    tip, pivot = kin.twist(q, v, "tip")[1], kin.twist(q, v, "pivot")[1]
    assert torch.allclose(kin.tip_to_pivot(q, tip), pivot, atol=1e-6)
    _, jacobian = kin.pose_jacobian(q, "pivot")
    assert torch.allclose(pivot_joint_rates(jacobian, pivot), v[:, :3], atol=2e-2)


def test_collision_table_never_misses_an_exact_collision(kin):
    lo, hi = kin.limits[:3, 0], kin.limits[:3, 1]
    q = torch.nn.functional.pad(lo + (hi - lo) * torch.rand(4000, 3), (0, 1))
    exact = kin._silhouettes_overlap(q)
    assert exact.any() and not (exact & ~kin.colliding(q)).any()


def test_governor_keeps_direction_and_respects_joint_speeds(kin):
    q = kin.sample_poses(256, margin=0.4)
    speeds = torch.tensor([[0.17, 0.28], [0.41, 0.37], [0.74, 0.58]])
    request = torch.nn.functional.pad(torch.randn(256, 2), (0, 1))
    admitted, removed = CommandGovernor(kin, speeds, 0.8)(q, torch.zeros_like(q), request)
    cross = admitted[:, 0] * request[:, 1] - admitted[:, 1] * request[:, 0]
    straight = cross.abs() < 1e-3 * request[:, :2].norm(dim=1)
    assert straight.float().mean() > 0.8  # the rest is bent away from joint limits
    rates = pivot_joint_rates(kin.pose_jacobian(q, "pivot")[1], admitted)
    assert (rates <= 0.81 * speeds[:, 1]).all() and (rates >= -0.81 * speeds[:, 0]).all()
    assert ((removed >= 0) & (removed <= 1)).all()


# ---- Plant ----------------------------------------------------------------------------------------------------------


def test_plant_matches_the_single_machine_actuator_reader(kin, plant):
    """Training and the robot-side reader must see the same histories, from the first tick after a reset."""
    reader = HydraulicActuatorNet(DEFAULT_MODEL, sim_dt=0.01)
    s = plant.reset(HOME)
    q, v = HOME[0].numpy().copy(), np.zeros(4, dtype=np.float32)
    for k in range(120):
        u = 0.6 * torch.sin(torch.tensor([[0.05 * k, 0.03 * k, 0.07 * k]]))
        s = plant.tick(s, u)
        v = reader.predict_velocity(q, v, u[0].numpy())
        q = q + 0.01 * v
        np.testing.assert_allclose(s["q"][0].numpy(), q, atol=2e-5)


def test_disturbances_move_the_machine_but_stay_hidden_from_the_policy(plant):
    q = HOME.repeat(2, 1)
    s = plant.reset(q)
    s["valve_gain"][1] = 1.2
    for _ in range(5):
        s = plant.tick(s, torch.full((2, 3), 0.5))
    assert not torch.allclose(s["u_history"][0, 0], s["u_history"][1, 0])
    assert torch.equal(s["command_history"][0], s["command_history"][1])


def test_kicks_disturb_joints_only_as_far_as_they_move(plant):
    torch.manual_seed(0)
    s = plant.reset(HOME.repeat(257, 1))
    s["kick_size"][1:] = Disturbances().kicks
    for _ in range(100):
        s = plant.tick(s, torch.tensor([[0.0, 0.0, 0.6]] * 257))
    bucket = s["v"][0, 2].abs()
    spread = (s["v"][1:, :3] - s["v"][0, :3]).std(0)
    assert 0.01 * bucket < spread[2] < 0.2 * bucket
    assert spread[:2].max() < 0.25 * spread[2]


def test_sensor_delay_only_shifts_what_is_measured(plant):
    s = plant.reset(HOME.repeat(2, 1))
    s["sensor_delay"][1] = 3
    seen = []
    for _ in range(30):
        s = plant.tick(s, torch.full((2, 3), 0.6))
        seen.append(plant.measure(s)[0])
    assert torch.allclose(seen[-1][1], seen[-4][0]) and not torch.allclose(seen[-1][1], seen[-1][0])


def test_invalid_disturbances_are_rejected():
    for bad in ({"valve_gain": -0.1}, {"gyro_noise": float("nan")}, {"valve_delay_s": 0.5}):
        with pytest.raises(ValueError):
            Disturbances(**bad)


def test_soil_resists_only_the_direction_that_was_pushed(plant):
    """Digging machines lag behind the prediction of the network, but always come free the other way."""
    torch.manual_seed(0)
    n = 512
    q = plant.covered_poses(0.3)[:1].repeat(n, 1)
    s = plant.reset(q, dataclasses.replace(NOMINAL, contact=1.0))
    free = plant.reset(q, NOMINAL)
    assert "soil" not in free
    u = torch.zeros(n, 3, device=plant.device)
    u[:, 1] = 0.6
    for _ in range(60):
        s, free = plant.tick(s, u), plant.tick(free, u)
    kept = (s["q"] - q)[:, 1] / (free["q"] - q)[:, 1]
    assert 0.5 < kept.mean() < 0.95 and kept.min() < 0.6 and kept.max() <= 1.001
    s = s | {"soil": torch.zeros_like(s["soil"]), "soil_goal": torch.zeros_like(s["soil"])}
    s |= {"soil_side": s["v_model"][:, :3].sign(), "soil_left": torch.full_like(s["soil_left"], 9.0)}
    held = plant.tick(s, u)
    assert (held["v"][:, 1].abs() < 1e-6).all()
    s = held | {"soil_side": -held["soil_side"]}
    assert (plant.tick(s, u)["v"][:, 1].abs() > 0.01).all()


# ---- Environment ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("hz", [20, 100])
def test_environment_steps_resets_and_stays_finite(hz):
    env = make_env(policy_hz=hz, episode_s=0.5)
    dones = 0
    for _ in range(hz):
        obs, reward, done, extras = env.step(torch.randn(32, 3))
        dones += int(done.sum())
        assert all(torch.isfinite(x).all() for x in (obs["policy"], obs["critic"], reward))
        assert not (extras["time_outs"] & ~done.bool()).any()
    assert dones >= 2 * 32 - 2


def test_lookahead_observations_are_the_references_that_follow():
    env = make_env(episode_s=60.0)
    ahead, now = [], []
    for _ in range(40):
        ahead.append(env.get_observations()["policy"][:, -12:].reshape(32, 4, 3))
        now.append(env.state["plan"][:, 0])
        _, _, done, _ = env.step(torch.zeros(32, 3))
        assert not done.any()
    for k in range(4):
        for i in range(30):
            assert torch.allclose(ahead[i][:, k], now[i + k + 1] - now[i], atol=1e-6)


def test_references_never_exceed_the_acceleration_limit():
    env = make_env()
    previous = env.state["plan"][:, -1].clone()
    for _ in range(60):
        env.step(torch.zeros(32, 3))
        change = (env.state["plan"][:, -1] - previous)[:, :2].norm(dim=1)
        assert (change <= ACCELERATION * env.dt + 1e-6).all()
        previous = env.state["plan"][:, -1].clone()


def test_standing_still_pays_only_when_the_reference_stands_still():
    """Policies once learned to park where the governor admits no motion, as only the admitted part was rewarded."""
    totals = []
    for speed in (0.05, 0.0):
        env, total = make_env(disturbances=NOMINAL), 0
        for _ in range(20):
            env.state["plan"][:] = torch.tensor([speed, 0.0, 0.0])
            total = total + env.step(torch.zeros(32, 3))[1]
        totals.append(total)
    assert totals[0].max() < 0.5 * totals[1].min()


def test_an_end_stop_never_counts_as_the_end():
    """Policies once learned to end their episodes at an end stop, because every further step cost them reward."""
    env = make_env(episode_s=30.0)
    reached, ended = False, 0
    for _ in range(300):
        _, _, done, extras = env.step(torch.full((32, 3), 3.0))
        arm = env.state["q"][:, :3]
        reached |= bool(((arm <= env.kin.limits[:3, 0]) | (arm >= env.kin.limits[:3, 1])).any())
        assert torch.equal(done.bool(), extras["time_outs"])
        ended += int(done.sum())
    assert reached and ended


# ---- Benchmark ------------------------------------------------------------------------------------------------------


def test_reversals_count_turns_but_not_wiggles():
    t = torch.arange(1000) / 100
    swing, wiggle = 0.3 * torch.sin(2 * np.pi * t), 0.005 * torch.sin(60 * t)
    u = torch.stack((swing + wiggle, wiggle, 0.1 * t), dim=1)[:, None]
    assert int(_reversals(u)[0]) in (19, 20)


def test_score_prefers_even_and_quiet_motion_and_standing_still_loses():
    row = dict.fromkeys(METRICS, 0.0) | {"speed_mm_s": 40, "reachable": 1.0}
    good = row | {"ripple_pct": 8.0, "travel_per_s": 0.5, "path_rms_mm": 3.0}
    assert score([good]) < score([good | {"travel_per_s": 1.0}]) < score([row | {"ripple_pct": 100.0}])
    table = [
        good | {"speed_mm_s": v, "ripple_pct": r} for v, r in ((10, 40), (20, 12), (30, 9), (40, 30), (50, 9))
    ]
    assert smooth_range(table) == (20, 30)


# ---- Drawing --------------------------------------------------------------------------------------------------------


def test_session_previews_exactly_the_velocities_it_will_request():
    path = np.array([[0.6, 0.0], [0.65, 0.0], [0.65, 0.05]])
    session = DrawingSession(np.array([0.6, -0.02, 0.0]), 0.04)
    session.submit(path, np.array([0.6, -0.02]))
    requests, _, previews = zip(*(session.request(np.zeros(3), 0.05, (0.05, 0.1, 0.2)) for _ in range(120)))
    velocity = np.array(requests)[:, :2]
    for tap, later in enumerate((1, 2, 4)):
        expected = velocity[later:] - velocity[: len(velocity) - later]
        np.testing.assert_allclose(np.array(previews)[: len(expected), tap, :2], expected, atol=1e-9)
    assert session.phase == "hold" and np.allclose(session.reference, path[-1])
    speed = np.linalg.norm(velocity, axis=1)
    assert speed.max() <= 0.04 + 1e-9 and np.abs(np.diff(speed)).max() <= ACCELERATION * 0.05 + 0.02


def test_session_reports_how_far_the_edge_is_behind():
    session = DrawingSession(np.array([0.6, 0.0, np.pi - 0.01]), 0.04)
    twist, gap, _ = session.request(np.array([0.59, 0.0, -np.pi + 0.01]), 0.05, (0.05,))
    np.testing.assert_allclose(twist, 0.0, atol=1e-9)
    np.testing.assert_allclose(gap, [0.01, 0.0, -0.02], atol=1e-6)


def test_stroke_smoothing_reduces_jitter_and_keeps_the_ends():
    x = np.linspace(0, 0.1, 101)
    noisy = np.column_stack((x, 0.001 * (-1.0) ** np.arange(101)))
    smooth = smooth_stroke(noisy)
    np.testing.assert_allclose(smooth[[0, -1]], noisy[[0, -1]])
    assert np.abs(smooth[1:-1, 1]).max() < 0.0006
    assert len(simplify_stroke(np.column_stack((x, 0 * x)))) == 2


def test_stroke_validation_reports_where_it_is_out_of_reach(kin):
    pose = kin.pose_jacobian(HOME)[0][0].numpy()
    line = np.linspace(pose[:2], pose[:2] + [-0.03, 0.02], 10)
    assert len(validate_stroke(kin, HOME, line, DRAWING_BOX, pose[2])) >= 2
    with pytest.raises(StrokeUnreachableError) as error:
        validate_stroke(kin, HOME, np.array([pose[:2], [0.37, 0.17]]), DRAWING_BOX, pose[2])
    assert len(error.value.points)
    with pytest.raises(ValueError, match="drawing box"):
        validate_stroke(kin, HOME, np.array([pose[:2], [0.9, 0.0]]), DRAWING_BOX, pose[2])


def test_drawing_window_explains_rejections_and_sends_only_moved_speeds():
    import queue
    import tkinter

    from hydraulic_controller.draw_ui import DrawingWindow

    outgoing, incoming = queue.Queue(), queue.Queue()
    try:
        window = DrawingWindow(outgoing, incoming, DRAWING_BOX.tolist(), 25.5, max_speed_mm_s=80.0)
    except tkinter.TclError:
        pytest.skip("Tk needs a display")
    try:
        window.root.update()
        assert outgoing.empty() and window.speed_text.get() == "25.5 mm/s"
        window.speed_scale.set(50)
        window.root.update()
        assert outgoing.get_nowait() == {"kind": "speed", "mm_s": 50.0}
        assert window.to_world(*window.to_canvas([0.5, -0.1])) == pytest.approx([0.5, -0.1])
        incoming.put({"kind": "error", "text": "Out of reach"})
        state = {"position": [0.6, 0.0], "target": [0.6, 0.0], "error_mm": 0.0, "speed_mm_s": 0.0}
        incoming.put(
            {"kind": "state", "phase": "hold", "valves": [0.0] * 3, "rotation_error_deg": -1.25} | state
        )
        window.poll()
        assert window.status.get() == "Out of reach" and "-1.25°" in window.telemetry.get()
    finally:
        window.root.destroy()


# ---- Checkpoints ----------------------------------------------------------------------------------------------------


def test_policy_runs_a_checkpoint_exactly_as_trained_and_rejects_other_models(tmp_path):
    from rsl_rl.models import MLPModel

    from hydraulic_controller.policy import CONTRACT, ControllerPolicy, write_contract

    env = make_env(disturbances=NOMINAL)
    actor = {"hidden_dims": [16], "activation": "elu", "obs_normalization": True}
    actor |= {
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
    }
    write_contract(tmp_path, env, actor)
    obs = env.get_observations()
    net = MLPModel(obs, {"actor": ["policy"]}, "actor", 3, **actor)
    net.update_normalization(obs)
    torch.save({"actor_state_dict": net.state_dict()}, tmp_path / "model.pt")
    policy = ControllerPolicy(tmp_path / "model.pt")
    s = env.state
    q = policy.plant.measure(s)[0]
    twist, gap = (policy.kin.tip_to_pivot(q, x, sign=1.0) for x in (s["plan"][:, 0], env._gap(s, q)))
    ahead = s["plan"][:, env.taps] - s["plan"][:, :1]
    trained = torch.tanh(net(obs))
    assert torch.allclose(policy(s, twist, gap, ahead), trained, atol=1e-3)

    contract = json.loads((tmp_path / CONTRACT).read_text())
    contract["model_files"]["x_mean.npy"] = "0" * 64
    (tmp_path / CONTRACT).write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="actuator model changed"):
        ControllerPolicy(tmp_path / "model.pt")


def test_settings_reach_environment_disturbances_and_method():
    from train_controller import settings

    env, agent = settings(
        "ppo", ["travel_cost=1", "disturbances.joint_speed=0.3", "algorithm.entropy_coef=1e-2"]
    )
    assert (env.travel_cost, env.disturbances.joint_speed, agent["algorithm"]["entropy_coef"]) == (
        1.0,
        0.3,
        0.01,
    )
    env, agent = settings("gradient", ["policy_hz=50", "horizon_s=1.2", "hidden=[64, 64]"])
    assert (env.policy_hz, agent.horizon_s, agent.hidden) == (50, 1.2, (64, 64))
    for method, item in (("ppo", "algorithm.typo=1"), ("gradient", "typo=1")):
        with pytest.raises(KeyError):
            settings(method, [item])
    with pytest.raises(ValueError):
        settings("gradient", ["disturbances.joint_speed=-1"])


def test_gradients_match_the_effect_of_a_small_change_of_the_valves():
    """The trainer relies on them; the reward noise of both runs is the same."""

    def rollout(offset):
        torch.manual_seed(1)
        env.state, total = dict(start), 0.0
        env.episode_length_buf.zero_()
        for _ in range(10):
            total = total + env.advance(0.4 + offset, torch.zeros(32, 3))[1].sum()
        return total

    env = make_env()
    for _ in range(20):
        env.step(torch.full((32, 3), 0.4))
    start = env.state
    offset = torch.zeros(32, 3, requires_grad=True)
    (gradient,) = torch.autograd.grad(rollout(offset), offset)
    step = 1e-3 * gradient / gradient.norm()
    with torch.no_grad():
        change = rollout(step) - rollout(-step)
    assert change.item() == pytest.approx(2e-3 * gradient.norm().item(), rel=0.1)


def test_exploration_noise_moves_the_machine_but_costs_no_valve_travel():
    env = make_env(smooth_weight=0.0, jump_weight=0.0, position_weight=0.0, rotation_weight=0.0)
    hold = torch.full((32, 3), 0.5)
    env.advance(hold, torch.zeros(32, 3))
    before = env.state["u"]
    _, reward, _, log = env.advance(hold, 0.2 * torch.randn(32, 3))
    assert reward.abs().max() < 1e-6 and log["Valves/travel_per_s"] < 1e-6
    assert (env.state["u"] - before).abs().mean() > 0.05


def test_gradient_training_updates_the_policy():
    from hydraulic_controller import gradient

    env, cfg, rewards = make_env(), gradient.GradientCfg(hidden=(32, 32)), []
    actor, critic, _ = gradient.networks(env, cfg)
    before = [p.clone() for p in actor.mlp.parameters()]
    gradient.train(env, cfg, actor, critic, 3, lambda i, log: rewards.append(log.get("Train/reward_per_s")))
    assert len(rewards) == 4 and all(torch.isfinite(r) for r in rewards[1:])
    assert any(not torch.equal(a, b) for a, b in zip(before, actor.mlp.parameters()))
