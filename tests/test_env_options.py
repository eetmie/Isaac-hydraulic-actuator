"""Opt-in training options: several plant networks, achievable-relative commands, linear error penalties."""

import json
import math
import shutil
from pathlib import Path

import pytest
import torch

from hydraulic_controller.core import DEFAULT_ASSET, DEFAULT_MODEL, HOME, HydraulicModelBatch, MixedModelBatch
from hydraulic_controller.kinematics import ExcavatorKinematics
from hydraulic_controller.speed_limits import SpeedTable

ROOT = Path(__file__).resolve().parents[1]
needs_models = pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="actuator model missing")


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """Two independently weighted plants, without depending on retired releases."""
    alternate = tmp_path_factory.mktemp("plants") / "alternate"
    shutil.copytree(DEFAULT_MODEL, alternate)
    state = torch.load(alternate / "mlp_state_dict.pt", map_location="cpu", weights_only=True)
    first_weight = next(key for key, value in state.items() if value.ndim == 2)
    state[first_weight] = state[first_weight] * 1.02
    torch.save(state, alternate / "mlp_state_dict.pt")
    (alternate / "release_manifest.json").unlink()
    return DEFAULT_MODEL, alternate


@needs_models
def test_mixed_batch_runs_each_environment_on_its_own_network(models):
    mixed = MixedModelBatch(models, 4, "cpu")
    singles = {i: HydraulicModelBatch(path, 4, "cpu") for i, path in enumerate(models)}
    generator = torch.Generator().manual_seed(0)
    q = torch.tensor(HOME).repeat(4, 1)
    v = torch.zeros(4, 4)
    for _ in range(30):
        u = torch.rand(4, 3, generator=generator) * 2 - 1
        got = mixed.predict(q, v, u)
        expected = {k: model.predict(q, v, u) for k, model in singles.items()}
        for row in range(4):
            torch.testing.assert_close(got[row], expected[row % 2][row])
        v = got
    assert not torch.allclose(expected[0], expected[1])  # the two twins really differ


@needs_models
def test_plant_contract_names_the_extra_models(models):
    from hydraulic_controller.core import HydraulicPlant

    kin = ExcavatorKinematics(DEFAULT_ASSET, "cpu")
    primary, alternate = models
    contract = HydraulicPlant(primary, kin, 3, "cpu", extra_models=(alternate,)).contract()
    assert contract["extra_model_paths"] == [str(alternate)]
    assert "extra_model_paths" not in HydraulicPlant(primary, kin, 3, "cpu").contract()


def test_speed_table_interpolates_and_wraps_direction():
    axes = [torch.linspace(0.0, 1.0, 3) for _ in range(3)]
    directions = torch.tensor([0.0, 90.0, 180.0, 270.0])
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)  # [3, 3, 3, 3]
    speed = grid.sum(-1, keepdim=True) * torch.tensor([1.0, 2.0, 3.0, 4.0])  # linear in q, per direction
    table = SpeedTable(axes, directions, speed)
    q = torch.tensor([[0.5, 0.0, 1.0, 0.0], [0.25, 0.25, 0.25, 0.0], [5.0, -1.0, 0.5, 0.0]])
    east = torch.zeros(3)
    torch.testing.assert_close(
        table.lookup(q, east), torch.tensor([1.5, 0.75, 1.5])
    )  # last row clamps to the grid
    torch.testing.assert_close(
        table.lookup(q[:1], torch.tensor([math.radians(45)])), torch.tensor([1.5 * 1.5])
    )
    torch.testing.assert_close(
        table.lookup(q[:1], torch.tensor([math.radians(315)])), torch.tensor([1.5 * 2.5])
    )


@needs_models
def test_achievable_commands_stay_inside_their_fraction_of_the_table(monkeypatch):
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    flat = SpeedTable(
        [torch.linspace(-3, 3, 2) for _ in range(3)],
        torch.tensor([0.0, 180.0]),
        torch.full((2, 2, 2, 2), 0.05),
    )
    import hydraulic_controller.speed_limits as speed_limits

    monkeypatch.setattr(speed_limits.SpeedTable, "load_or_build", classmethod(lambda cls, *a, **k: flat))
    cfg = HydraulicControlEnvCfg(
        num_envs=512,
        device="cpu",
        command_speed_mode="achievable",
        over_limit_prob=0.0,
        zero_speed_prob=0.0,
        uniform_mix_prob=0.0,
    )
    env = HydraulicControlEnv(cfg)
    env._sample_targets(torch.arange(512))
    speed = env.target[:, :2].norm(dim=1)
    assert (speed >= 0.05 * 0.05 - 1e-6).all() and (speed <= 0.9 * 0.05 + 1e-6).all()


def test_training_defaults_recreate_the_packaged_controller():
    """train_controller.py without options must train with the settings models/controller was trained with."""
    import argparse
    import dataclasses
    import sys

    import yaml

    from hydraulic_controller.env import HydraulicControlEnvCfg

    params = ROOT / "models/controller/params"
    saved = yaml.safe_load((params / "env.yaml").read_text())
    cfg = json.loads(json.dumps(dataclasses.asdict(HydraulicControlEnvCfg())))
    for key in ("model_path", "asset_path"):  # absolute at runtime, relative in the record
        assert Path(cfg.pop(key)).resolve() == (ROOT / saved.pop(key)).resolve()
    for key in ("deadband_ticks", "deadband_jitter_steps"):  # added later, off by default
        assert not cfg.pop(key)
    assert cfg == saved

    sys.path.insert(0, str(ROOT))
    import train_controller

    args = argparse.Namespace(
        rollout_s=1.2,
        seed=42,
        device="cuda:0",
        max_iterations=3500,
        save_interval=100,
        run_name="caps_x5",
        actor_dims=[128, 128],
        critic_dims=[256, 256],
        activation="tanh",
        init_std=0.5,
        learning_rate=3e-4,
        lr_schedule="fixed",
        entropy_coef=0.002,
        caps_temporal=0.5,
        caps_spatial=2.5,
        caps_sigma=0.05,
    )
    defaults = {
        a.dest: a.default
        for a in train_controller.build_parser()._actions
        if a.dest in vars(args) and a.dest != "run_name"
    }
    assert defaults == {k: v for k, v in vars(args).items() if k in defaults}
    agent = yaml.safe_load((params / "agent.yaml").read_text())
    assert train_controller.agent_config(args, 20) == agent


def test_pivot_offset_matches_the_kinematics():
    kin = ExcavatorKinematics(DEFAULT_ASSET, "cpu")
    generator = torch.Generator().manual_seed(0)
    lo, hi = kin.limits[:, 0], kin.limits[:, 1]
    q = lo + (hi - lo) * torch.rand(64, 4, generator=generator)
    tip, tip_jac = kin.pose_jacobian(q)
    pivot, pivot_jac = kin.pose_jacobian(q, "pivot")
    torch.testing.assert_close(tip[:, 2], pivot[:, 2])
    torch.testing.assert_close(tip[:, :2] - pivot[:, :2], kin.tip_offset(tip[:, 2]), atol=1e-5, rtol=0)
    assert pivot_jac[:, :2, 2].abs().max() < 1e-6  # the bucket joint only turns the bucket
    torch.testing.assert_close(tip_jac[:, 2], pivot_jac[:, 2])


@needs_models
def test_motion_starts_continue_moving_states_with_their_histories(models):
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    cfg = HydraulicControlEnvCfg(
        num_envs=64,
        device="cpu",
        extra_model_paths=(str(models[1]),),
        motion_start_prob=1.0,
        motion_pool_size=64,
        gyro_observations=True,
    )
    env = HydraulicControlEnv(cfg)
    moving = env.plant.v[:, :3].abs().amax(1) > 0.02
    assert moving.float().mean() > 0.5
    assert (env.plant.u_cmd_history.abs().sum((1, 2)) > 0).float().mean() > 0.5
    torch.testing.assert_close(env.sensors.history.u, env.plant.u_cmd_history)
    assert torch.isfinite(env.get_observations()["policy"]).all()
    for _ in range(25):  # crosses a pool refresh
        env.step(torch.zeros(64, 3))
    assert env.contract()["motion_start"]["prob"] == 1.0


@needs_models
def test_pivot_environment_observes_and_rewards_the_pivot():
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    env = HydraulicControlEnv(HydraulicControlEnvCfg(num_envs=8, device="cpu"))
    assert env.contract()["tracked_point"] == "pivot" and env.governor.point == "pivot"
    pose, _ = env.kin.pose_jacobian(env.plant.q, "pivot")
    torch.testing.assert_close(env.plant.tracking_state()[0], pose)
    torch.testing.assert_close(env.plant.tip_state()[0], env.kin.pose_jacobian(env.plant.q)[0])
    assert "pivot_xz" in env.contract()["observation_fields"]
    env.step(torch.zeros(8, 3))


@needs_models
@pytest.mark.parametrize("w, angular", [(0.0, 0.0), (1 / 3, 0.5), (1.0, 1.5)])
def test_pose_priority_weights_rotation_like_fixed_angular_weights(w, angular):
    """w scales both angular terms; w = 1/3 reproduces the fixed 0.5 / 0.5 weights the original recipe used."""
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    fixed = HydraulicControlEnv(
        HydraulicControlEnvCfg(
            num_envs=64, device="cpu", seed=3, angular_weight=angular, angular_error_weight=angular
        )
    )
    slider = HydraulicControlEnv(
        HydraulicControlEnvCfg(num_envs=64, device="cpu", seed=3, pose_priority=True)
    )
    slider.priority.fill_(w)
    actions = torch.randn(64, 3, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(slider.step(actions)[1], fixed.step(actions)[1])


@needs_models
def test_pose_priority_is_one_noise_free_observation_and_in_the_contract():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    env = HydraulicControlEnv(
        HydraulicControlEnvCfg(num_envs=32, device="cpu", pose_priority=True, lookahead_steps=0)
    )
    plain = env.plant.contract()
    contract = env.contract()
    obs = env.get_observations()
    assert contract["observation_dim"] == plain["observation_dim"] + 1 == obs["policy"].shape[1]
    assert contract["observation_fields"][-1] == "pose_priority"
    assert contract["pose_priority"]["default"] == pytest.approx(1 / 3)
    torch.testing.assert_close(obs["policy"][:, -1], env.priority)
    assert obs["critic"].shape[1] == obs["policy"].shape[1] + 10 + 2  # perturbations + plant one-hot
    assert 0 <= env.priority.min() and env.priority.max() <= 1 and env.priority.std() > 0.1
    for _ in range(3):
        obs = env.step(torch.zeros(32, 3))[0]
    torch.testing.assert_close(obs["policy"][:, -1], env.priority)


@needs_models
def test_carriage_rate_penalty_only_lowers_the_reward():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    rewards = {}
    for weight in (0.0, 1.0):
        env = HydraulicControlEnv(
            HydraulicControlEnvCfg(num_envs=64, device="cpu", seed=3, carriage_rate_weight=weight)
        )
        generator = torch.Generator().manual_seed(1)
        rewards[weight] = torch.stack(
            [env.step(3 * torch.randn(64, 3, generator=generator))[1] for _ in range(6)]
        )
    assert (rewards[1.0] <= rewards[0.0] + 1e-6).all()
    assert (rewards[1.0] < rewards[0.0] - 1e-4).any()


@needs_models
@pytest.mark.parametrize("hz", [10, 20, 25, 50])
def test_time_scaled_rewards_weigh_each_second_alike_at_any_policy_rate(hz):
    """Tracking and penalty terms are per 0.05 s: one simulated second weighs 20 units at every policy rate."""
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    env = HydraulicControlEnv(HydraulicControlEnvCfg(num_envs=2, device="cpu", policy_hz=hz))
    assert env.time_scale * hz == pytest.approx(20.0)


def _small_env_config(**overrides):
    from hydraulic_controller.env import HydraulicControlEnvCfg

    values = dict(
        num_envs=4,
        device="cpu",
        episode_length_s=60.0,
        extra_model_paths=(),
        governor_joint_speed_margin=0.0,
        motion_start_prob=0.0,
        gyro_observations=False,
        randomize=False,
        lookahead_steps=0,
    )
    values.update(overrides)
    return HydraulicControlEnvCfg(**values)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"speed_max": 0.0}, "speed_max"),
        ({"speed_min": 0.2}, "speed_min"),
        ({"pitch_rate_max": float("nan")}, "pitch_rate_max"),
        ({"episode_length_s": 0.0}, "episode_length_s"),
        ({"zero_speed_prob": 1.1}, "zero_speed_prob"),
        ({"command_hold_s": (2.0, 1.0)}, "command_hold_s"),
        ({"command_hold_s": (1.0,)}, "command_hold_s"),
        ({"noise_v": -0.01}, "noise_v"),
        ({"valve_gain_range": (1.2, 0.9)}, "valve_gain_range"),
        ({"joint_speed_scale_range": (0.0, 1.0)}, "joint_speed_scale_range"),
        ({"reset_pitch_std": -0.1}, "reset_pitch_std"),
        ({"motion_start_prob": 0.5, "motion_pool_size": 0}, "motion_pool_size"),
        ({"deadband_jitter_steps": -1}, "deadband_jitter_steps"),
        ({"track_sigma": (0.0, 0.1)}, "track_sigma"),
        ({"action_rate_scale": (-1.0, 1.0)}, "action_rate_scale"),
        ({"linear_accel": -0.1}, "linear_accel"),
        ({"lookahead_steps": -1}, "lookahead_steps"),
        ({"lookahead_steps": 20, "command_hold_s": (1.0, 2.0)}, "lookahead_steps"),
        ({"deadband_ticks": ((0, 0, 0),)}, "deadband_ticks"),
    ],
)
def test_invalid_configs_fail_before_models_are_loaded(monkeypatch, overrides, match):
    from hydraulic_controller import env as env_module
    from hydraulic_controller.env import HydraulicControlEnv

    def fail(*args, **kwargs):
        raise AssertionError("model loading must not run for an invalid config")

    monkeypatch.setattr(env_module, "ExcavatorKinematics", fail)
    monkeypatch.setattr(env_module, "HydraulicPlant", fail)
    cfg = _small_env_config(**overrides)
    with pytest.raises(ValueError, match=match):
        HydraulicControlEnv(cfg)


@needs_models
def test_packaged_default_config_builds_a_small_env():
    pytest.importorskip("rsl_rl")
    import yaml

    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    params = yaml.safe_load((ROOT / "models/controller/params/env.yaml").read_text())
    params.pop("model_path")
    params.pop("asset_path")
    params.update(
        extra_model_paths=(),
        num_envs=4,
        device="cpu",
        governor_joint_speed_margin=0.0,
        motion_start_prob=0.0,
    )
    cfg = HydraulicControlEnvCfg(**params)
    env = HydraulicControlEnv(cfg)
    assert env.get_observations()["policy"].shape[0] == 4
    env.step(torch.zeros(4, 3))


@needs_models
def test_no_randomize_gives_identity_plant_and_noise_free_sensors():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv

    cfg = _small_env_config(gyro_observations=True, randomize=False)
    env = HydraulicControlEnv(cfg)
    assert env._noise is None
    torch.testing.assert_close(env.plant.valve_gain, torch.ones_like(env.plant.valve_gain))
    torch.testing.assert_close(env.plant.valve_offset, torch.zeros_like(env.plant.valve_offset))
    torch.testing.assert_close(env.plant.speed_scale, torch.ones_like(env.plant.speed_scale))
    assert (env.plant.action_delay == 0).all()
    assert env.sensors is not None
    assert env.sensors.cfg.gyro_noise_std == env.sensors.cfg.gyro_bias_max == 0.0
    assert env.sensors.cfg.angle_noise_std == 0.0 and env.sensors.cfg.delay_max_steps == 0
    assert (env.sensors.bias == 0).all() and (env.sensors.delay == 0).all()
    torch.testing.assert_close(env.get_observations()["policy"], env.plant.observe(env.command))
    for _ in range(5):
        obs = env.step(torch.zeros(cfg.num_envs, 3))[0]
        torch.testing.assert_close(obs["policy"], env.plant.observe(env.command))


@needs_models
def test_disabled_curriculum_uses_final_settings():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv

    cfg = _small_env_config(curriculum_steps=0)
    env = HydraulicControlEnv(cfg)
    log = env.step(torch.zeros(cfg.num_envs, 3))[3]["log"]
    assert log["Curriculum/progress"].item() == pytest.approx(1.0)
    assert log["Tracking/sigma_mm_s"].item() == pytest.approx(30.0)


@needs_models
def test_curriculum_progress_advances_in_simulated_time():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv

    progress = {}
    for hz in (10, 20):
        cfg = _small_env_config(policy_hz=hz, curriculum_steps=200)
        env = HydraulicControlEnv(cfg)
        env.step(torch.zeros(cfg.num_envs, 3))
        progress[hz] = env.step(torch.zeros(cfg.num_envs, 3))[3]["log"]["Curriculum/progress"].item()
    assert progress[10] == pytest.approx(2 * progress[20])
    assert progress[20] == pytest.approx(1 / 200)


@needs_models
@pytest.mark.parametrize("hz", [10, 20, 50])
def test_action_rate_l2_reward_is_time_scaled(hz):
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv

    cfg = _small_env_config(policy_hz=hz)
    env = HydraulicControlEnv(cfg)
    env.common_step_counter = 1 << 30  # curriculum finished: final rate scale
    actions = torch.randn(cfg.num_envs, 3, generator=torch.Generator().manual_seed(0)) * 0.05
    previous = env.plant.u_cmd.clone()
    _, _, dones, extras = env.step(actions)
    assert not dones.any()
    du = env.plant.u_cmd - previous
    expected = -(
        cfg.action_rate_scale[1]
        * (cfg.action_rate_l1 * du.abs().sum(1) + cfg.action_rate_l2 / env.time_scale * du.square().sum(1))
    ).mean()
    assert extras["log"]["Reward/action_rate"].item() == pytest.approx(expected.item())


def test_default_lookahead_stays_a_fifth_of_a_second_across_policy_rates():
    import sys

    sys.path.insert(0, str(ROOT))
    import train_controller

    assert train_controller.default_lookahead_steps(20) == 4
    for hz in (5, 10, 20, 25, 50, 100):
        steps = train_controller.default_lookahead_steps(hz)
        assert steps / hz == pytest.approx(0.2)


def test_controller_policy_appends_the_pose_priority_slider():
    from hydraulic_controller.policy import ControllerPolicy

    policy = ControllerPolicy.__new__(ControllerPolicy)
    policy.contract = {"observation_dim": 5, "pose_priority": {"default": 1 / 3}}
    policy.has_pose_priority, policy.pose_priority, policy.lookahead_steps = True, 0.75, 0
    policy.inference = lambda x: x
    out = policy(torch.zeros(2, 4))
    assert out.shape == (2, 5) and (out[:, -1] == 0.75).all()
    assert policy(torch.ones(2, 5)).shape == (2, 5)  # already complete: left alone


@needs_models
def test_lookahead_is_the_request_the_environment_will_make():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    steps, n = 4, 64
    # Short holds so target switches happen inside the window; long episodes so few envs reset.
    cfg = HydraulicControlEnvCfg(
        num_envs=n,
        device="cpu",
        seed=5,
        lookahead_steps=steps,
        command_hold_s=(0.3, 0.6),
        episode_length_s=60.0,
    )
    env = HydraulicControlEnv(cfg)
    contract, obs = env.contract(), env.get_observations()
    assert contract["observation_dim"] == env.plant.contract()["observation_dim"] + 3 * steps
    assert contract["observation_dim"] == obs["policy"].shape[1] and contract["lookahead"]["steps"] == steps
    switched = False
    for _ in range(10):
        start, ahead = env.requested.clone(), env._lookahead()
        torch.testing.assert_close(obs["policy"][:, -3 * steps :], ahead.flatten(1))
        kept = torch.ones(n, dtype=torch.bool)
        for j in range(steps):
            before = env.target.clone()
            obs, _, dones, _ = env.step(torch.zeros(n, 3))
            switched |= bool(((env.target != before).any(1) & ~dones.bool()).any())
            kept &= ~dones.bool()
            torch.testing.assert_close(env.requested[kept], start[kept] + ahead[kept, j])
    assert switched


@needs_models
def test_acceleration_tracking_only_raises_the_reward():
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    rewards = {}
    for weight in (0.0, 0.4):
        env = HydraulicControlEnv(
            HydraulicControlEnvCfg(num_envs=64, device="cpu", seed=3, accel_weight=weight)
        )
        generator = torch.Generator().manual_seed(1)
        rewards[weight] = torch.stack(
            [env.step(3 * torch.randn(64, 3, generator=generator))[1] for _ in range(6)]
        )
    assert (rewards[0.4] >= rewards[0.0] - 1e-6).all()
    assert (rewards[0.4] > rewards[0.0] + 1e-4).any()


def test_controller_policy_holds_the_request_without_lookahead():
    from hydraulic_controller.policy import ControllerPolicy

    policy = ControllerPolicy.__new__(ControllerPolicy)
    policy.contract = {"observation_dim": 4 + 2 * 3}
    policy.has_pose_priority, policy.lookahead_steps = False, 2
    policy.inference = lambda x: x
    out = policy(torch.ones(2, 4))
    assert out.shape == (2, 10) and (out[:, 4:] == 0).all()
    ahead = policy.future(lambda tick: torch.full((2, 3), float(tick)), 10, 5)
    torch.testing.assert_close(ahead, torch.tensor([5.0, 10.0])[None, :, None].expand(2, 2, 3))
    torch.testing.assert_close(policy(torch.ones(2, 4), ahead)[:, 4:], ahead.flatten(1))


def test_acceleration_reward_compares_with_the_command_change():
    """The next step's reference acceleration is this step's command change, except right after a reset."""
    pytest.importorskip("rsl_rl")
    from hydraulic_controller.env import HydraulicControlEnv, HydraulicControlEnvCfg

    env = HydraulicControlEnv(
        HydraulicControlEnvCfg(num_envs=64, device="cpu", seed=3, command_step_prob=1.0)
    )
    changed = False
    for _ in range(40):
        before = env.command.clone()
        dones = env.step(torch.zeros(64, 3))[2].bool()
        torch.testing.assert_close(env._last_command[~dones], before[~dones])
        torch.testing.assert_close(env._last_command[dones], env.command[dones])
        changed |= bool((env.command[~dones] != before[~dones]).any())
    assert changed, "commands should change within 40 steps"
