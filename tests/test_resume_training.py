"""Resume and policy-only initialization state handling for train_controller.py."""

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_controller


class FakeRunner:
    def __init__(self):
        self.current_learning_iteration = 0
        self.load_calls = []

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        self.load_calls.append((path, load_cfg))
        state = torch.load(path, map_location="cpu", weights_only=False)
        if load_cfg is None or load_cfg.get("iteration", False):
            self.current_learning_iteration = state.get("iter", 0)
        return state.get("infos")


class FakeEnv:
    def __init__(self, policy_hz=20):
        self.common_step_counter = 0
        self.time_scale = 20.0 / policy_hz


class FakeLogger:
    def __init__(self):
        self.saved = []

    def save_model(self, path, iteration):
        self.saved.append((path, iteration))


class FakeAlg:
    def __init__(self):
        self.saved = False

    def save(self):
        self.saved = True
        return {"actor_state_dict": {}, "critic_state_dict": {}, "optimizer_state_dict": {}}


class SavingRunner:
    def __init__(self, iteration=5):
        self.alg = FakeAlg()
        self.logger = FakeLogger()
        self.current_learning_iteration = iteration


def _write_checkpoint(path: Path, state: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def test_resume_restores_curriculum_reference_steps_across_policy_rates(tmp_path):
    checkpoint = _write_checkpoint(
        tmp_path / "run" / "model_10.pt",
        {"iter": 10, "curriculum_reference_steps": 400.0},
    )
    for policy_hz, expected_counter in [(20, 400), (10, 200), (50, 1000)]:
        runner, env = FakeRunner(), FakeEnv(policy_hz=policy_hz)
        args = argparse.Namespace(resume=str(checkpoint), init_from=None)
        train_controller.load_runner_checkpoint(runner, args, env, num_steps_per_env=24)
        assert env.common_step_counter == expected_counter
        assert runner.current_learning_iteration == 10
        assert runner.load_calls == [(str(checkpoint), None)]


def test_resume_legacy_checkpoint_falls_back_to_iteration_progress(tmp_path):
    checkpoint = _write_checkpoint(tmp_path / "run" / "model_7.pt", {"iter": 7})
    runner, env = FakeRunner(), FakeEnv(policy_hz=20)
    args = argparse.Namespace(resume=str(checkpoint), init_from=None)
    train_controller.load_runner_checkpoint(runner, args, env, num_steps_per_env=24)
    assert env.common_step_counter == (7 + 1) * 24
    assert runner.current_learning_iteration == 7


def test_init_from_loads_only_weights_and_resets_training_state(tmp_path):
    checkpoint = _write_checkpoint(
        tmp_path / "run" / "model_99.pt",
        {"iter": 99, "curriculum_reference_steps": 400.0},
    )
    runner, env = FakeRunner(), FakeEnv(policy_hz=10)
    env.common_step_counter = 123
    args = argparse.Namespace(resume=None, init_from=str(checkpoint))
    train_controller.load_runner_checkpoint(runner, args, env, num_steps_per_env=24)
    assert runner.load_calls == [
        (
            str(checkpoint),
            {"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False},
        )
    ]
    assert env.common_step_counter == 0
    assert runner.current_learning_iteration == 0


def test_parser_rejects_resume_with_init_from():
    parser = train_controller.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--resume", "a.pt", "--init_from", "b.pt"])
    assert exc.value.code == 2
    args = parser.parse_args([])
    assert args.resume is None and args.init_from is None


def test_tracking_point_reads_init_from_contract_and_rejects_mismatch(tmp_path):
    directory = tmp_path / "run"
    checkpoint = _write_checkpoint(directory / "model_0.pt", {})
    (directory / "controller_contract.json").write_text(json.dumps({"tracked_point": "tip"}))
    assert train_controller.tracking_point(init_from=checkpoint) == "tip"
    assert train_controller.tracking_point(None, "tip", init_from=checkpoint) == "tip"
    with pytest.raises(ValueError, match="Cannot initialize from a tip-tracking checkpoint"):
        train_controller.tracking_point(None, "pivot", init_from=checkpoint)


def test_checkpoint_validation_errors_are_clear(tmp_path):
    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        train_controller.tracking_point(init_from=missing)
    directory = tmp_path / "no_contract"
    checkpoint = _write_checkpoint(directory / "model_0.pt", {})
    with pytest.raises(FileNotFoundError, match="Checkpoint contract not found"):
        train_controller.tracking_point(init_from=checkpoint)
    runner, env = FakeRunner(), FakeEnv()
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        train_controller.load_runner_checkpoint(
            runner, argparse.Namespace(resume=str(missing), init_from=None), env, 24
        )


def test_saved_checkpoint_persists_curriculum_reference_steps(tmp_path):
    runner, env = SavingRunner(iteration=5), FakeEnv(policy_hz=10)
    env.common_step_counter = 150
    path = tmp_path / "model_5.pt"
    train_controller.save_checkpoint(runner, env, path, infos={"note": "ok"})
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["iter"] == 5
    assert state["infos"] == {"note": "ok"}
    assert state["curriculum_reference_steps"] == 300.0
    assert runner.logger.saved == [(path, 5)]
