"""Focused tests for deterministic checkpoint evaluation, logging and the run manifest."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_controller
from hydraulic_controller import evaluation
from hydraulic_controller.benchmark import PLANTS, BenchmarkConfig


def _summary(
    *,
    failures=0,
    ep_max_p90=5.0,
    ep_max=6.0,
    ep_avg=2.0,
    eo_max=1.0,
    velocity_rmse=2.0,
    speed_ratio=1.0,
    stop_residual=1.0,
    cross_track=0.5,
    hold_drift=0.1,
    du_p99=0.02,
    saturation=0.0,
):
    return {
        "held": [
            {
                "plant": "nominal",
                "speed_mm_s": 20.0,
                "conditions": 16,
                "usable": 16,
                "speed_ratio": speed_ratio,
                "velocity_rmse_mm_s": velocity_rmse,
                "cross_track_mm_s": cross_track,
                "stop_residual_mm_s": stop_residual,
                "hold_drift_deg": hold_drift,
                "du_p50": du_p99 / 2,
                "du_p99": du_p99,
                "saturation_fraction": saturation,
                "failures": failures,
            }
        ],
        "trajectory": [
            {
                "plant": "nominal",
                "speed_mm_s": 20.0,
                "conditions": 12,
                "usable": 12,
                "ep_avg_mm": ep_avg,
                "ep_max_mm": ep_max,
                "ep_max_p90_mm": ep_max_p90,
                "path_dev_avg_mm": ep_avg,
                "path_dev_max_mm": ep_max,
                "v_max_mm_s": 20.0,
                "eo_avg_deg": eo_max / 2,
                "eo_max_deg": eo_max,
                "eta_s": 0.1,
                "failures": failures,
            }
        ],
    }


def _held_row(plant):
    return {
        "plant": plant,
        "speed_mm_s": 20.0,
        "pose": 0,
        "direction_deg": 0.0,
        "feasible": True,
        "speed_ratio": 1.0,
        "velocity_rmse_mm_s": 1.0,
        "cross_track_mm_s": 0.2,
        "stop_residual_mm_s": 0.5,
        "hold_drift_deg": 0.05,
        "governor_fraction": 0.0,
        "failed": False,
        "du_p50": 0.01,
        "du_p99": 0.02,
        "du_gt_0p1_fraction": 0.0,
        "saturation_fraction": 0.0,
    }


def _trajectory_row(plant):
    return {
        "plant": plant,
        "shape": "circle_ccw",
        "speed_mm_s": 20.0,
        "pose": 0,
        "ep_avg_mm": 1.0,
        "ep_max_mm": 2.0,
        "path_dev_avg_mm": 0.5,
        "path_dev_max_mm": 1.0,
        "v_max_mm_s": 20.0,
        "eo_avg_deg": 0.1,
        "eo_max_deg": 0.2,
        "eta_s": 0.1,
        "final_error_mm": 0.5,
        "governor_fraction": 0.0,
        "failed": False,
        "du_p50": 0.01,
        "du_p99": 0.02,
        "du_gt_0p1_fraction": 0.0,
        "saturation_fraction": 0.0,
    }


def test_score_orders_failures_before_tracking_and_chatter():
    clean_but_noisy = evaluation.score_summary(
        _summary(ep_max=50.0, velocity_rmse=20.0, du_p99=0.5, saturation=0.9)
    )
    failed_but_perfect = evaluation.score_summary(
        _summary(
            failures=1,
            ep_max=1.0,
            ep_max_p90=1.0,
            ep_avg=1.0,
            eo_max=0.1,
            velocity_rmse=0.1,
            stop_residual=0.1,
            cross_track=0.1,
            hold_drift=0.01,
            du_p99=0.001,
            saturation=0.0,
        )
    )
    assert failed_but_perfect["values"]["failures"] == 2
    assert clean_but_noisy["key"] < failed_but_perfect["key"]


def test_score_orders_tracking_before_chatter_and_then_chatter():
    better_tracking_chattery = evaluation.score_summary(
        _summary(
            ep_max=4.0,
            ep_max_p90=3.0,
            ep_avg=1.0,
            velocity_rmse=1.0,
            stop_residual=0.5,
            du_p99=0.5,
            saturation=0.8,
        )
    )
    worse_tracking_smooth = evaluation.score_summary(
        _summary(
            ep_max=8.0,
            ep_max_p90=7.0,
            ep_avg=3.0,
            velocity_rmse=3.0,
            stop_residual=2.0,
            du_p99=0.01,
            saturation=0.0,
        )
    )
    assert better_tracking_chattery["key"] < worse_tracking_smooth["key"]

    smooth = evaluation.score_summary(_summary(du_p99=0.01, saturation=0.0))
    chattery = evaluation.score_summary(_summary(du_p99=0.2, saturation=0.1))
    assert smooth["key"] < chattery["key"]
    assert smooth["values"]["du_p99"] < chattery["values"]["du_p99"]

    ratio_error = evaluation.score_summary(_summary(speed_ratio=0.8))
    exact_ratio = evaluation.score_summary(_summary(speed_ratio=1.0))
    assert ratio_error["values"]["held_speed_ratio_error"] == pytest.approx(0.2)
    assert exact_ratio["key"] < ratio_error["key"]


def test_score_is_documented_and_penalizes_missing_metrics():
    score = evaluation.score_summary(_summary())
    assert score["objective"] == "lexicographic_min"
    assert score["rule"] == list(evaluation.SCORE_KEYS)
    assert list(score["values"]) == list(evaluation.SCORE_KEYS)
    assert score["key"] == [score["values"][name] for name in evaluation.SCORE_KEYS]
    assert score["description"]

    empty = evaluation.score_summary({"held": [], "trajectory": []})
    assert empty["values"]["failures"] == 0
    for name in evaluation.SCORE_KEYS[1:]:
        assert empty["values"][name] == evaluation.NONFINITE_PENALTY


def test_reduced_evaluation_config_covers_all_plants_and_is_reduced():
    cfg = evaluation.EVALUATION_CONFIG
    full = BenchmarkConfig()
    assert set(cfg.plants) == set(PLANTS)
    assert set(cfg.held_speeds_mm_s) < set(full.held_speeds_mm_s)
    assert set(cfg.trajectory_speeds_mm_s) < set(full.trajectory_speeds_mm_s)
    assert cfg.poses < full.poses


def _evaluation_result(checkpoint: Path, ep_max: float, digest: str) -> dict:
    summary = _summary(ep_max=ep_max)
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "config": {"poses": 2},
        "summary": summary,
        "score": evaluation.score_summary(summary),
        "elapsed_s": 1.25,
    }


def test_evaluation_log_appends_jsonl_and_updates_best_only_when_strictly_better(tmp_path):
    log_dir = tmp_path / "run"
    results = [
        (500, _evaluation_result(tmp_path / "model_500.pt", 6.0, "a" * 64)),
        (1000, _evaluation_result(tmp_path / "model_1000.pt", 8.0, "b" * 64)),
        (1500, _evaluation_result(tmp_path / "model_1500.pt", 4.0, "c" * 64)),
        (2000, _evaluation_result(tmp_path / "model_2000.pt", 4.0, "d" * 64)),
    ]
    outcomes = [evaluation.write_evaluation_log(log_dir, iteration, result) for iteration, result in results]
    assert [outcome["updated"] for outcome in outcomes] == [True, False, True, False]

    for iteration, _ in results:
        saved = json.loads((log_dir / "eval" / f"eval_{iteration}.json").read_text())
        assert saved["iteration"] == iteration
        assert "summary" in saved and "score" in saved

    rows = [json.loads(line) for line in (log_dir / "evaluations.jsonl").read_text().splitlines()]
    assert [row["iteration"] for row in rows] == [500, 1000, 1500, 2000]
    assert all("summary" not in row for row in rows)
    assert rows[0]["score"] == results[0][1]["score"]["key"]

    best = json.loads((log_dir / "best.json").read_text())
    assert best["iteration"] == 1500
    assert best["checkpoint"] == results[2][1]["checkpoint"]
    assert best["checkpoint_sha256"] == "c" * 64
    assert best["score"] == results[2][1]["score"]["key"]
    assert best["metrics"] == results[2][1]["score"]["values"]
    assert best["rule"]["keys"] == list(evaluation.SCORE_KEYS)
    assert best["eval_file"] == "eval/eval_1500.json"


def test_build_and_write_run_manifest_records_hashes_and_evaluation_metadata(tmp_path):
    log_dir = tmp_path / "run"
    (log_dir / "params").mkdir(parents=True)
    env_yaml = b"model_path: models/model_booms\n"
    agent_yaml = b"seed: 7\n"
    contract_bytes = json.dumps({"version": 2}).encode()
    (log_dir / "params" / "env.yaml").write_bytes(env_yaml)
    (log_dir / "params" / "agent.yaml").write_bytes(agent_yaml)
    (log_dir / "controller_contract.json").write_bytes(contract_bytes)
    contract = {
        "version": 2,
        "policy_hz": 20.0,
        "tracked_point": "pivot",
        "observation_dim": 176,
        "action_transform": "tanh",
        "model_path": "models/model_booms",
        "model_files": {"mlp_state_dict.pt": "f" * 64},
    }
    args = argparse.Namespace(
        run_name="smoke",
        seed=7,
        eval_interval=250,
        log_dir=log_dir,
        actor_dims=[128, 128],
        model=None,
    )
    manifest = train_controller.build_run_manifest(
        log_dir,
        args,
        contract,
        command=["train_controller.py", "--seed", "7"],
        script=ROOT / "train_controller.py",
        git={"commit": "0" * 40, "dirty": True},
    )
    assert manifest["command"] == ["train_controller.py", "--seed", "7"]
    assert manifest["script"] == str((ROOT / "train_controller.py").resolve())
    assert manifest["seed"] == 7
    assert manifest["args"]["log_dir"] == str(log_dir)
    assert manifest["args"]["actor_dims"] == [128, 128]
    assert manifest["git"] == {"commit": "0" * 40, "dirty": True}
    assert manifest["hashes"] == {
        "params/env.yaml": hashlib.sha256(env_yaml).hexdigest(),
        "params/agent.yaml": hashlib.sha256(agent_yaml).hexdigest(),
        "controller_contract.json": hashlib.sha256(contract_bytes).hexdigest(),
    }
    assert manifest["models"]["model_path"] == "models/model_booms"
    assert manifest["models"]["model_files"] == {"mlp_state_dict.pt": "f" * 64}
    assert manifest["models"]["extra_model_files"] == {}
    assert manifest["models"]["contract_summary"]["observation_dim"] == 176
    assert manifest["evaluation"]["enabled"] is True
    assert manifest["evaluation"]["interval"] == 250
    assert set(manifest["evaluation"]["config"]["plants"]) == set(PLANTS)
    assert manifest["evaluation"]["score_keys"] == list(evaluation.SCORE_KEYS)
    assert manifest["completed_iteration"] is None
    assert manifest["eval_count"] == 0

    manifest.update(
        {
            "completed_iteration": 500,
            "best_checkpoint": "/tmp/model_500.pt",
            "best_score": [0.0],
            "eval_count": 1,
        }
    )
    path = train_controller.write_run_manifest(log_dir, manifest)
    loaded = json.loads(path.read_text())
    assert loaded == json.loads(json.dumps(manifest))
    assert loaded["completed_iteration"] == 500
    assert loaded["best_checkpoint"] == "/tmp/model_500.pt"
    assert loaded["eval_count"] == 1


def test_run_git_state_returns_nulls_when_git_fails(tmp_path):
    assert train_controller.run_git_state(tmp_path / "missing") == {"commit": None, "dirty": None}


def test_parser_exposes_eval_interval_default_and_zero_disable():
    parser = train_controller.build_parser()
    assert parser.parse_args([]).eval_interval == 500
    assert parser.parse_args(["--eval_interval", "0"]).eval_interval == 0


def test_main_rejects_negative_eval_interval(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_controller.py", "--eval_interval", "-1"])
    with pytest.raises(SystemExit) as exc:
        train_controller.main()
    assert exc.value.code == 2


def test_evaluate_checkpoint_runs_configured_plants_and_scores_summary(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model_500.pt"
    checkpoint.write_bytes(b"checkpoint")
    cfg = BenchmarkConfig(
        held_speeds_mm_s=(20.0,),
        trajectory_speeds_mm_s=(20.0,),
        poses=1,
        plants=("nominal", "slow_valves"),
    )
    context = evaluation.EvaluationContext(
        key=("fake",),
        kin=object(),
        poses=object(),
        limits=torch.tensor([[1.0, 2.0]] * 3),
    )
    calls = {"held": [], "trajectory": []}

    def fake_run_held(policy, kin, poses, plant, cfg_arg, limits):
        assert kin is context.kin and poses is context.poses and limits is context.limits
        calls["held"].append(plant)
        return [_held_row(plant)]

    def fake_run_trajectories(policy, kin, poses, plant, cfg_arg, keep_trace=False):
        calls["trajectory"].append(plant)
        return [_trajectory_row(plant)], {}

    monkeypatch.setattr(evaluation, "run_held", fake_run_held)
    monkeypatch.setattr(evaluation, "run_trajectories", fake_run_trajectories)
    monkeypatch.setattr(
        evaluation,
        "make_evaluation_context",
        lambda *args, **kwargs: pytest.fail("supplied context should be reused"),
    )
    result = evaluation.evaluate_checkpoint(
        checkpoint, device="cpu", cfg=cfg, policy=object(), context=context
    )
    assert calls["held"] == ["nominal", "slow_valves"]
    assert calls["trajectory"] == ["nominal", "slow_valves"]
    assert result["checkpoint"] == str(checkpoint.resolve())
    assert result["checkpoint_sha256"] == hashlib.sha256(b"checkpoint").hexdigest()
    assert result["held_conditions"] == 2
    assert result["trajectory_conditions"] == 2
    assert len(result["summary"]["held"]) == 2
    assert len(result["summary"]["trajectory"]) == 2
    assert result["score"] == evaluation.score_summary(result["summary"])
    assert result["score"]["values"]["failures"] == 0
    assert result["score"]["values"]["held_velocity_rmse_mm_s"] == pytest.approx(1.0)
    assert result["joint_speed_limits_rad_s"] == [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]
    assert result["elapsed_s"] >= 0


def test_checkpoint_evaluator_reuses_context_across_checkpoints(tmp_path, monkeypatch):
    checkpoint_a = tmp_path / "model_0.pt"
    checkpoint_b = tmp_path / "model_500.pt"
    checkpoint_a.write_bytes(b"a")
    checkpoint_b.write_bytes(b"b")
    cfg = BenchmarkConfig(
        held_speeds_mm_s=(20.0,),
        trajectory_speeds_mm_s=(20.0,),
        poses=1,
        plants=("nominal",),
    )
    contexts = []

    def fake_make_context(policy, cfg_arg=evaluation.EVALUATION_CONFIG):
        context = evaluation.EvaluationContext(
            key=("fake", len(contexts)),
            kin=object(),
            poses=object(),
            limits=torch.tensor([[1.0, 2.0]] * 3),
        )
        contexts.append(context)
        return context

    monkeypatch.setattr(evaluation, "make_evaluation_context", fake_make_context)
    monkeypatch.setattr(evaluation, "run_held", lambda *args: [_held_row("nominal")])
    monkeypatch.setattr(
        evaluation, "run_trajectories", lambda *args, **kwargs: ([_trajectory_row("nominal")], {})
    )
    evaluator = evaluation.CheckpointEvaluator(device="cpu", cfg=cfg)
    first = evaluator.evaluate(checkpoint_a, policy=object())
    second = evaluator.evaluate(checkpoint_b, policy=object())
    assert len(contexts) == 1
    assert first["checkpoint"] != second["checkpoint"]
    assert first["checkpoint_sha256"] != second["checkpoint_sha256"]
    assert first["score"] == second["score"]
