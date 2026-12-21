"""Fast tests for booms evaluation stratification, pitch metrics and acceptance rules."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import training.train_booms as train_booms
from actuators.hydraulic_actuator import MLP
from training.train_booms import (
    independent_test_available,
    passes_acceptance_guard,
    resolve_acceptance,
    selection_score,
    stratified_cases,
)


def _metrics(
    *,
    path=1.0,
    rest=0.05,
    stop=0.001,
    pitch_path=0.5,
    rest_pitch=0.05,
    stop_pitch=0.001,
    endpoint=1.0,
    pitch_endpoint=0.5,
    finite=True,
):
    return {
        "finite": finite,
        "path10_deg": path,
        "rest10_deg": rest,
        "stop_rate_rad_s": stop,
        "pitch_path_deg": pitch_path,
        "rest10_pitch_deg": rest_pitch,
        "stop_pitch_rate_rad_s": stop_pitch,
        "30": {"endpoint_deg": endpoint, "pitch_endpoint_deg": pitch_endpoint},
    }


def test_stratified_cases_round_robin_across_chunks():
    long_chunk = {"q": np.zeros(100)}
    short_chunk = {"q": np.zeros(30)}
    cases = stratified_cases([long_chunk, short_chunk], count=3, start=10, stride=20)
    assert [(chunk is long_chunk, start) for chunk, start in cases] == [
        (True, 10),
        (False, 10),
        (True, 30),
    ]
    assert stratified_cases([long_chunk], count=0) == []

    chunks = [{"q": np.zeros(60)} for _ in range(3)]
    index_of = {id(chunk): index for index, chunk in enumerate(chunks)}
    cases = stratified_cases(chunks, count=5, start=10, stride=20)
    assert [(index_of[id(chunk)], start) for chunk, start in cases] == [
        (0, 10),
        (1, 10),
        (2, 10),
        (0, 30),
        (1, 30),
    ]


class _ZeroNet:
    def eval(self):
        return self


class _ZeroPredictor:
    def __init__(self, path, device):
        self.net = _ZeroNet()

    def next_velocity(self, q, vh, uh):
        return torch.zeros_like(q)


def test_evaluate_reports_carriage_pitch_metrics(monkeypatch):
    monkeypatch.setattr(train_booms, "Predictor", _ZeroPredictor)

    rng = np.random.default_rng(3)
    rows = 3200
    q = rng.normal(0, 0.1, (rows, 4)).astype(np.float32)
    v = rng.normal(0, 0.2, (rows, 4)).astype(np.float32)
    chunk = {
        "q": q,
        "v": v,
        "target_q": q.copy(),
        "target_v": v.copy(),
        "u": rng.uniform(-0.5, 0.5, (rows, 3)).astype(np.float32),
    }
    result = train_booms.evaluate("unused", [chunk], "cpu", count=1)

    assert result["finite"] is True
    for horizon in ("0.01", "1", "10", "30"):
        metrics = result[horizon]
        assert {
            "cases",
            "path_deg",
            "endpoint_deg",
            "velocity_rmse_rad_s",
            "pitch_path_deg",
            "pitch_endpoint_deg",
            "pitch_velocity_rmse_rad_s",
        } <= metrics.keys()
    assert result["pitch_path_deg"] == result["10"]["pitch_path_deg"]
    assert {"rest10_pitch_deg", "stop_pitch_rate_rad_s"} <= result.keys()


def test_selection_score_and_acceptance_guard_include_pitch():
    baseline = _metrics()
    better = _metrics(path=0.9)
    pitch_worse = _metrics(path=0.9, pitch_path=0.65)
    assert selection_score(better) < selection_score(baseline)
    assert selection_score(pitch_worse) > selection_score(better)

    assert passes_acceptance_guard(baseline, better)
    assert not passes_acceptance_guard(baseline, pitch_worse)
    assert not passes_acceptance_guard(baseline, _metrics(path=1.0))
    assert not passes_acceptance_guard(baseline, _metrics(path=0.9, finite=False))
    assert not passes_acceptance_guard(baseline, _metrics(path=0.9, rest_pitch=0.2))
    assert not passes_acceptance_guard(baseline, _metrics(path=0.9, pitch_endpoint=0.9))
    assert not passes_acceptance_guard(baseline, _metrics(path=0.9, stop_pitch=0.02))

    small_pitch = _metrics(pitch_path=0.02)
    assert passes_acceptance_guard(small_pitch, _metrics(path=0.9, pitch_path=0.09))


def test_independent_test_availability_requires_flag_and_test_chunks():
    assert independent_test_available({"independent_test_available": True, "chunks": [{"split": "test"}]})
    assert not independent_test_available(
        {"independent_test_available": False, "chunks": [{"split": "test"}]}
    )
    assert not independent_test_available({"independent_test_available": True, "chunks": [{"split": "dev"}]})
    assert not independent_test_available({"independent_test_available": True})


def test_resolve_acceptance_uses_independent_test_when_available():
    baseline_dev, candidate_dev = _metrics(), _metrics(path=0.9)
    baseline_test, candidate_test = _metrics(path=2.0), _metrics(path=1.8)
    decision = resolve_acceptance(
        baseline_dev,
        candidate_dev,
        test_available=True,
        allow_dev_only_acceptance=False,
        baseline_test=baseline_test,
        candidate_test=candidate_test,
    )
    assert decision["candidate_accepted"] is True
    assert decision["acceptance_split"] == "test"
    assert decision["baseline_metrics"]["path10_deg"] == 2.0
    assert decision["candidate_metrics"]["path10_deg"] == 1.8
    assert "independent test" in decision["note"]
    assert "carriage-pitch" in decision["rule"]

    rejected = resolve_acceptance(
        baseline_dev,
        candidate_dev,
        test_available=True,
        allow_dev_only_acceptance=True,
        baseline_test=_metrics(path=2.0),
        candidate_test=_metrics(path=2.1),
    )
    assert rejected["candidate_accepted"] is False


def test_resolve_acceptance_requires_test_unless_dev_override_enabled():
    baseline, better = _metrics(), _metrics(path=0.9)
    blocked = resolve_acceptance(
        baseline,
        better,
        test_available=False,
        allow_dev_only_acceptance=False,
    )
    assert blocked["candidate_accepted"] is False
    assert blocked["acceptance_split"] == "unavailable"
    assert "WARNING" in blocked["note"]
    assert "--allow_dev_only_acceptance" in blocked["note"]
    assert "Baseline selected" in blocked["rule"]

    override = resolve_acceptance(
        baseline,
        better,
        test_available=False,
        allow_dev_only_acceptance=True,
    )
    assert override["candidate_accepted"] is True
    assert override["acceptance_split"] == "dev_override"
    assert "dev split" in override["rule"]

    pitch_rejected = resolve_acceptance(
        baseline,
        _metrics(path=0.9, pitch_path=0.7),
        test_available=False,
        allow_dev_only_acceptance=True,
    )
    assert pitch_rejected["candidate_accepted"] is False


def test_parser_defaults_preserve_historical_training_settings():
    args = train_booms.build_parser().parse_args(["train"])
    assert args.lr == 1e-5
    assert args.weight_decay == 0.0
    assert args.grad_clip == 2.0
    assert args.lr_schedule == "fixed"
    assert args.rest_weight == 0.2
    assert args.pretrain_lr == 1e-3
    assert args.pretrain_steps == 8000
    assert args.pretrain_weight_decay == 1e-5
    assert args.pretrain_grad_clip == 0.0
    assert args.seed == 731

    overridden = train_booms.build_parser().parse_args(
        [
            "train",
            "--weight_decay",
            "0.01",
            "--grad_clip",
            "0",
            "--lr_schedule",
            "cosine",
            "--rest_weight",
            "0.0",
            "--pretrain_weight_decay",
            "0.0",
            "--pretrain_grad_clip",
            "1.5",
        ]
    )
    assert overridden.weight_decay == 0.01
    assert overridden.grad_clip == 0.0
    assert overridden.lr_schedule == "cosine"
    assert overridden.rest_weight == 0.0
    assert overridden.pretrain_weight_decay == 0.0
    assert overridden.pretrain_grad_clip == 1.5


def test_main_optimizer_and_cosine_schedule_respect_flags():
    net = torch.nn.Linear(2, 1)
    args = SimpleNamespace(lr=1e-3, weight_decay=0.1, lr_schedule="fixed", steps=4)
    opt, schedule = train_booms.make_main_optimizer(net, args)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert schedule is None

    args.lr_schedule = "cosine"
    opt, schedule = train_booms.make_main_optimizer(net, args)
    assert schedule is not None
    for _ in range(4):
        opt.step()
        schedule.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-5, rel=1e-6)


def test_rest_loss_scales_with_weight_and_gradient_clip_is_optional():
    rv = torch.tensor([1.0])
    scale = torch.tensor([2.0])
    assert train_booms.rest_loss(rv, scale, 0.2).item() == pytest.approx(0.05)
    assert train_booms.rest_loss(rv, scale, 0.0).item() == 0.0

    net = torch.nn.Linear(1, 1)
    net.weight.grad = torch.tensor([[10.0]])
    net.bias.grad = torch.tensor([0.0])
    train_booms._clip_gradients(net.parameters(), 0.0)
    assert net.weight.grad.item() == 10.0
    train_booms._clip_gradients(net.parameters(), 1.0)
    assert net.weight.grad.norm().item() <= 1.0 + 1e-6


@pytest.mark.parametrize(
    "pretrain_kwargs",
    [{}, {"pretrain_weight_decay": 0.05, "pretrain_grad_clip": 0.5}],
)
def test_init_scratch_accepts_pretrain_optimizer_knobs(pretrain_kwargs):
    rng = np.random.default_rng(4)
    chunks = [
        {
            "q": rng.normal(0, 0.1, (8, 4)).astype(np.float32),
            "target_v": rng.normal(0, 0.2, (8, 4)).astype(np.float32),
            "u": rng.uniform(-0.5, 0.5, (8, 3)).astype(np.float32),
        }
        for _ in range(2)
    ]
    p = SimpleNamespace(net=MLP(231, 4, [4], "relu"), src=SimpleNamespace())
    args = SimpleNamespace(
        seed=7,
        device="cpu",
        pretrain_lr=1e-3,
        pretrain_steps=2,
        **pretrain_kwargs,
    )
    train_booms.init_scratch(p, chunks, args)
    assert p.src._x_mean.shape == (231,)
    assert p.src._x_std.shape == (231,)
    assert p.src._y_mean.shape == (4,)
    assert p.src._y_std.shape == (4,)
    assert all(torch.isfinite(value).all() for value in p.net.state_dict().values())
