"""Tests for deterministic, self-consistent model artifact serialization."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training.train_booms import (
    DEFAULT_MODEL,
    digest,
    model_fingerprint,
    save_candidate,
)
from training.train_booms import MODEL_FILES as BOOMS_MODEL_FILES
from training.train_slew import (
    HU,
    HV,
    Slew,
    save,
)
from training.train_slew import MODEL_FILES as SLEW_MODEL_FILES

PROVENANCE_FIELDS = (
    "dataset_manifest_sha256",
    "split_manifest_sha256",
    "seed",
    "baseline",
    "baseline_fingerprint",
    "step",
    "label",
)


def _fake_predictor():
    src = SimpleNamespace(
        _x_mean=torch.zeros(4),
        _x_std=torch.ones(4),
        _y_mean=torch.zeros(3),
        _y_std=torch.ones(3),
    )
    net = SimpleNamespace(
        state_dict=lambda: {"layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    )
    return SimpleNamespace(src=src, net=net)


def _slew_model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, HV + HU)).astype(np.float32)
    y = rng.normal(size=(8, 1)).astype(np.float32)
    return Slew([4], x, y, "cpu")


def _slew_info():
    return {
        "seed": 3,
        "split": "prepared group split",
        "label": "base gyro z",
        "selection_rule": "rest limit then path error",
        "selection": "evaluated at step 0",
        "dev_path_rad": 0.02,
        "rest_drift_rad_s": 0.0,
        "selection_step": 0,
    }


def test_booms_save_candidate_writes_manifest_and_portable_provenance(tmp_path):
    original = DEFAULT_MODEL
    sensor_contract = json.loads((original / "model_meta.json").read_text())["training"]["sensor_contract"]
    baseline_fingerprint = model_fingerprint(original)
    provenance = {
        "dataset_manifest_sha256": "a" * 64,
        "split_manifest_sha256": "b" * 64,
        "seed": 7,
        "baseline": str(original),
        "baseline_fingerprint": baseline_fingerprint,
    }
    out = tmp_path / "candidate"
    save_candidate(
        _fake_predictor(),
        original,
        out,
        12,
        "actuator",
        {"finite": True, "path10_deg": 1.25},
        sensor_contract,
        provenance=provenance,
    )

    assert {path.name for path in out.iterdir()} == set(BOOMS_MODEL_FILES) | {"release_manifest.json"}
    manifest = json.loads((out / "release_manifest.json").read_text())
    assert manifest["source"] == "training/train_booms.py"
    assert manifest["test_seen"] is False
    assert set(manifest["files"]) == set(BOOMS_MODEL_FILES)
    assert "release_manifest.json" not in manifest["files"]
    for name, expected in manifest["files"].items():
        assert expected == digest(out / name)
    assert digest(out / "release_manifest.json") not in manifest["files"].values()
    for field in PROVENANCE_FIELDS:
        assert field in manifest
    assert manifest["dataset_manifest_sha256"] == "a" * 64
    assert manifest["split_manifest_sha256"] == "b" * 64
    assert manifest["seed"] == 7
    assert manifest["baseline"] == "models/model_booms"
    assert not Path(manifest["baseline"]).is_absolute()
    assert manifest["baseline_fingerprint"] == baseline_fingerprint
    assert manifest["step"] == 12
    assert manifest["label"] == "actuator"

    meta = json.loads((out / "model_meta.json").read_text())
    training = meta["training"]
    assert meta["version"] == "actuator"
    assert training["parent"] == "models/model_booms"
    assert not Path(training["parent"]).is_absolute()
    assert training["baseline"] == "models/model_booms"
    assert training["baseline_fingerprint"] == baseline_fingerprint
    assert training["dataset_manifest_sha256"] == "a" * 64
    assert training["split_manifest_sha256"] == "b" * 64
    assert training["seed"] == 7
    assert training["step"] == 12
    assert training["label"] == "actuator"
    assert training["development"] == {"finite": True, "path10_deg": 1.25}


def test_booms_save_candidate_keeps_external_paths_as_strings(tmp_path):
    original = tmp_path / "external_parent"
    original.mkdir()
    (original / "model_meta.json").write_text((DEFAULT_MODEL / "model_meta.json").read_text())
    baseline = tmp_path / "external_baseline"
    provenance = {
        "dataset_manifest_sha256": "c" * 64,
        "split_manifest_sha256": "d" * 64,
        "seed": 11,
        "baseline": str(baseline),
        "baseline_fingerprint": {},
    }
    out = tmp_path / "candidate"
    save_candidate(
        _fake_predictor(),
        original,
        out,
        1,
        "actuator",
        {},
        {},
        provenance=provenance,
    )
    meta = json.loads((out / "model_meta.json").read_text())
    manifest = json.loads((out / "release_manifest.json").read_text())
    assert meta["training"]["parent"] == str(original.resolve())
    assert meta["training"]["baseline"] == str(baseline.resolve())
    assert manifest["baseline"] == str(baseline.resolve())


def test_slew_save_writes_explicit_manifest_without_self_hash(tmp_path):
    info = _slew_info()
    out = tmp_path / "model"
    save(_slew_model(), out, info)

    assert {path.name for path in out.iterdir()} == set(SLEW_MODEL_FILES) | {"release_manifest.json"}
    manifest = json.loads((out / "release_manifest.json").read_text())
    assert set(manifest) == {"source", "test_seen_at_release", "files"}
    assert manifest["source"] == "training/train_slew.py"
    assert manifest["test_seen_at_release"] is False
    assert list(manifest["files"]) == sorted(SLEW_MODEL_FILES)
    assert "release_manifest.json" not in manifest["files"]
    for name, expected in manifest["files"].items():
        assert expected == digest(out / name)
    assert digest(out / "release_manifest.json") not in manifest["files"].values()

    meta = json.loads((out / "model_meta.json").read_text())
    assert meta["version"] == "Slew-V2"
    assert meta["training"] == info


def test_slew_save_allows_empty_directory_but_rejects_reused_non_empty_directory(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    save(_slew_model(), empty, _slew_info())
    assert (empty / "release_manifest.json").is_file()

    reused = tmp_path / "reused"
    reopened = tmp_path / "reopened"
    save(_slew_model(), reopened, _slew_info())
    reused.mkdir()
    (reused / "stale.txt").write_text("old artifact")
    with pytest.raises(FileExistsError, match="non-empty"):
        save(_slew_model(), reused, _slew_info())
    assert (reused / "stale.txt").read_text() == "old artifact"
    assert not (reused / "model_meta.json").exists()

    with pytest.raises(FileExistsError, match="non-empty"):
        save(_slew_model(), reopened, _slew_info())
    assert (Path(reopened) / "release_manifest.json").is_file()
