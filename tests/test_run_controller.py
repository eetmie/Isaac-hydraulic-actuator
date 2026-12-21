"""Benchmark speed selection tests for run_controller.py."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_controller


def write_checkpoint(directory: Path, name: str = "model_10.pt") -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"checkpoint-bytes")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def write_benchmark(directory: Path, payload: dict | str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "best_speed.json"
    text = payload if isinstance(payload, str) else json.dumps(payload)
    result.write_text(text)
    return result


def test_selected_speed_applies_matching_benchmark_from_result_dir(tmp_path, capsys):
    checkpoint, digest = write_checkpoint(tmp_path / "models")
    result_dir = tmp_path / "runs" / "benchmark"
    write_benchmark(result_dir, {"checkpoint_sha256": digest, "recommended_speed_mm_s": 75.0})

    assert run_controller.selected_speed(checkpoint, None, result_dir) == pytest.approx(0.075)
    assert "[INFO]" in capsys.readouterr().out


def test_selected_speed_explicit_override_wins(tmp_path, capsys):
    checkpoint, digest = write_checkpoint(tmp_path / "models")
    result_dir = tmp_path / "benchmark"
    write_benchmark(result_dir, {"checkpoint_sha256": digest, "recommended_speed_mm_s": 75.0})

    assert run_controller.selected_speed(checkpoint, 40.0, result_dir) == pytest.approx(0.04)


@pytest.mark.parametrize("requested", [float("nan"), float("inf"), 0.0, 120.1])
def test_selected_speed_rejects_invalid_override(tmp_path, requested):
    checkpoint, _ = write_checkpoint(tmp_path / "models")
    with pytest.raises(ValueError):
        run_controller.selected_speed(checkpoint, requested, tmp_path / "benchmark")


def test_selected_speed_applies_benchmark_next_to_checkpoint(tmp_path, capsys):
    checkpoint, digest = write_checkpoint(tmp_path / "models")
    result_dir = tmp_path / "empty_benchmark"
    sibling = checkpoint.parent / f"benchmark_{checkpoint.stem}"
    write_benchmark(sibling, {"checkpoint_sha256": digest, "recommended_speed_mm_s": 60.0})

    assert run_controller.selected_speed(checkpoint, None, result_dir) == pytest.approx(0.06)
    assert "[INFO]" in capsys.readouterr().out


def test_selected_speed_falls_back_for_mismatched_sha_and_missing_file(tmp_path):
    checkpoint, digest = write_checkpoint(tmp_path / "models")
    result_dir = tmp_path / "benchmark"
    write_benchmark(
        result_dir,
        {"checkpoint_sha256": "0" * 64, "recommended_speed_mm_s": 60.0},
    )

    assert run_controller.selected_speed(checkpoint, None, result_dir) == pytest.approx(0.03)
    assert run_controller.selected_speed(checkpoint, None, tmp_path / "missing") == pytest.approx(0.03)


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "[]",
        "{}",
        '{"recommended_speed_mm_s": 60.0}',
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": "abc"}',
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": true}',
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": NaN}',
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": Infinity}',
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": 0}',
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": 121}',
    ],
)
def test_selected_speed_warns_and_falls_back_on_invalid_recommendation(tmp_path, capsys, payload):
    checkpoint, digest = write_checkpoint(tmp_path / "models")
    result_dir = tmp_path / "benchmark"
    write_benchmark(result_dir, payload.replace("<DIGEST>", digest))

    assert run_controller.selected_speed(checkpoint, None, result_dir) == pytest.approx(0.03)
    assert "[WARN]" in capsys.readouterr().out


def test_selected_speed_continues_past_invalid_result_to_sibling_benchmark(tmp_path, capsys):
    checkpoint, digest = write_checkpoint(tmp_path / "models")
    result_dir = tmp_path / "benchmark"
    write_benchmark(
        result_dir,
        '{"checkpoint_sha256": "<DIGEST>", "recommended_speed_mm_s": 999}'.replace("<DIGEST>", digest),
    )
    sibling = checkpoint.parent / f"benchmark_{checkpoint.stem}"
    write_benchmark(sibling, {"checkpoint_sha256": digest, "recommended_speed_mm_s": 50.0})

    assert run_controller.selected_speed(checkpoint, None, result_dir) == pytest.approx(0.05)
    output = capsys.readouterr().out
    assert "[WARN]" in output and "[INFO]" in output
