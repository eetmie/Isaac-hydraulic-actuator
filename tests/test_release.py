"""Check the distributed models and demo defaults without local training data."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from actuators.hydraulic_actuator import ACTIVATIONS


def test_neural_model_import_does_not_require_isaac():
    code = """
import importlib.abc
import sys
class NoIsaac(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"isaaclab", "isaacsim", "omni", "carb", "pxr"}:
            raise ImportError("Neural inference must not import " + fullname)
sys.meta_path.insert(0, NoIsaac())
from actuators import HydraulicActuatorNet
assert HydraulicActuatorNet.__name__ == "HydraulicActuatorNet"
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


ACTUATOR_MODEL_FILES = {
    "model_meta.json",
    "mlp_state_dict.pt",
    "x_mean.npy",
    "x_std.npy",
    "y_mean.npy",
    "y_std.npy",
}
REQUIRED_META_KEYS = {
    "dt",
    "target_mode",
    "hist_q",
    "hist_qdot",
    "hist_u",
    "qdot_stride",
    "u_stride",
    "include_q",
    "q_cols",
    "qdot_cols",
    "u_cols",
    "model",
    "version",
    "simulation_joint_names",
}
REQUIRED_MODEL_KEYS = {"hidden", "activation", "in_dim", "out_dim", "target"}


@pytest.mark.parametrize("name", ["model_booms", "model_slew"])
def test_release_hashes(name):
    folder = ROOT / "models" / name
    manifest = json.loads((folder / "release_manifest.json").read_text())
    for filename, expected in manifest["files"].items():
        assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("name", ["model_booms", "model_slew"])
def test_release_manifest_is_complete_without_self_hash(name):
    folder = ROOT / "models" / name
    manifest = json.loads((folder / "release_manifest.json").read_text())
    # The booms model also lists the poses it has data for, which controllers train from.
    expected_files = ACTUATOR_MODEL_FILES | ({"poses.npy"} if name == "model_booms" else set())
    assert set(manifest["files"]) == expected_files
    assert "release_manifest.json" not in manifest["files"]
    assert {path.name for path in folder.iterdir()} == expected_files | {"release_manifest.json"}
    manifest_hash = hashlib.sha256((folder / "release_manifest.json").read_bytes()).hexdigest()
    assert manifest_hash not in manifest["files"].values()
    for filename, expected in manifest["files"].items():
        assert expected == hashlib.sha256((folder / filename).read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["model_booms", "model_slew"])
def test_release_model_metadata_schema_and_dimensions(name):
    folder = ROOT / "models" / name
    meta = json.loads((folder / "model_meta.json").read_text())
    assert REQUIRED_META_KEYS <= set(meta)
    model = meta["model"]
    assert REQUIRED_MODEL_KEYS <= set(model)

    assert meta["target_mode"] in ("delta_velocity", "velocity")
    assert model["target"] in ("delta_velocity", "velocity")
    assert isinstance(meta["include_q"], bool)
    assert isinstance(meta["dt"], (int, float)) and meta["dt"] > 0
    for key in ("hist_q", "hist_qdot", "hist_u", "qdot_stride", "u_stride"):
        assert isinstance(meta[key], int) and meta[key] >= 0
    assert meta["hist_q"] >= 1 and meta["hist_u"] >= 1
    assert meta["qdot_stride"] >= 1 and meta["u_stride"] >= 1
    for key in ("q_cols", "qdot_cols", "u_cols"):
        assert isinstance(meta[key], list) and meta[key]
        assert all(isinstance(column, str) for column in meta[key])

    feature_width = 0
    if meta["include_q"]:
        feature_width += meta["hist_q"] * len(meta["q_cols"])
    if meta["hist_qdot"] > 0:
        feature_width += meta["hist_qdot"] * len(meta["qdot_cols"])
    feature_width += meta["hist_u"] * len(meta["u_cols"])
    assert model["in_dim"] == feature_width
    assert model["out_dim"] == len(meta["qdot_cols"])
    assert len(meta["q_cols"]) == len(meta["qdot_cols"]) == model["out_dim"]

    hidden = model["hidden"]
    assert isinstance(hidden, list) and hidden
    assert all(isinstance(width, int) and width > 0 for width in hidden)
    assert model["activation"] in ACTIVATIONS
    assert isinstance(meta["version"], str) and meta["version"]
    assert isinstance(meta["simulation_joint_names"], list) and meta["simulation_joint_names"]
    assert len(meta["simulation_joint_names"]) == model["out_dim"]
    assert all(isinstance(joint, str) for joint in meta["simulation_joint_names"])


def test_packaged_controller_drives_smooth_circles_on_the_packaged_actuator():
    """Loading also checks the hashes of the actuator model and the USD, and the observation layout."""
    from hydraulic_controller.benchmark import BenchmarkCfg, run
    from hydraulic_controller.core import DEFAULT_MODEL, NOMINAL
    from hydraulic_controller.policy import DEFAULT_CHECKPOINT, ControllerPolicy

    policy = ControllerPolicy(DEFAULT_CHECKPOINT)
    assert policy.plant.path == DEFAULT_MODEL
    rows = run(policy, NOMINAL, BenchmarkCfg(speeds_mm_s=(40.0,), places=3, seconds=6.0))
    for row in rows:
        assert row["failed"] == 0 and row["ripple_pct"] < 20
        assert row["path_max_mm"] < 10 and row["pitch_max_deg"] < 4


def test_slew_runtime_is_heading_invariant_and_stationary_at_rest():
    from actuators import HydraulicActuatorNet

    nets = [HydraulicActuatorNet(ROOT / "models/model_slew", sim_dt=0.01) for _ in range(3)]
    headings = np.array([0.0, 8 * np.pi, -7.3], dtype=np.float32)
    velocities = np.zeros(3, dtype=np.float32)
    for step in range(300):
        command = np.array([0.6 if 50 <= step < 200 else 0.0], dtype=np.float32)
        for j, net in enumerate(nets):
            velocities[j] = net.predict_velocity(headings[j : j + 1], velocities[j : j + 1], command)[0]
        np.testing.assert_array_equal(velocities, np.repeat(velocities[0], 3))
        if step < 50:
            np.testing.assert_allclose(velocities, 0.0, atol=1e-7)
        headings += 0.01 * velocities


@pytest.mark.parametrize("tool", ["bucket", "gripper"])
def test_packaged_assets_are_self_contained_with_continuous_slew(tool):
    from pxr import Usd, UsdPhysics, UsdUtils

    for suffix in ("", "_rocking"):
        path = ROOT / f"assets/excavator_{tool}{suffix}.usd"
        stage = Usd.Stage.Open(str(path))
        assert str(stage.GetDefaultPrim().GetPath()) == "/excavator"
        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(path))
        assert not unresolved
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/excavator/Joints/revolute_carriage"))
        assert joint.GetLowerLimitAttr().Get() == -np.inf
        assert joint.GetUpperLimitAttr().Get() == np.inf
        for name in ["revolute_carriage", "revolute_lift", "revolute_tilt", "revolute_tool"]:
            drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/excavator/Joints/" + name), "angular")
            gains = np.array([drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get()]) * 180 / np.pi
            expected = [600.0, 40.0] if name == "revolute_carriage" else [2400.0, 120.0]
            np.testing.assert_allclose(gains, expected, rtol=1e-6)
        if suffix:
            for name in ("revolute_carriage_roll", "revolute_carriage_pitch"):
                assert stage.GetPrimAtPath("/excavator/Joints/" + name)
