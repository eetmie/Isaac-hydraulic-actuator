"""The robot's controller files must describe themselves correctly; the robot program replays the cases in C++."""

import hashlib
import json

import numpy as np

from export_controller import export
from hydraulic_controller.policy import DEFAULT_CHECKPOINT


def test_export_is_self_consistent(tmp_path):
    out = export(DEFAULT_CHECKPOINT, tmp_path / "controller")
    description, binary = (
        json.loads((out / "controller.json").read_text()),
        (out / "controller.bin").read_bytes(),
    )
    assert hashlib.sha256(binary).hexdigest() == description["binary_sha256"]
    assert len(binary) == 4 * description["floats"] + (description["collision_cells"] ** 3 + 7) // 8
    valves = description["arrays"]["case_valves"]
    count = int(np.prod(valves["shape"]))
    values = np.frombuffer(binary, "<f4", count, 4 * valves["offset"])
    assert np.abs(values).max() <= 1 and np.ptp(values) > 0.5
    assert "/home/" not in json.dumps(description)
