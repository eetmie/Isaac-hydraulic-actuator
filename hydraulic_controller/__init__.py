"""Learned-hydraulics pivot-velocity control; importing this package does not start Isaac.

Modules:

- ``core``: batched actuator-model plant, observations and the checkpoint contract.
- ``kinematics``: USD-derived planar kinematics, collision checks and the command governor.
- ``env``: RSL-RL vectorized training environment (no simulator).
- ``policy``: checkpoint loading for inference.
- ``benchmark``: held-command and trajectory evaluation.
- ``caps``: PPO with CAPS action smoothness, used by train_controller.py.
- ``trajectory``, ``draw_ui``, ``scene``: the drawing demo in Isaac Sim.
"""

from pathlib import Path

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "models/controller/model_3499.pt"
