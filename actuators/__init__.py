"""Inference for learned hydraulic forward models; needs only NumPy and PyTorch, not Isaac Sim."""

from .hydraulic_actuator import MLP, HydraulicActuatorNet

__all__ = ["MLP", "HydraulicActuatorNet"]
