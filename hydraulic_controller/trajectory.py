"""Drawn strokes: smoothing, reach validation and the moving reference which follows them."""

from __future__ import annotations

import copy

import numpy as np
import torch

from .kinematics import ACCELERATION


def simplify_stroke(points: np.ndarray, tolerance: float = 0.0005) -> np.ndarray:
    """Drop stroke points [m] that lie within ``tolerance`` of the remaining polyline (Douglas-Peucker)."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Stroke must contain finite XZ points in meters")
    if len(points) < 2:
        return points.copy()
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
    keep, pending = {0, len(points) - 1}, [(0, len(points) - 1)]
    while pending:
        a, b = pending.pop()
        if b <= a + 1:
            continue
        inner, delta = points[a + 1 : b] - points[a], points[b] - points[a]
        t = np.clip(inner @ delta / max(delta @ delta, 1e-12), 0, 1)
        distance = np.linalg.norm(inner - t[:, None] * delta, axis=1)
        if distance.max() > tolerance:
            index = a + 1 + int(np.argmax(distance))
            keep.add(index)
            pending += [(a, index), (index, b)]
    return points[sorted(keep)]


def resample(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points at equal arc-length steps of at most ``spacing`` [m], including both ends."""
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    arc = np.linspace(0.0, distance[-1], max(1, int(np.ceil(distance[-1] / spacing))) + 1)
    return np.column_stack([np.interp(arc, distance, points[:, axis]) for axis in range(2)])


def smooth_stroke(points: np.ndarray, radius: float = 0.004) -> np.ndarray:
    """Remove mouse jitter with a triangular filter along the stroke [m] while keeping its end points."""
    points = simplify_stroke(points, tolerance=0.0)
    if len(points) < 3:
        return points
    sampled = resample(points, 0.001)
    half = min(round(radius / 0.001), (len(sampled) - 1) // 2)
    if half < 1:
        return simplify_stroke(points)
    weights = np.r_[np.arange(1, half + 2), np.arange(half, 0, -1)].astype(float)
    padded = np.pad(sampled, ((half, half), (0, 0)), mode="edge")
    smooth = np.column_stack([np.convolve(padded[:, i], weights / weights.sum(), "valid") for i in range(2)])
    smooth[0], smooth[-1] = points[0], points[-1]
    return simplify_stroke(smooth)


class StrokeUnreachableError(ValueError):
    """The approach or the stroke leaves what the arm can reach at the held bucket angle."""

    def __init__(self, message: str, points: np.ndarray):
        super().__init__(message)
        self.points = points  # unreachable samples [m], shape [N, 2]


def validate_stroke(kin, q: torch.Tensor, points: np.ndarray, box: np.ndarray, angle: float) -> np.ndarray:
    """Smooth a stroke [N, 2] m and check it, and the straight approach from ``q`` [1, 4], at a held bucket angle."""
    path = smooth_stroke(points)
    if not len(path):
        raise ValueError("Draw at least one point")
    if ((path < box[[0, 2]]) | (path > box[[1, 3]])).any():
        raise ValueError("Drawing extends outside the drawing box")
    start = kin.pose_jacobian(q[:1])[0][0, :2].cpu().numpy()
    approach = resample(np.vstack((start, path[:1])), 0.002)
    samples = np.vstack((approach, resample(path, 0.002)))
    targets = torch.as_tensor(
        np.column_stack((samples, np.full(len(samples), angle))), dtype=q.dtype, device=q.device
    )
    bad = ~kin.reachable(targets, q).cpu().numpy()
    if bad.any():
        on_stroke = bad[len(approach) :]
        x, z = 1000 * (samples[len(approach) :][on_stroke] if on_stroke.any() else samples[bad])[0]
        what = "Out of reach" if on_stroke.any() else "The straight move to the stroke start is out of reach"
        raise StrokeUnreachableError(f"{what} near X {x:.0f} mm, Z {z:.0f} mm", samples[bad])
    return path


class DrawingSession:
    """A reference which holds, approaches a stroke in a straight line and follows it at cruise speed.

    The reference accelerates and brakes at ``ACCELERATION``. It runs on time alone, unless ``patience`` [m] is given:
    then it waits for an arm that is further behind than that.
    """

    def __init__(self, pose: np.ndarray, speed: float, patience: float = np.inf):
        self.speed, self.angle, self.patience = speed, float(pose[2]), patience
        self.cancel(pose[:2])

    def cancel(self, position: np.ndarray) -> None:
        """Hold ``position`` [m]."""
        self.points, self.distance = np.array([[*position, self.angle]] * 2, dtype=float), np.zeros(2)
        self.progress = self.rate = self.approach = 0.0

    def submit(self, path: np.ndarray, position: np.ndarray) -> None:
        """Follow ``path`` [N, 2] m after a straight approach from ``position``; a third column turns the bucket [rad]."""
        path = np.asarray(path, dtype=float)
        if path.shape[1] == 2:
            path = np.column_stack((path, np.full(len(path), self.angle)))
        self.points = np.vstack(([*position, path[0, 2]], path))
        steps = np.diff(self.points[:, :2], axis=0)
        self.distance = np.r_[0.0, np.cumsum(np.linalg.norm(steps, axis=1))]
        self.progress = self.rate = 0.0
        self.approach = float(self.distance[1])

    @property
    def phase(self) -> str:
        if self.progress >= self.distance[-1]:
            return "hold"
        return "approach" if self.progress < self.approach else "drawing"

    @property
    def pose(self) -> np.ndarray:
        """Reference tip position and bucket angle [m, m, rad]."""
        return np.array([np.interp(self.progress, self.distance, column) for column in self.points.T])

    @property
    def reference(self) -> np.ndarray:
        """Reference tip position [m]."""
        return self.pose[:2]

    def advance(self, dt: float) -> np.ndarray:
        """Move the reference on by ``dt`` and return its mean twist [m/s, m/s, rad/s]."""
        left, before = self.distance[-1] - self.progress, self.pose
        brake = np.sqrt(2 * ACCELERATION * left)
        change = ACCELERATION * dt
        self.rate = min(
            max(self.speed, self.rate - change), self.rate + change, max(brake, change), left / dt
        )
        self.progress += self.rate * dt
        if self.distance[-1] - self.progress < 1e-9:
            self.progress, self.rate = self.distance[-1], 0.0
        return (self.pose - before) / dt

    def request(self, pose: np.ndarray, dt: float, lookahead_s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference tip twist [3] for the next ``dt``, how far ``pose`` is behind the reference [3], and how the
        twist changes until each lookahead time [L, 3]."""
        gap = self.pose - pose
        gap[2] = np.arctan2(np.sin(gap[2]), np.cos(gap[2]))
        if np.linalg.norm(gap[:2]) > self.patience:
            self.rate = 0.0
            return np.zeros(3), gap, np.zeros((len(lookahead_s), 3))
        velocity = self.advance(dt)
        future, ahead, elapsed = copy.copy(self), [], 0.0
        for time in lookahead_s:
            while elapsed < time - 1e-9:
                later = future.advance(dt)
                elapsed += dt
            ahead.append(later - velocity)
        return velocity, gap, np.array(ahead)
