"""Planar excavator kinematics read from the USD, a self-collision table and the command governor."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

JOINT_NAMES = ["revolute_lift", "revolute_tilt", "revolute_tool", "revolute_carriage_pitch"]
ASSET = Path(__file__).resolve().parents[1] / "assets/excavator_bucket_rocking.usd"
CHAIN = ["revolute_carriage", "revolute_carriage_roll", "revolute_carriage_pitch"]
CHAIN += ["revolute_lift", "revolute_tilt", "revolute_tool", "fix_tool"]
# Encloses the home tip and most of what is reachable at the home bucket angle [m]: x_min, x_max, z_min, z_max.
DRAWING_BOX = np.array([0.32, 0.72, -0.30, 0.20])
# Carriage pitch [rad] at which a drawable pose must also be solvable, since the carriage rocks passively.
ROCKING = (-0.052, 0.0, 0.052)
JOINT_MARGIN = 0.06
ACCELERATION = 0.25  # of references [m/s^2], in training, benchmark and drawing alike


def wrap_angle(value: torch.Tensor) -> torch.Tensor:
    """Wrap angles [rad] to [-pi, pi]."""
    return torch.atan2(value.sin(), value.cos())


def rotate(angle: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate X/Z vectors [..., 2] about +Y by ``angle`` [...]."""
    c, s = angle.cos(), angle.sin()
    x, z = vector[..., 0], vector[..., 1]
    return torch.stack((c * x + s * z, c * z - s * x), dim=-1)


class ExcavatorKinematics:
    """Batched forward kinematics of boom, arm, bucket and passive carriage pitch in the X/Z plane.

    All four joints turn about parallel Y axes, so each link is one planar vector turned by a running angle sum.
    """

    def __init__(self, asset: str | Path = ASSET, device: str = "cpu", cache: str | Path | None = None):
        self.path, self.device = Path(asset).resolve(), device
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        joints, tip, blade, limits, bodies = _read_usd(self.path)
        # Vectors from each joint to the next one (and to the tip) with all joints at zero.
        self.base = torch.tensor(joints[0], dtype=torch.float32, device=device)
        self.links = torch.tensor(
            np.diff(np.vstack((joints, tip)), axis=0), dtype=torch.float32, device=device
        )
        self.angle0 = float(np.arctan2(-blade[1], blade[0]))
        self.limits = torch.tensor(limits, dtype=torch.float32, device=device)
        # Collider silhouettes relative to the joint which carries them; joint -1 is the fixed lower carriage.
        self.bodies = [
            (name, joint, torch.tensor(hull, dtype=torch.float32, device=device))
            for name, joint, hull in bodies
        ]
        self._grid = self._collision_grid(Path(cache) if cache else self.path.parents[1] / "runs/cache")

    def _joints(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Running angles [N, 4] and positions [N, 5, 2] of pitch, boom, arm and bucket joint, then the tip."""
        angles = torch.stack((q[:, 3], q[:, 0], q[:, 1], q[:, 2]), dim=1).cumsum(1)
        steps = rotate(angles, self.links)
        points = torch.cat((self.base.expand(len(q), 1, 2), self.base + steps.cumsum(1)), dim=1)
        return angles, points

    def pose_jacobian(self, q: torch.Tensor, point: str = "tip") -> tuple[torch.Tensor, torch.Tensor]:
        """Pose [m, m, rad] of the bucket ``tip`` or its ``pivot`` joint, and its Jacobian [N, 3, 4] in ``q`` order."""
        angles, points = self._joints(q)
        target = points[:, 4 if point == "tip" else 3]
        pose = torch.cat((target, wrap_angle(angles[:, 3:] + self.angle0)), dim=1)
        lever = target[:, None] - points[:, (1, 2, 3, 0)]
        jacobian = torch.stack((lever[..., 1], -lever[..., 0], torch.ones_like(lever[..., 0])), dim=1)
        return pose, jacobian

    def twist(
        self, q: torch.Tensor, v: torch.Tensor, point: str = "tip"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose and its twist [m/s, m/s, rad/s] from the three valves' joints; carriage rocking is not actuated."""
        pose, jacobian = self.pose_jacobian(q, point)
        return pose, (jacobian[:, :, :3] * v[:, None, :3]).sum(-1)

    def tip_to_pivot(self, q: torch.Tensor, twist: torch.Tensor, sign: float = -1.0) -> torch.Tensor:
        """Express a tip twist at the bucket pivot, where rotating the bucket causes no linear motion."""
        offset = rotate(q.sum(1), self.links[3])
        linear = twist[:, :2] + sign * twist[:, 2:] * torch.stack((offset[:, 1], -offset[:, 0]), dim=1)
        return torch.cat((linear, twist[:, 2:]), dim=1)

    # ---- Collision and reach ------------------------------------------------------------------------------------

    def _collision_grid(self, cache: Path, resolution: int = 96) -> torch.Tensor:
        """Boom x arm x bucket table of self-collision at any rocking angle, dilated by one cell; cached on disk."""
        path = cache / f"collision_{self.sha256[:16]}_{resolution}.pt"
        if path.is_file():
            return torch.load(path, map_location=self.device, weights_only=True)
        if self.device == "cpu" and torch.cuda.is_available():  # seconds instead of minutes
            return ExcavatorKinematics(self.path, "cuda", cache)._grid.cpu()
        axes = [torch.linspace(lo, hi, resolution, device=self.device) for lo, hi in self.limits[:3].tolist()]
        mesh = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        hit = torch.zeros(len(mesh), dtype=torch.bool, device=self.device)
        for pitch in (-0.03, 0.0, 0.03):
            for i in range(0, len(mesh), 65536):
                q = torch.nn.functional.pad(mesh[i : i + 65536], (0, 1), value=pitch)
                hit[i : i + 65536] |= self._silhouettes_overlap(q)
        grid = hit.reshape(1, 1, *[resolution] * 3).float()
        grid = torch.nn.functional.max_pool3d(grid, 3, stride=1, padding=1)[0, 0] > 0.5
        cache.mkdir(parents=True, exist_ok=True)
        torch.save(grid.cpu(), path)
        return grid

    def _silhouettes_overlap(self, q: torch.Tensor) -> torch.Tensor:
        """Separating-axis test between the convex silhouettes of all bodies that are not neighbours."""
        angles, points = self._joints(q)
        placed = []
        for name, joint, hull in self.bodies:
            if joint < 0:
                placed.append((name, hull.expand(len(q), -1, -1)))
            else:
                placed.append((name, points[:, joint, None] + rotate(angles[:, joint, None], hull)))
        hit = torch.zeros(len(q), dtype=torch.bool, device=q.device)
        for i, (name_a, a) in enumerate(placed):
            for name_b, b in placed[i + 1 :]:
                if frozenset((name_a, name_b)) in _NEIGHBOURS:
                    continue
                edges = torch.cat((a.roll(1, 1) - a, b.roll(1, 1) - b), dim=1)
                axes = torch.stack((-edges[..., 1], edges[..., 0]), dim=-1)
                axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                pa, pb = a @ axes.transpose(1, 2), b @ axes.transpose(1, 2)
                apart = (pa.amax(1) <= pb.amin(1) + 0.001) | (pb.amax(1) <= pa.amin(1) + 0.001)
                hit |= ~apart.any(dim=1)
        return hit

    def colliding(self, q: torch.Tensor) -> torch.Tensor:
        """Conservatively flag self-collision at angles q [..., >=3]."""
        lo, hi = self.limits[:3, 0], self.limits[:3, 1]
        last = self._grid.shape[0] - 1
        i = ((q[..., :3] - lo) / (hi - lo) * last).round().long().clamp(0, last)
        return self._grid[i[..., 0], i[..., 1], i[..., 2]]

    def valid(self, q: torch.Tensor, margin: float = JOINT_MARGIN) -> torch.Tensor:
        """Whether the arm joints of q [..., >=3] are ``margin`` [rad] inside their limits and collision-free."""
        arm = q[..., :3]
        inside = (arm >= self.limits[:3, 0] + margin) & (arm <= self.limits[:3, 1] - margin)
        return inside.all(-1) & ~self.colliding(q)

    def sample_poses(self, count: int, margin: float = 0.1, generator: torch.Generator | None = None):
        """Random valid poses [count, 4] with the carriage level."""
        lo, hi = self.limits[:3, 0] + margin, self.limits[:3, 1] - margin
        device = generator.device if generator else self.device
        u = torch.rand(8 * count + 1024, 3, generator=generator, device=device).to(self.device)
        q = torch.nn.functional.pad(lo + (hi - lo) * u, (0, 1))
        q = q[self.valid(q, margin)]
        if len(q) < count:
            raise RuntimeError("Too few valid poses in this asset")
        return q[:count]

    def inverse(self, targets: torch.Tensor, seed: torch.Tensor, iterations: int = 35):
        """Joint angles for tip poses [N, 3] (m, m, rad) at the seed's carriage pitch, and which ones were reached."""
        q = seed.expand(len(targets), 4).clone()
        weights = q.new_tensor([1.0, 1.0, 0.2])
        eye = 1e-6 * torch.eye(3, device=q.device)
        for _ in range(iterations):
            pose, jacobian = self.pose_jacobian(q)
            error = torch.cat((targets[:, :2] - pose[:, :2], wrap_angle(targets[:, 2:] - pose[:, 2:])), dim=1)
            j = jacobian[:, :, :3] * weights[:, None]
            step = torch.linalg.solve(j.mT @ j + eye, j.mT @ (error * weights)[:, :, None]).squeeze(-1)
            q[:, :3] = (q[:, :3] + step.clamp(-0.2, 0.2)).clamp(self.limits[:3, 0], self.limits[:3, 1])
        pose, _ = self.pose_jacobian(q)
        reached = (pose[:, :2] - targets[:, :2]).norm(dim=1) < 0.0005
        reached &= wrap_angle(pose[:, 2] - targets[:, 2]).abs() < 0.005
        return q, reached & self.valid(q)

    def reachable(self, targets: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Flag tip poses [N, 3] solvable from ``q`` [1, 4] at every rocking angle."""
        ok = torch.ones(len(targets), dtype=torch.bool, device=targets.device)
        for pitch in ROCKING:
            seed = q[:1].clone()
            seed[:, 3] = pitch
            ok &= self.inverse(targets, seed)[1]
        return ok

    def reachable_cells(
        self, q: torch.Tensor, box: np.ndarray, angle: float, spacing: float = 0.005
    ) -> np.ndarray:
        """Flag the cells tiling ``box`` whose centers are reachable at a held bucket angle, shape [x, z]."""
        counts = [max(1, round((box[i + 1] - box[i]) / spacing)) for i in (0, 2)]
        x = box[0] + (np.arange(counts[0]) + 0.5) * (box[1] - box[0]) / counts[0]
        z = box[2] + (np.arange(counts[1]) + 0.5) * (box[3] - box[2]) / counts[1]
        xx, zz = np.meshgrid(x, z, indexing="ij")
        targets = np.column_stack((xx.ravel(), zz.ravel(), np.full(xx.size, angle)))
        targets = torch.as_tensor(targets, dtype=q.dtype, device=q.device)
        return self.reachable(targets, q).reshape(counts).cpu().numpy()


class CommandGovernor:
    """Fit requested pivot twists to what the arm can do: joint speeds, joint limits and self-collision.

    The whole twist is scaled down until no joint exceeds ``margin`` of its full-valve speed ``joint_speeds``
    [rad/s] (shape [3, 2]: retract, extend), so its direction is preserved.
    """

    LOOKAHEAD_S = 0.8  # joint limits and collisions are checked this far ahead
    STEPS = 16  # resolution of the collision back-off

    def __init__(self, kinematics: ExcavatorKinematics, joint_speeds: torch.Tensor, margin: float = 0.8):
        self.kin, self.margin = kinematics, margin
        self.joint_speeds = joint_speeds.to(kinematics.device)
        self.scales = torch.linspace(1, 0, self.STEPS + 1, device=kinematics.device)

    def __call__(self, q: torch.Tensor, v: torch.Tensor, requested: torch.Tensor):
        """Return admitted twists [m/s, m/s, rad/s] and the fraction of each request that was removed."""
        _, jacobian = self.kin.pose_jacobian(q, "pivot")
        rates = pivot_joint_rates(jacobian, requested)
        allowed = torch.where(rates < 0, self.joint_speeds[:, 0], self.joint_speeds[:, 1]) * self.margin
        rates = rates * (allowed / rates.abs().clamp_min(1e-9)).amin(1, keepdim=True).clamp_max(1)
        soon = q[:, :3] + 0.25 * v[:, :3]
        limits = self.kin.limits[:3]
        low = ((limits[:, 0] + JOINT_MARGIN - soon) / self.LOOKAHEAD_S).clamp_max(0)
        high = ((limits[:, 1] - JOINT_MARGIN - soon) / self.LOOKAHEAD_S).clamp_min(0)
        rates = torch.maximum(torch.minimum(rates, high), low)
        # Largest scale whose configuration LOOKAHEAD_S from now is free of collisions.
        ahead = q[:, None, :3] + self.LOOKAHEAD_S * self.scales[:, None] * rates[:, None]
        free = ~self.kin.colliding(ahead)
        free[:, -1] = True
        admitted = (jacobian[:, :, :3] * (rates * self.scales[free.int().argmax(1), None])[:, None]).sum(-1)
        removed = (admitted - requested)[:, :2].norm(dim=1) / requested[:, :2].norm(dim=1).clamp_min(0.005)
        return admitted, removed.clamp_max(1)


def pivot_joint_rates(jacobian: torch.Tensor, twist: torch.Tensor) -> torch.Tensor:
    """Damped joint rates [rad/s] for pivot twists; at the pivot the bucket joint only turns the bucket."""
    a, b, c, d = jacobian[:, 0, 0], jacobian[:, 0, 1], jacobian[:, 1, 0], jacobian[:, 1, 1]
    det = a * d - b * c
    inverse = det / (det.square() + 1e-6)  # finite where boom and arm are in line
    boom = inverse * (d * twist[:, 0] - b * twist[:, 1])
    arm = inverse * (a * twist[:, 1] - c * twist[:, 0])
    return torch.stack((boom, arm, twist[:, 2] - boom - arm), dim=1)


_NEIGHBOURS = {
    frozenset(pair)
    for pair in (
        ("lower_carriage", "upper_carriage"),
        ("upper_carriage", "lift_boom"),
        ("lift_boom", "tilt_boom"),
        ("tilt_boom", "tool_body"),
        ("tool_body", "bucket"),
        ("tilt_boom", "bucket"),
    )
}


def _read_usd(path: Path):
    """Zero-pose joint positions, tip, blade direction, joint limits and collider silhouettes in the X/Z plane."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(str(path))
    if not stage or UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("Expected a meter-scaled, Z-up excavator USD")

    def frame(joint, side):
        rotation, position = (joint.GetAttribute(f"physics:local{key}{side}").Get() for key in ("Rot", "Pos"))
        row = Gf.Matrix4d().SetRotate(Gf.Quatd(rotation)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(position))
        return np.array(row).T

    transform = np.eye(4)
    positions, limits, placed = {}, {}, [("/excavator/lower_carriage", -1, transform)]
    carrier = -1
    for name in CHAIN:
        joint = stage.GetPrimAtPath("/excavator/Joints/" + name)
        at = transform @ frame(joint, 0)
        if name in JOINT_NAMES:
            if joint.GetAttribute("physics:axis").Get() != "Y" or not np.allclose(
                at[:3, 1], (0, 1, 0), atol=1e-5
            ):
                raise ValueError("The planar model needs arm and carriage-pitch joints about +Y")
            positions[name] = at[[0, 2], 3]
            limits[name] = [
                np.deg2rad(joint.GetAttribute(f"physics:{k}Limit").Get()) for k in ("lower", "upper")
            ]
            carrier += 1
        transform = at @ np.linalg.inv(frame(joint, 1))
        placed.append((str(UsdPhysics.Joint(joint).GetBody1Rel().GetTargets()[0]), carrier, transform))
    joints = np.array([positions[name] for name in (JOINT_NAMES[3], *JOINT_NAMES[:3])])
    local_tip = np.array(
        UsdGeom.Xformable(stage.GetPrimAtPath("/excavator/bucket/ee_tip")).GetLocalTransformation()
    )
    tip = (transform @ local_tip.T)[[0, 2], 3]

    bodies = []
    cache = UsdGeom.XformCache()
    for body, joint, world in placed:
        prim = stage.GetPrimAtPath(body)
        inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
        points = []
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
                local = np.array(cache.GetLocalToWorldTransform(child) * inverse)
                points.append(
                    np.array(UsdGeom.Mesh(child).GetPointsAttr().Get()) @ local[:3, :3] + local[3, :3]
                )
        if points:
            flat = (np.concatenate(points) @ world[:3, :3].T + world[:3, 3])[:, [0, 2]]
            origin = joints[joint] if joint >= 0 else 0.0
            bodies.append((body.rsplit("/", 1)[-1], joint, flat[ConvexHull(flat).vertices] - origin))
    return joints, tip, transform[[0, 2], 1], np.array([limits[name] for name in JOINT_NAMES]), bodies
