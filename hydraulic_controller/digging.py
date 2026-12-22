"""Randomized MPM soil in a box in front of one excavator, and how hard it pushes back on the joints.

Newton only simulates the soil. The arm is posed by the learned hydraulics, which know nothing about forces, so the load
of the soil slows each joint the way a valve does: at a fixed supply pressure the oil flow, and with it the joint speed,
falls with the square root of the pressure that is left.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .kinematics import ASSET, JOINT_NAMES, ExcavatorKinematics, wrap_angle

SOIL_DT = 0.02  # soil step [s]
BASE = 0.22  # height of the machine's origin above the floor of the soil box [m]
BOX = np.array([[0.32, 0.86], [-0.15, 0.15]])  # soil box in x and y [m]
DEPTH = 0.14  # mean soil depth [m]
# Joint torques [N m] at which the soil holds boom, arm and bucket still. The machine's real limits are not known:
# (34, 29, 12) made the joints slow down and stick about as often as in recorded digging, but too many scoops gave up.
HOLDING_TORQUE = (54.0, 46.0, 19.0)
HOME = (-0.5498, 1.2549, -0.7540, 0.0)  # joint angles from which scoops are solved [rad]


@dataclass
class Soil:
    """One random soil. ``firmness`` is the pressure at which it compacts: without one it jams under the bucket."""

    name: str
    color: tuple[float, float, float]
    density: float  # [kg/m^3]
    friction: float
    cohesion: float  # [Pa]
    firmness: float  # [Pa]
    lumps: int  # hard lumps, three times as firm

    KINDS = {
        # name: color, then ranges of density, friction, cohesion, firmness and lumps
        "dry sand": ((0.72, 0.62, 0.44), (1400, 1600), (0.6, 0.8), (0, 30), (4e3, 8e3), (0, 1)),
        "damp sand": ((0.45, 0.37, 0.26), (1600, 1900), (0.7, 0.9), (100, 400), (6e3, 12e3), (0, 3)),
        "loam": ((0.25, 0.20, 0.16), (1300, 1600), (0.7, 0.95), (400, 1000), (6e3, 14e3), (1, 4)),
        "gravel": ((0.50, 0.50, 0.49), (1600, 1900), (0.9, 1.1), (0, 0), (10e3, 18e3), (1, 5)),
    }

    @classmethod
    def sample(cls, rng: np.random.Generator) -> Soil:
        name = str(rng.choice(list(cls.KINDS)))
        color, *ranges, lumps = cls.KINDS[name]
        return cls(
            name, color, *(float(rng.uniform(*r)) for r in ranges), int(rng.integers(*lumps, endpoint=True))
        )


def scoop(rng: np.random.Generator, kin: ExcavatorKinematics, surface) -> tuple[np.ndarray, torch.Tensor]:
    """A random reachable scoop towards the machine: penetrate, drag, close and lift.

    The edge enters along the direction of the blade and the bucket turns steadily while dragging, as in Terenzi and
    Hutter, 'Towards Autonomous Excavation Planning' (2023). Direction of travel and blade only ever turn upwards, and
    the blade stays below the direction of travel so that the back of the bucket does not press on the soil, as in
    Yang et al., 'Optimization-Based Framework for Excavation Trajectory Generation' (2020). The ranges of angles and
    lengths are those of recorded scoops.

    Args:
        rng: Random generator.
        kin: Kinematics of the machine.
        surface: Function returning the soil height [m] at x [m], both from the machine's origin.

    Returns:
        Edge poses [N, 3] (m, m, rad) 4 mm apart, and joint angles [1, 4] at the first one.
    """
    home, step = torch.tensor([HOME], device=kin.device), 0.004
    for _ in range(300):
        x, depth, drag = rng.uniform(0.66, 0.74), rng.uniform(0.055, 0.085), rng.uniform(0.06, 0.12)
        attack, level, closed, leave = np.deg2rad(rng.uniform((48, 8, 32, 78), (60, 16, 42, 88)))
        bend, sweep = 0.04, rng.uniform(0.09, 0.12)  # radii of the turns into and out of the drag [m]
        bottom = surface(x - 0.12) - depth
        drop = surface(x) + 0.03 - bottom - bend * (1 - np.cos(attack))
        # Arc lengths at which the phases end, and what the edge and the blade do in each; angles are above level.
        ends = np.cumsum([drop / np.sin(attack), bend * attack, drag, sweep * leave, depth])
        s = np.arange(0, ends[-1], step)
        travel = np.interp(s, [ends[0], ends[1], ends[2], ends[3]], [-attack, 0.0, 0.0, leave])
        blade = np.interp(s, [ends[0], ends[2], ends[4]], [-attack, -level, closed])
        moves = step * np.column_stack((-np.cos(travel), np.sin(travel)))
        points = np.array([x, surface(x) + 0.03]) + np.vstack((np.zeros(2), np.cumsum(moves[:-1], axis=0)))
        path = np.column_stack((points, blade - np.pi))
        targets = torch.tensor(path, dtype=torch.float32, device=kin.device)
        if kin.reachable(targets, home).all():
            return path, kin.inverse(targets[:1], home)[0]
    raise RuntimeError("Found no reachable scoop")


class SoilBox:
    """The Newton scene: excavator, soil particles and the invisible box around them, standing on the ground."""

    def __init__(self, asset=ASSET, cell: float = 0.015, device: str | None = None):
        """``cell`` is the size of the soil grid [m], with two particles along each side of a cell."""
        import newton
        import warp as wp
        from newton.solvers import SolverImplicitMPM

        self.wp, self.newton = wp, newton
        self.device = wp.get_device(device)
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        at = wp.transform(wp.vec3(0.0, 0.0, BASE), wp.quat_identity())
        builder.add_usd(
            str(asset), xform=at, floating=False, enable_self_collisions=False, skip_mesh_approximation=True
        )
        bucket = [label.rsplit("/", 1)[-1] for label in builder.body_label].index("bucket")
        for shape, body in enumerate(builder.shape_body):
            if body != bucket:
                builder.shape_flags[shape] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        self._add_box(builder)
        # One regular lattice; reset() moves its particles below the surface of the next soil.
        self.side = side = cell / 2
        axes = [np.arange(lo + side / 2, hi, side) for lo, hi in (*BOX, (0.0, DEPTH + 0.06))]
        self.lattice = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        count = len(axes[0]) * len(axes[1]) * round(DEPTH / side)
        start = self.lattice[np.argsort(self.lattice[:, 2], kind="stable")[:count]]
        builder.add_particles(
            [wp.vec3(*p) for p in start.tolist()], [wp.vec3(0.0)] * count, [1.0] * count, [side / 2] * count
        )
        self.model = builder.finalize(device=self.device)
        self.model.shape_margin.fill_(side)  # the bucket shell is thinner than a cell and would leak
        config = SolverImplicitMPM.Config()
        config.voxel_size, config.max_iterations = cell, 60
        config.transfer_scheme, config.collider_basis = "pic", "Q1"
        config.collider_velocity_mode = "backward"  # the arm is posed, not simulated
        if self.device.is_cuda:
            config.max_active_cell_count = 40000  # fixed buffers, so that a step can be recorded and replayed
        self._set_material(Soil("", (0.0, 0.0, 0.0), 1600.0, 0.8, 0.0, 1e4, 0), None)
        self.solver = SolverImplicitMPM(self.model, config)
        self.solver.setup_collider(body_mass=wp.zeros_like(self.model.body_mass))
        self.collider = int(np.flatnonzero(self.solver.collider_body_index.numpy() == bucket)[0])
        labels = [label.rsplit("/", 1)[-1] for label in self.model.joint_label]
        self.dofs = self.model.joint_q_start.numpy()[[labels.index(name) for name in JOINT_NAMES]]
        self.state, self.graph = self.model.state(), None
        self.colors = wp.zeros(count, dtype=wp.vec3, device=self.device)

    def _add_box(self, builder) -> None:
        wp, wall = self.wp, 0.01
        (x0, x1), (y0, y1) = BOX
        height, middle = DEPTH + 0.04, (x0 + x1) / 2
        hidden = self.newton.ModelBuilder.ShapeConfig(is_visible=False)
        builder.add_ground_plane(cfg=hidden)
        for x, y, hx, hy in (
            (x0 - wall, 0.0, wall, y1 + 2 * wall),
            (x1 + wall, 0.0, wall, y1 + 2 * wall),
            (middle, y0 - wall, (x1 - x0) / 2, wall),
            (middle, y1 + wall, (x1 - x0) / 2, wall),
        ):
            at = wp.transform(wp.vec3(x, y, height / 2), wp.quat_identity())
            builder.add_shape_box(-1, xform=at, hx=hx, hy=hy, hz=height / 2, cfg=hidden)

    def _set_material(self, soil: Soil, hard: np.ndarray | None) -> None:
        material = self.model.mpm
        firmness = np.full(self.model.particle_count, soil.firmness, dtype=np.float32)
        if hard is not None:
            firmness[hard] *= 3
        material.yield_pressure.assign(firmness)
        material.friction.fill_(soil.friction)
        material.yield_stress.fill_(soil.cohesion)
        material.tensile_yield_ratio.fill_(0.2 if soil.cohesion else 0.0)
        material.young_modulus.fill_(1e15)
        material.poisson_ratio.fill_(0.3)
        self.model.particle_mass.fill_(soil.density * self.side**3)

    def reset(self, rng: np.random.Generator, soil: Soil):
        """Fill the box with ``soil`` under a new random surface; returns that surface as in :func:`scoop`."""
        waves = [
            (rng.uniform(-1, 1), rng.uniform(4, 16), rng.uniform(-8, 8), rng.uniform(0, 6.3))
            for _ in range(5)
        ]

        def bumps(x, y):
            return 0.010 * sum(size * np.sin(kx * x + ky * y + phase) for size, kx, ky, phase in waves)

        count = self.model.particle_count
        above = self.lattice[:, 2] - bumps(self.lattice[:, 0], self.lattice[:, 1])
        level = np.partition(above, count - 1)[count - 1]  # always the same amount of soil
        points = self.lattice[np.argpartition(above, count - 1)[:count]]
        hard = np.zeros(count, dtype=bool)
        for _ in range(soil.lumps):
            center = (rng.uniform(0.42, 0.72), rng.uniform(-0.05, 0.05), rng.uniform(0.05, DEPTH))
            hard |= np.linalg.norm(points - center, axis=1) < rng.uniform(0.02, 0.04)
        points = points + rng.uniform(-0.2, 0.2, points.shape) * self.side
        self._set_material(soil, hard)
        shade = np.where(hard, 0.55, 1.0)[:, None] * rng.normal(1.0, 0.07, (count, 1))
        self.colors.assign((np.array(soil.color) * shade).clip(0, 1).astype(np.float32))
        self.state.particle_q.assign(points.astype(np.float32))
        self.state.particle_qd.zero_()
        self.solver.notify_model_changed(self.newton.ModelFlags.MODEL_PROPERTIES)
        return lambda x: level + bumps(np.asarray(x), 0.0) - BASE

    def start(self, q: torch.Tensor) -> None:
        """Begin with the arm at joint angles ``q`` [4]; needed after every reset."""
        self._pose(q)
        self.solver.reset(self.state)
        self._advance()  # the solver sets itself up in its first step, which must not be recorded
        if self.device.is_cuda:
            with self.wp.ScopedCapture(self.device) as capture:
                self._advance()
            self.graph = capture.graph

    def _pose(self, q: torch.Tensor) -> None:
        joints = self.state.joint_q.numpy()
        joints[self.dofs] = q.cpu().numpy()
        self.state.joint_q.assign(joints)
        self.newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

    def step(self, q: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Move the arm to ``q`` [4] within ``SOIL_DT`` and advance the soil.

        Returns:
            Force of the soil on the bucket in x and z [N], and its torque [N m] about +y through the machine's origin.
        """
        self._pose(q)
        if self.graph is None:
            self._advance()
        else:
            self.wp.capture_launch(self.graph)
        impulse, at, collider = (
            self.wp.to_torch(a) for a in self.solver.collect_collider_impulses(self.state)
        )
        force = torch.where((collider == self.collider)[:, None], impulse, 0.0) / SOIL_DT
        torque = (at[:, 2] - BASE) * force[:, 0] - at[:, 0] * force[:, 2]
        x, _, z, turn = torch.cat((force.sum(0), torque.sum()[None])).tolist()
        return np.array([x, z]), np.array(turn)

    def _advance(self) -> None:
        self.solver.step(self.state, self.state, None, None, SOIL_DT)
        self.solver.project_outside(self.state, self.state, SOIL_DT)


class Load:
    """Share of its free speed that each joint keeps under the load of the soil."""

    def __init__(self, kin: ExcavatorKinematics, holding=HOLDING_TORQUE):
        self.kin, self.holding = kin, torch.tensor(holding, device=kin.device)
        self.torque = torch.zeros(3, device=kin.device)

    def __call__(self, q: torch.Tensor, v: torch.Tensor, force: np.ndarray, turn: float) -> torch.Tensor:
        """Speed shares [1, 3] for joint angles and free speeds [1, 4] and the soil force from :meth:`SoilBox.step`."""
        joints = self.kin._joints(q)[1][0, 1:4]
        x, z = force.tolist()
        torque = float(turn) - joints[:, 1] * x + joints[:, 0] * z
        self.torque = self.torque + 0.3 * (torque - self.torque)
        against = (-self.torque * v[0, :3].sign()).clamp_min(
            0
        )  # soil that pushes along does not speed a joint up
        return (1 - against / self.holding).clamp_min(0).sqrt()[None]


def path_error(path: np.ndarray, pose: np.ndarray, progress: float) -> tuple[float, float]:
    """Distance [m] of an edge pose from the nearest part of a path around arc length ``progress`` [m], and the angle
    [rad] by which it is off there."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    near = np.flatnonzero(np.abs(arc - progress) < 0.06)
    fine = np.linspace(arc[near[0]], arc[near[-1]], 200)
    x, z, angle = (np.interp(fine, arc, column) for column in path.T)
    distance = np.hypot(x - pose[0], z - pose[1])
    i = int(distance.argmin())
    return float(distance[i]), float(wrap_angle(torch.tensor(angle[i] - pose[2])))
