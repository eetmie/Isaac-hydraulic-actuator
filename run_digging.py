"""Scoop random soil with the learned valve controller, over and over, and plot how well the bucket keeps its path.

From the Isaac Lab root::

    uv run python scripts/Isaac-hydraulic-actuator/run_digging.py
    uv run python scripts/Isaac-hydraulic-actuator/run_digging.py --headless --scoops 20

A light Newton scene, Isaac Sim is not needed. The soil slows the joints down, the controller has never seen it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from hydraulic_controller.core import DT
from hydraulic_controller.digging import BOX, SOIL_DT, Load, Soil, SoilBox, path_error, scoop
from hydraulic_controller.policy import DEFAULT_CHECKPOINT, ControllerPolicy, JointPID
from hydraulic_controller.trajectory import DrawingSession

PATIENCE = 0.025  # the target waits while the bucket is further behind than this [m]
REST = 0.8  # pause at the end of a scoop [s]
GIVE_UP = 4.0  # a scoop ends when its target has waited this long [s]
REQUESTED, ACTUAL, GROUND = (0.224, 0.529, 0.898, 1.0), (0.851, 0.349, 0.149, 1.0), (0.62, 0.50, 0.34, 1.0)
BUCKET = (0.2, 0.7, 0.4, 1.0)


class Digging:
    """Scoops one after another, each with its own soil, surface and path. The same ``seed`` repeats them."""

    def __init__(self, controller, box: SoilBox, speed: float, seed: int):
        self.controller, self.box, self.speed, self.seed = controller, box, speed, seed
        self.kin, self.plant = controller.kin, controller.plant
        self.count, self.results = 0, []
        self.reset()

    def reset(self) -> None:
        rng = np.random.default_rng([self.seed, self.count])
        self.count += 1
        self.soil = Soil.sample(rng)
        self.surface = self.box.reset(rng, self.soil)
        self.path, q = scoop(rng, self.kin, self.surface)
        self.s, self.load = self.plant.reset(q), Load(self.kin)
        if isinstance(self.controller, JointPID):
            self.controller.integral, self.q_ref = 0.0, q
        self.kept, self.force = torch.ones(1, 3, device=self.kin.device), 0.0
        self.box.start(q[0])
        self.session = DrawingSession(self.path[0], self.speed, PATIENCE)
        self.session.submit(self.path, self.path[0, :2])
        self.step, self.rest, self.waited = 0, 0.0, 0.0
        self.trace = []  # time, edge x and z, path error, angle error, joint speed shares
        self.commands = []  # valve commands of boom, arm and bucket at the times of the trace

    @property
    def done(self) -> bool:
        return self.rest > REST or self.waited > GIVE_UP

    def tick(self) -> None:
        """Advance 0.01 s."""
        if self.step % self.controller.decimation == 0:
            self.valves = self._control()
        self.s = self.plant.tick(self.s, self.valves, self.kept)
        self.step += 1
        if self.step % round(SOIL_DT / DT) == 0:
            force, turn = self.box.step(self.s["q"][0])
            self.force = float(np.linalg.norm(force))
            self.kept = self.load(self.s["q"], self.s["v_model"], force, turn)
        if self.step % 5 == 0:
            pose = self.kin.pose_jacobian(self.s["q"])[0][0].cpu().numpy()
            error, turned = path_error(self.path, pose, self.session.progress)
            self.trace.append((self.step * DT, *pose[:2], error, turned, *self.kept[0].tolist()))
            self.commands.append(self.valves[0].tolist())
        if self.session.phase == "hold":
            self.rest += DT
        else:
            self.waited = 0.0 if self.session.rate else self.waited + DT

    def _control(self) -> torch.Tensor:
        period = self.controller.decimation * DT
        measured = self.kin.pose_jacobian(self.plant.measure(self.s)[0])[0][0].cpu().numpy()
        motion = self.session.request(measured, period, self.controller.lookahead_s)
        reference, gap, ahead = (
            torch.tensor(x[None], dtype=torch.float32, device=self.kin.device) for x in motion
        )
        if isinstance(self.controller, JointPID):
            target = torch.tensor(self.session.pose[None], dtype=torch.float32, device=self.kin.device)
            self.q_ref = self.kin.inverse(target, self.q_ref, 3)[0]
            return self.controller(self.s, reference, gap, ahead, q_ref=self.q_ref[:, :3])
        return self.controller(self.s, reference, gap, ahead)

    def finish(self) -> dict:
        """Numbers of the current scoop, which is also added to ``results``."""
        trace = np.array(self.trace)
        loaded = trace[:, 5:].min(1) < 0.95
        result = {
            "soil": self.soil.name,
            "error_mm": 1000 * trace[:, 3].mean(),
            "max_error_mm": 1000 * trace[:, 3].max(),
            "angle_error_deg": np.rad2deg(np.abs(trace[:, 4]).mean()),
            "seconds": trace[-1, 0],
            "slowed": loaded.mean(),
            "kept": trace[loaded, 5:].mean(0) if loaded.any() else np.ones(3),
            "stuck": (trace[:, 5:].min(1) < 0.2).mean(),
            "finished": self.session.phase == "hold",
        }
        self.results.append(result)
        return result


class Window:
    """Newton's viewer with the scoop path, live graphs of the error and the soil force, and the soil at hand."""

    HISTORY_S = 15.0  # length of the live graphs
    LOG_S = 0.05

    def __init__(self, digging: Digging, headless: bool = False):
        import warp as wp
        from imgui_bundle import implot
        from newton.viewer import ViewerGL

        self.digging, self.implot, self.skip = digging, implot, False
        self.cut = False  # hide the near half of the soil
        self.pace = 1.0  # simulated over real time
        history = round(self.HISTORY_S / self.LOG_S)
        self.viewer = ViewerGL(width=1600, height=900, headless=headless, plot_history_size=history)
        self.viewer.set_model(digging.box.model)
        self.viewer.show_particles = False  # drawn below, in the color of the soil
        self.viewer.set_camera(wp.vec3(0.52, 1.50, 0.82), -21.0, -103.0)
        self.viewer.camera.fov = 45.0
        implot.create_context()
        if not headless:
            self.viewer.ui.io.set_ini_filename("")  # no imgui.ini wherever this is started
        self.viewer.register_ui_callback(self._path_plot, position="free")
        self.viewer.register_ui_callback(self._command_plot, position="free")
        self.viewer.register_ui_callback(self._side_panel, position="side")
        self.viewer.set_reset_callback(self._skip)

    def _skip(self) -> None:
        self.skip = True

    def draw(self) -> None:
        digging, viewer = self.digging, self.viewer
        viewer.begin_frame(digging.step * DT)
        viewer.log_state(digging.box.state)
        points, radii = digging.box.state.particle_q, digging.box.model.particle_radius
        if self.cut:  # shrink the half towards the camera to nothing
            wp = digging.box.wp
            near = wp.to_torch(points)[:, 1] > 0
            radii = wp.from_torch(wp.to_torch(radii).masked_fill(near, 0.0))
        viewer.log_points("/soil", points, radii, digging.box.colors)
        if digging.trace and digging.step % round(self.LOG_S / DT) < round(SOIL_DT / DT):
            new = len(digging.trace) == 1
            viewer.log_scalar("path error [mm]", 1000 * digging.trace[-1][3], clear=new)
            viewer.log_scalar("soil force on the bucket [N]", digging.force, clear=new)
            viewer.log_scalar("real-time factor", self.pace)
        viewer.end_frame()

    def _path_plot(self, imgui) -> None:
        implot, digging, scale = self.implot, self.digging, self.viewer.ui.dpi_scale
        width = 400 * scale  # like the graphs below it
        corner = imgui.ImVec2(imgui.get_io().display_size.x - width - 10 * scale, 10 * scale)
        imgui.set_next_window_pos(corner, imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(width, 250 * scale), imgui.Cond_.first_use_ever)
        if imgui.begin("Scoop path")[0] and implot.begin_plot(
            "##path", imgui.ImVec2(-1, -1), implot.Flags_.equal | implot.Flags_.no_legend
        ):
            # Mirrored, to match the camera: the machine is on the right.
            implot.setup_axes("x [mm]", "z [mm]", implot.AxisFlags_.invert)
            implot.setup_axes_limits(*(1000 * BOX[0]), -200, 80, implot.Cond_.once)
            x = np.linspace(*BOX[0], 80)
            self._line("soil at the start", 1000 * x, 1000 * digging.surface(x), GROUND, 1.5)
            self._line("requested", *(1000 * digging.path[:, :2].T), REQUESTED, 2.0)
            if digging.trace:
                self._line("actual", *(1000 * np.array(digging.trace)[:, 1:3].T), ACTUAL, 2.5)
            implot.end_plot()
        imgui.end()

    def _command_plot(self, imgui) -> None:
        implot, digging, scale = self.implot, self.digging, self.viewer.ui.dpi_scale
        width = 400 * scale
        corner = imgui.ImVec2(imgui.get_io().display_size.x - 2 * (width + 10 * scale), 10 * scale)
        imgui.set_next_window_pos(corner, imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(width, 250 * scale), imgui.Cond_.first_use_ever)
        if imgui.begin("Valve commands")[0] and implot.begin_plot("##commands", imgui.ImVec2(-1, -1)):
            implot.setup_axes("time in the scoop [s]", "command [%]", implot.AxisFlags_.auto_fit)
            implot.setup_legend(implot.Location_.south, implot.LegendFlags_.horizontal)
            implot.setup_axis_limits(implot.ImAxis_.y1, -105, 105, implot.Cond_.always)
            if digging.trace:
                seconds = np.array(digging.trace)[:, 0]
                for name, values, color in zip(
                    ("boom", "arm", "bucket"), 100 * np.array(digging.commands).T, (REQUESTED, ACTUAL, BUCKET)
                ):
                    self._line(name, seconds, values, color, 2.0)
            implot.end_plot()
        imgui.end()

    def _line(self, name: str, x: np.ndarray, z: np.ndarray, color: tuple, weight: float) -> None:
        from imgui_bundle import ImVec4

        spec = self.implot.Spec(line_color=ImVec4(*color), line_weight=weight * self.viewer.ui.dpi_scale)
        self.implot.plot_line(name, *(np.array(v, dtype=np.float64, order="C") for v in (x, z)), spec=spec)

    def _side_panel(self, imgui) -> None:
        digging, soil = self.digging, self.digging.soil
        imgui.text(f"{self.pace:.2f}x real time")
        imgui.text(f"Scoop {digging.count}: {soil.name}")
        imgui.text(f"density    {soil.density:.0f} kg/m3")
        imgui.text(f"friction   {soil.friction:.2f}")
        imgui.text(f"cohesion   {soil.cohesion:.0f} Pa")
        imgui.text(f"firmness   {soil.firmness / 1000:.0f} kPa")
        imgui.text(f"hard lumps {soil.lumps}")
        if imgui.button("Next scoop"):
            self.skip = True
        _, self.cut = imgui.checkbox("Cut view", self.cut)
        moved, speed = imgui.slider_float("mm/s", 1000 * digging.speed, 20.0, 60.0, "%.0f")
        if moved:
            digging.speed = digging.session.speed = speed / 1000
        imgui.separator()
        imgui.text("Path error [mm]    mean   max")
        for number, result in list(enumerate(digging.results, 1))[-8:]:
            name = f"{number}: {result['soil']}"
            imgui.text(f"{name:<17}{result['error_mm']:6.1f}{result['max_error_mm']:6.1f}")


def report(number: int, result: dict) -> None:
    kept = " / ".join(f"{100 * k:.0f}" for k in result["kept"])
    print(
        f"{number:3d}  {result['soil']:<9}  path error {result['error_mm']:4.1f} mm, max {result['max_error_mm']:4.1f} mm, "
        f"angle {result['angle_error_deg']:.1f} deg   {result['seconds']:4.1f} s, soil slows {100 * result['slowed']:3.0f} % "
        f"of it to {kept} %, stuck {100 * result['stuck']:.0f} %{'' if result['finished'] else '   GAVE UP'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pid", action="store_true", help="Dig with the robot's joint PID instead")
    parser.add_argument("--speed-mm-s", type=float, default=40.0)
    parser.add_argument("--scoops", type=int, default=0, help="Stop after this many; 0 runs on")
    parser.add_argument("--seed", type=int, default=0, help="The same seed gives the same soils and paths")
    parser.add_argument("--cell-mm", type=float, default=15.0, help="Soil grid; 20 has 60 %% fewer particles")
    parser.add_argument("--headless", action="store_true", help="No window, as fast as it goes")
    args = parser.parse_args()

    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    torch.set_num_threads(1)  # one machine: more threads only cost CPU time
    controller = ControllerPolicy(args.checkpoint)
    if args.pid:
        controller = JointPID(controller.kin, controller.plant.path)
    digging = Digging(
        controller, SoilBox(controller.kin.path, args.cell_mm / 1000), args.speed_mm_s / 1000, args.seed
    )
    window = None if args.headless else Window(digging)
    clock = drawn = time.perf_counter()
    while not args.scoops or len(digging.results) < args.scoops:
        if window:
            if not window.viewer.is_running():
                break
            window.draw()
            if window.viewer.is_paused():
                clock = drawn = time.perf_counter()
                continue
        for _ in range(round(SOIL_DT / DT)):
            digging.tick()
        if window:
            clock = max(clock + SOIL_DT, time.perf_counter() - 0.1)
            time.sleep(max(0.0, clock - time.perf_counter()))
            took, drawn = time.perf_counter() - drawn, time.perf_counter()
            window.pace += 0.02 * (SOIL_DT / took - window.pace)
        if digging.done:
            report(digging.count, digging.finish())
        if digging.done or (window and window.skip):
            digging.reset()
            if window:
                window.skip = False
    if digging.results:
        mean, worst = (np.array([r[k] for r in digging.results]) for k in ("error_mm", "max_error_mm"))
        print(
            f"{len(mean)} scoops: path error {mean.mean():.1f} mm on average, {worst.max():.1f} mm at worst"
        )


if __name__ == "__main__":
    main()
