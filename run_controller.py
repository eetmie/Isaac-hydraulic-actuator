"""Draw with, circle, or benchmark the learned hydraulic valve controller.

From the Isaac Lab root::

    uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller.py --mode draw
    uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller.py --mode circle
    uv run python scripts/Isaac-hydraulic-actuator/run_controller.py --mode benchmark

Isaac Sim only displays the motion: the learned hydraulics stay the authoritative 100 Hz state, as in training.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import sys
from pathlib import Path

import numpy as np
import torch

from hydraulic_controller.core import DT
from hydraulic_controller.kinematics import DRAWING_BOX
from hydraulic_controller.policy import DEFAULT_CHECKPOINT, ControllerPolicy
from hydraulic_controller.trajectory import DrawingSession, validate_stroke

HOME = [-0.5498, 1.2549, -0.7540, 0.0]  # start of the demo [rad]


def benchmark(args) -> None:
    """Score the controller, or the robot's PID, on constant-speed circles; no simulator is launched."""
    from hydraulic_controller.benchmark import evaluate, format_table, save
    from hydraulic_controller.policy import JointPID

    policy = ControllerPolicy(args.checkpoint, args.device, args.model)
    result = evaluate(JointPID(policy.kin, policy.plant.path) if args.pid else policy)
    for plant, table in result["tables"].items():
        print(f"{plant} machine\n{format_table(table)}\n")
    print(f"score {result['score']:.3f}, smooth range {result['smooth_range_mm_s']} mm/s")
    if args.out:
        save(result, args.out)


class DrawingWindow:
    """The mouse drawing window in its own process."""

    def __init__(self, kin, q, session, speed_max_mm_s: float):
        from hydraulic_controller.draw_ui import open_drawing_window

        # Shade what the arm cannot reach at the held bucket angle, so strokes are not silently rejected.
        reachable = kin.reachable_cells(q, DRAWING_BOX, session.angle)
        context = mp.get_context("spawn")
        self.kin, self.session, self.incoming, self.outgoing = kin, session, context.Queue(), context.Queue()
        settings = (DRAWING_BOX.tolist(), 1000 * session.speed, reachable.tolist(), speed_max_mm_s)
        self.process = context.Process(
            target=open_drawing_window, args=(self.incoming, self.outgoing, *settings), daemon=True
        )
        self.process.start()

    def handle(self, q: torch.Tensor, sketch) -> bool:
        """Apply all pending user input; returns False once the window was closed."""
        while True:
            try:
                message = self.incoming.get_nowait()
            except queue.Empty:
                return True
            position = self.kin.pose_jacobian(q)[0][0, :2].cpu().numpy()
            if message["kind"] == "close":
                return False
            if message["kind"] == "speed":
                self.session.speed = message["mm_s"] / 1000
            elif message["kind"] == "cancel":
                self.session.cancel(position)
                if message.get("clear"):
                    sketch.clear()
            elif message["kind"] == "stroke":
                try:
                    path = validate_stroke(
                        self.kin, q, np.array(message["points"]), DRAWING_BOX, self.session.angle
                    )
                except ValueError as error:
                    print(f"[WARN] Stroke rejected: {error}")
                    bad = getattr(error, "points", np.zeros((0, 2)))
                    bad = bad[
                        :: max(1, len(bad) // 20)
                    ].tolist()  # enough marks to show where it leaves the area
                    self.outgoing.put({"kind": "error", "text": str(error), "points": bad})
                else:
                    self.session.submit(path, position)
                    sketch.show_path(path)
                    self.outgoing.put({"kind": "path", "points": path.tolist()})

    def show(self, pose: np.ndarray, speed: float, valves: torch.Tensor) -> None:
        reference = self.session.reference
        turn = np.rad2deg(self.session.angle - pose[2])
        self.outgoing.put(
            {
                "kind": "state",
                "position": pose[:2].tolist(),
                "target": reference.tolist(),
                "phase": self.session.phase,
                "error_mm": 1000 * float(np.linalg.norm(pose[:2] - reference)),
                "rotation_error_deg": float((turn + 180) % 360 - 180),
                "speed_mm_s": 1000 * speed,
                "valves": valves.tolist(),
            }
        )

    def close(self) -> None:
        self.outgoing.put({"kind": "close"})
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()


def circle(kin, q: torch.Tensor, angle: float) -> np.ndarray:
    """The largest reachable circle (up to 60 mm radius) through the tip, laps repeated."""
    start = kin.pose_jacobian(q)[0][0, :2].cpu().numpy()
    phase = np.linspace(0, 2 * np.pi, 97)
    for radius in (0.06, 0.05, 0.04, 0.03, 0.02):
        for toward in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            center = start + radius * np.array([np.cos(toward), np.sin(toward)])
            path = center - radius * np.column_stack((np.cos(phase + toward), np.sin(phase + toward)))
            try:
                validate_stroke(kin, q, path, np.array([-9.0, 9.0, -9.0, 9.0]), angle)
            except ValueError:
                continue
            return np.vstack([path] + [path[1:]] * 9)
    raise RuntimeError("No reachable circle at the start pose")


def play(args, policy: ControllerPolicy, sim_cfg) -> None:
    """Show one machine in Isaac Sim while the shared control loop drives the learned hydraulics."""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    from hydraulic_controller.scene import SceneBridge, ViewportSketch, robot_config, setup_scene

    kin, plant = policy.kin, policy.plant
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([2.2, 2.2, 1.5], [0.3, 0.0, 0.25])
    scene = InteractiveScene(InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True))
    robot = setup_scene(scene, sim.stage, robot_config(str(kin.path), HOME))
    sim.reset()
    s = plant.reset(torch.tensor([HOME], device=args.device))
    bridge = SceneBridge(robot, s)
    pose = kin.pose_jacobian(s["q"])[0][0].cpu().numpy()
    low, high = policy.contract.get("smooth_range_mm_s") or (30.0, 60.0)
    speed = args.speed_mm_s or min(max(40.0, low), high)
    print(f"[INFO] {args.checkpoint}: cruising at {speed:g} mm/s, smooth range {low:g} to {high:g} mm/s")
    session = DrawingSession(pose, speed / 1000)
    sketch, window = ViewportSketch(robot.data.root_pos_w.torch[0], DRAWING_BOX), None
    if args.mode == "draw":
        window = DrawingWindow(kin, s["q"], session, high)
    else:
        path = circle(kin, s["q"], session.angle)
        session.submit(path, pose[:2])
        sketch.show_path(path)
    step, errors, speeds = 0, [], []
    period = policy.decimation * DT
    try:
        while sim.is_running() and (not args.max_steps or step < args.max_steps):
            if step % policy.decimation == 0:
                pose, twist = (x[0].cpu().numpy() for x in kin.twist(s["q"], s["v"]))
                if window and not window.handle(s["q"], sketch):
                    break
                sketch.trace(pose[:2], session.phase)
                if session.phase == "drawing":
                    errors.append(1000 * np.linalg.norm(pose[:2] - session.reference))
                    speeds.append(1000 * np.linalg.norm(twist[:2]))
                measured = kin.pose_jacobian(plant.measure(s)[0])[0][0].cpu().numpy()
                motion = session.request(measured, period, policy.lookahead_s)
                u = policy(
                    s, *(torch.tensor(x[None], dtype=torch.float32, device=args.device) for x in motion)
                )
                if window:
                    window.show(pose, float(np.linalg.norm(twist[:2])), u[0])
            s = plant.tick(s, u)
            bridge.state = s
            bridge.sync()
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT)
            step += 1
            if s["failed"][0] or kin.colliding(s["q"])[0]:
                raise RuntimeError("Stopped at a joint limit or self-collision")
    finally:
        if errors:
            print(
                f"[INFO] {len(errors)} policy steps on the path: error mean {np.mean(errors):.1f} mm, max "
                f"{np.max(errors):.1f} mm; speed {np.mean(speeds):.1f} +/- {np.std(speeds):.1f} mm/s"
            )
        if window:
            window.close()
        bridge.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("draw", "circle", "benchmark"), default="draw")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--speed-mm-s", type=float, help="Cruise speed; draw mode starts its slider here")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="Stop after this many 100 Hz steps; 0 runs on"
    )
    parser.add_argument(
        "--model", type=Path, help="benchmark: actuator model to run instead of the trained one"
    )
    parser.add_argument("--pid", action="store_true", help="benchmark: score the robot's joint PID instead")
    parser.add_argument("--out", type=Path, help="benchmark: JSON result")
    if "benchmark" in sys.argv:
        parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
        benchmark(parser.parse_args())
        return

    import isaaclab.sim as sim_utils
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_physx.physics import PhysxCfg

    add_launcher_args(parser)
    args = parser.parse_args()
    if args.visualizer is None:
        args.visualizer = ["kit"]
    args.require_kit = True  # the scene helpers use Kit-only APIs
    physics = PhysxCfg(enable_external_forces_every_iteration=True)
    sim_cfg = sim_utils.SimulationCfg(dt=DT, render_interval=1, device=args.device, physics=physics)
    with launch_simulation(sim_cfg, args):
        # Loading the policy reads the USD asset; before Kit has started that would load a second, clashing USD library.
        play(args, ControllerPolicy(args.checkpoint, args.device), sim_cfg)


if __name__ == "__main__":
    main()
