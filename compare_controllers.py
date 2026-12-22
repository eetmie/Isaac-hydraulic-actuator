"""Compare the robot PID, the sim-tuned PID, the trained MLP policy and the MPC on the same tip tasks.

Tip lines (default) or full circles, under every valve/speed perturbation. Every path runs, also ones faster
than the plant can follow or whose reference leaves the joint limits; per_scenario.csv gives each path's
``speed_ratio`` (required over achievable speed, see ``tasks``) and ``path_valid``. Lines start from HOME and the central working poses, circles from the benchmark's
eight poses. No simulator is launched. From the Isaac Lab root::

    uv run python scripts/Isaac-hydraulic-actuator/compare_controllers.py \\
        --pid_gains runs/pid_tune/<run>/pid_gains.yaml
    uv run python scripts/Isaac-hydraulic-actuator/compare_controllers.py --task circles \\
        --pid_gains runs/pid_tune/<run>/pid_gains.yaml --mlp controller=models/controller_pivot/model_3499.pt

Writes summary.json, per_scenario.csv and comparison.png (plus circles.png) to
``runs/compare/<time>_<run_name>/``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
CONTROLLERS = ("pid_robot", "pid_tuned", "mlp", "mpc")
TRACE_KEYS = ("q", "u", "q_target", "tip", "tip_target")  # per-tick traces, [T, N, ...]


def main(argv=None) -> int:
    import math

    import torch
    import yaml

    from hydraulic_controller_v1 import DEFAULT_CHECKPOINT
    from hydraulic_controller_v1.benchmark import benchmark_poses
    from hydraulic_controller_v1.comparison import (
        METRICS,
        compare,
        plot_circles,
        plot_report,
        summarize_circles,
        write_report,
    )
    from hydraulic_controller_v1.core import DEFAULT_ASSET, DEFAULT_MODEL
    from hydraulic_controller_v1.kinematics import ExcavatorKinematics
    from hydraulic_controller_v1.mpc import MPPIConfig, MPPIController
    from hydraulic_controller_v1.pid import JointPIDController, PidGains, load_robot_gains
    from hydraulic_controller_v1.policy import ControllerPolicy, PolicyController
    from hydraulic_controller_v1.tasks import WORKING_STARTS, TaskConfig, prepare

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--controllers", nargs="+", choices=CONTROLLERS, default=list(CONTROLLERS))
    parser.add_argument("--robot_repo", type=Path, default=ROOT.parent / "kaivuriprokkis")
    parser.add_argument("--robot", default="jetson")
    parser.add_argument(
        "--pid_gains", type=Path, help="pid: YAML block from tune_pid.py (needed for pid_tuned)"
    )
    parser.add_argument(
        "--mlp",
        nargs="+",
        default=[f"mlp={DEFAULT_CHECKPOINT}"],
        metavar="NAME=CHECKPOINT[@HZ][#PRIORITY]",
        help="one or more policy checkpoints to run as controllers (default: the pivot policy, named mlp); "
        "@HZ runs one at another policy rate than it was trained at; #PRIORITY sets the pose-priority slider "
        "[0, 1] of a checkpoint trained with one",
    )
    parser.add_argument("--mpc_model", type=Path, default=DEFAULT_MODEL, help="network the MPC plans with")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="network the plant runs")
    parser.add_argument(
        "--asset", type=Path, default=DEFAULT_ASSET, help="robot USD the tasks and plant kinematics use"
    )
    parser.add_argument("--sensor_noise_deg", type=float, default=0.02)
    parser.add_argument(
        "--sensor_profile",
        choices=("standard", "gyro", "stress"),
        default="standard",
        help="gyro: training-level gyro noise/bias and 0-20 ms delay; stress: double noise/bias and 0-50 ms delay",
    )
    parser.add_argument("--task", choices=("lines", "circles"), default="lines")
    parser.add_argument(
        "--starts", choices=("working", "benchmark"), help="default: working (lines), benchmark (circles)"
    )
    parser.add_argument(
        "--speeds_mm_s", type=float, nargs="+", help="default: 20 40 70 (lines), 20 (circles)"
    )
    parser.add_argument("--plants", nargs="+", help="subset of benchmark plants; default all")
    parser.add_argument(
        "--speed_sweep",
        action="store_true",
        help="lines: default to 5..120 mm/s, complete every 100 mm path and report motion/cruise windows",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoothness", action="store_true", help="Write motion jerk, valve-step and holding metrics"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run_name", default="compare")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/compare")
    args = parser.parse_args(argv)
    if args.speed_sweep and args.task != "lines":
        parser.error("--speed_sweep requires --task lines")

    robot = load_robot_gains(
        args.robot_repo / "configuration_files/profiles" / args.robot / "control_config.yaml"
    )
    controllers, policy_rates, policy_timing = {}, {}, {}
    for name in args.controllers:
        if name == "pid_robot":
            controllers[name] = JointPIDController(robot)
        elif name == "pid_tuned":
            if args.pid_gains is None:
                parser.error("pid_tuned needs --pid_gains")
            block = yaml.safe_load(args.pid_gains.read_text())["pid"]
            joints = [block[f"joint{i}"] for i in (1, 2, 3)]
            tuned = PidGains(
                kp=[float(j["kp"]) for j in joints],
                ki=[float(j["ki"]) for j in joints],
                kd=[float(j["kd"]) for j in joints],
                output_limits=robot.output_limits,
                ik_lambda=robot.ik_lambda,
            )
            controllers[name] = JointPIDController(tuned)
        elif name == "mlp":
            for item in args.mlp:
                label, _, path = item.partition("=")
                path, _, priority = path.partition("#")
                path, _, hz = path.partition("@")
                policy = ControllerPolicy(Path(path), args.device)
                if priority:
                    if not policy.has_pose_priority:
                        parser.error(f"{label}: {path} has no pose-priority input")
                    policy.pose_priority = float(priority)
                    if not 0 <= policy.pose_priority <= 1:
                        parser.error("Pose priority must be in [0, 1]")
                controllers[label] = PolicyController(policy, policy_hz=int(hz) if hz else None)
                policy_rates[label] = 100 // controllers[label].decimation
                policy_timing[label] = dict(
                    training_hz=policy.settings.policy_hz,
                    execution_hz=policy_rates[label],
                    history_hz=100,
                    preview_offsets_s=[
                        j * policy.settings.policy_dt for j in range(1, policy.lookahead_steps + 1)
                    ],
                )
        elif name == "mpc":
            controllers[name] = MPPIController(args.mpc_model, MPPIConfig(seed=args.seed))
            policy_rates[name] = 100 // controllers[name].cfg.replan_ticks

    starts = args.starts or ("working" if args.task == "lines" else "benchmark")
    if starts == "working":
        where = {"start_tips": WORKING_STARTS}
    else:
        kin = ExcavatorKinematics(args.asset, args.device)
        where = {"include_home": False, "start_q": tuple(map(tuple, benchmark_poses(kin, 8).tolist()))}
    if args.task == "lines":
        from hydraulic_controller_v1.speed_audit import SPEEDS_MM_S, line_duration

        supplied = args.speeds_mm_s or (SPEEDS_MM_S if args.speed_sweep else None)
        speeds = tuple(v / 1000 for v in supplied) if supplied else TaskConfig.tip_speeds_m_s
        task = {"families": ("tip_line",), "tip_speeds_m_s": speeds}
        if args.speed_sweep:
            task["duration_s"] = line_duration(
                speeds,
                TaskConfig.tip_travel_m,
                TaskConfig.tip_accel_m_s2,
                TaskConfig.lead_s,
                TaskConfig.tail_s,
            )
    else:
        speeds = (
            tuple(v / 1000 for v in args.speeds_mm_s) if args.speeds_mm_s else TaskConfig.circle_speeds_m_s
        )
        radius, accel = TaskConfig.circle_radius_m, TaskConfig.tip_accel_m_s2
        longest = max(2 * math.pi * radius / v + v / accel for v in speeds)
        task = {
            "families": ("tip_circle",),
            "circle_speeds_m_s": speeds,
            "duration_s": math.ceil(longest + 3.0),
        }
    sensor_settings = None
    if args.sensor_profile != "standard":
        from hydraulic_controller_v1.observations import SensorController, SensorSettings

        sensor_settings = (
            SensorSettings() if args.sensor_profile == "gyro" else SensorSettings(0.01, 0.006, 0.006, 5)
        )
        controllers = {
            name: SensorController(controller, sensor_settings, args.seed)
            for name, controller in controllers.items()
        }
    # Explicit sensor profiles supply angle noise themselves, including carriage pitch.
    angle_noise = args.sensor_noise_deg if sensor_settings is None else 0.0
    task_cfg = TaskConfig(**where, **task, sensor_noise_deg=angle_noise)
    if args.plants:
        task_cfg = TaskConfig(**{**asdict(task_cfg), "plants": tuple(args.plants)})
    prep = prepare(task_cfg, args.model, args.asset, args.device, robot.ik_lambda)
    outside = int((~prep.path_valid).sum())
    too_fast = int((prep.path_valid & ~prep.feasible).sum())
    print(
        f"[INFO] running all {len(prep.scenarios)} tip {args.task}: {too_fast} are faster than the nominal plant "
        f"can follow, {outside} have a reference that leaves the joint limits or collides"
    )

    summaries, terms, traces = compare(prep, controllers, seed=args.seed)
    out_dir = args.out / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
    info = {
        "task_config": asdict(task_cfg),
        "sensor_profile": args.sensor_profile,
        "speed_sweep": args.speed_sweep,
        "sensor_settings": asdict(sensor_settings) if sensor_settings is not None else None,
        "scenarios": [s.name + "@" + s.plant for s in prep.scenarios],
        "plant_model": str(args.model),
        "asset": str(args.asset),
        "pid_robot": asdict(robot),
        "pid_gains_file": str(args.pid_gains) if args.pid_gains else None,
        "mlp_checkpoints": dict(item.partition("=")[::2] for item in args.mlp),
        "policy_timing": policy_timing,
        "mpc": {"model": str(args.mpc_model), **asdict(MPPIConfig(seed=args.seed))},
    }
    if args.smoothness:
        from hydraulic_controller_v1.smoothness import write_report as write_smoothness

        out_dir.mkdir(parents=True, exist_ok=True)
        info["smoothness"] = write_smoothness(out_dir, prep, traces, policy_rates)
    if args.task == "circles":
        info["circles"] = {name: summarize_circles(prep, traces[name]) for name in traces}
    write_report(out_dir, prep, summaries, terms, info)
    if args.speed_sweep:
        from hydraulic_controller_v1.speed_audit import write_motion_report, write_speed_report

        write_motion_report(out_dir, prep, terms, traces)
        write_speed_report(args.out, args.out / "speed_analysis")
    plot_report(out_dir / "comparison.png", prep, summaries, traces)
    if args.task == "circles":
        for speed in task_cfg.circle_speeds_m_s:
            rows = torch.tensor([s.size == speed for s in prep.scenarios], device=prep.q0.device)
            one = prep.subset(rows)
            picked = {
                name: {
                    key: (value[:, rows.cpu()] if key in TRACE_KEYS else value) for key, value in tr.items()
                }
                for name, tr in traces.items()
            }
            plot_circles(out_dir / f"circles_{speed * 1000:g}mm_s.png", one, picked, speed * 1000)

    print(f"\n{len(prep.scenarios)} tip {args.task}; nominal plant | worst plant")
    print(f"{'metric':20s}" + "".join(f"{n:>18s}" for n in summaries))
    for metric in METRICS:
        cells = [
            f"{summaries[n]['nominal'][metric]:7.2f} | {summaries[n]['worst_plant'][metric]:7.2f}"
            for n in summaries
        ]
        print(f"{metric:20s}" + "".join(f"{c:>18s}" for c in cells))
    print("\nmean tip error [mm] by commanded speed, all plants")
    speeds = next(iter(summaries.values()))["by_speed_mm_s"]
    print(f"{'mm/s':>8s}" + "".join(f"{n:>12s}" for n in summaries))
    for speed in speeds:
        print(
            f"{speed:>8s}"
            + "".join(f"{summaries[n]['by_speed_mm_s'][speed]['tip_mean_mm']:12.2f}" for n in summaries)
        )
    if args.task == "circles":
        print("\nradial deviation from the circle [mm], nominal plant: mean / worst")
        for name, result in info["circles"].items():
            cells = [
                f"{sense} {result[sense]['nominal']['mean_mm']:.1f} / {result[sense]['nominal']['worst_mm']:.1f}"
                for sense in ("ccw", "cw")
            ]
            print(f"  {name:14s} " + "   ".join(cells))
    print(f"\n[INFO] report: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
