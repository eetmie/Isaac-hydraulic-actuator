# Learned hydraulic actuators for Isaac Lab

A small excavator in Isaac Lab driven by learned hydraulics: an **actuator MLP** for boom, arm,
bucket and carriage pitch, plus a small **slew MLP**. Both predict velocity increments at 100 Hz from
joint angles, gyro history and valve history. On top of that plant, a **PPO policy** tracks the bucket
and outputs the valve commands directly.

Idea from Egli, P. and Hutter, M. (2020) 'Towards RL-Based Hydraulic Excavator Automation'. Great paper!

## How good is the MLP?

![Free-running actuator MLP rollouts against recorded IMU angles](media/actuator_rollout.png)

Three 10-second windows from held-out recordings. The model gets the recorded valve commands and
its own predictions, with **no measured-state correction** after the start.

| Held-out error (200 windows) | 1 s | 10 s | 30 s |
|---|---:|---:|---:|
| `models/actuator_pivot` (current) | 0.41° | 2.31° | 4.65° |
| `models/actuator` (historical) | 0.62° | 3.24° | 6.27° |

Mean boom/arm/bucket path error on the test split of the complete dataset (4 robot recordings the
current model never saw). Errors are relative to hobby-grade ISM330 IMUs, not external ground truth.
The bucket drifts most, as in window 3.

## Real robot

![PID vs MLP controller on 100 mm circles at 20 mm/s](drive_logs/20261007_circle_mlp_vs_pid/figures/successful_circle_comparison.png)

First real-machine circles (2026-10-07): the learned controller tracked **3.7 mm RMSE vs 6.1 mm** for
the tuned PID, but moved the valves about 12× more. [Logs and notes](drive_logs/20261007_circle_mlp_vs_pid/README.md).
The newer pivot controllers in `models/` are not yet tested on hardware.

## Use

Tested with **Isaac Lab 3.0.0 / Isaac Sim 6.2** on Linux x86_64 and aarch64 (DGX Spark), run with
[uv](https://docs.astral.sh/uv/). Clone this repo into `IsaacLab/scripts/Isaac-hydraulic-actuator`
and run from the Isaac Lab root:

```bash
# gamepad demo (A: learned/manual, B: reset)
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/sim.py \
    --model scripts/Isaac-hydraulic-actuator/models/actuator \
    --slew-model scripts/Isaac-hydraulic-actuator/models/slew

# learned controller: draw, circle, gamepad or benchmark
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller.py --mode draw
```

The first run downloads Isaac Sim (about 20 GB). Add `--viz none` for headless. On aarch64, export
`LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` first.

**Train your own.** The dataset is on Hugging Face:
[eetmie/excavator-hydraulic-actuator](https://huggingface.co/datasets/eetmie/excavator-hydraulic-actuator)
(about 120 MB for training). From this repo's directory:

```bash
uvx --from huggingface_hub hf download eetmie/excavator-hydraulic-actuator --type dataset \
    --include dataset.json --include "training/*" --local-dir dataset/complete_dataset
uv run --project ../.. python -m training.prepare --out runs/actuator
uv run --project ../.. python -m training.actuator train --out runs/actuator --scratch
uv run --project ../.. python train_controller.py --actuator-run runs/actuator --run_name my_run
```

PPO trains on the GPU with the MLP as the plant, no simulator (about half an hour). Details, design
choices, PID tuning and robot export: [the guide](docs/guide.md) and [robot deployment](docs/robot_deployment.md).

Contact load: [load-aware dynamics](docs/load_aware_dynamics.md). A pressure-limited gate (`LoadGate`)
slows the frozen MLP's motion under external load, bounded for any force. Fitting it to digging data is next.

## Layout

```
sim.py, actuators/          gamepad demo and MLP inference
hydraulic_controller/       PPO env, benchmark, draw/circle playback (run_controller.py, train_controller.py)
training/                   dataset prep, MLP training/eval, robot log import, offline IMU fusion
models/                     actuator, slew and controller releases with hashes
*_pid.py, compare_*.py      robot PID replay/tuning and controller comparison
drive_logs/                 real-robot sessions
soil2d/                     experimental 2D soil (MPM), not coupled yet
tests/                      uv run --project ../.. --with pytest python -m pytest tests -q
```

## License

Code: [Apache-2.0](LICENSE). The vendored x-io Fusion library is MIT.
