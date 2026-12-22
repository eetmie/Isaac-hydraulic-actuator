# Learned hydraulic actuators for Isaac Lab

A small excavator in Isaac Lab driven by learned hydraulics. An **actuator MLP** (`model_booms`) predicts
boom, arm, bucket and carriage-pitch motion from valve commands at 100 Hz, and a **valve controller**
trained on that plant moves the bucket edge along a path at a constant speed. A separate **slew MLP**
(`model_slew`) is included with its trainer.

Idea from Egli, P. and Hutter, M. (2020) 'Towards RL-Based Hydraulic Excavator Automation'. Great paper!

## Run the draw demo

Tested with **Isaac Lab 3.0.0 / Isaac Sim 6.2** on Linux, run with [uv](https://docs.astral.sh/uv/).
Clone this repository into `IsaacLab/scripts/Isaac-hydraulic-actuator` and run from the Isaac Lab root:

```bash
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller.py --mode draw
```

The first run downloads Isaac Sim (about 20 GB). Draw a stroke in the drawing window and the bucket edge
follows it; the slider sets the cruise speed. Draw mode holds the starting bucket angle, so the window
shades what the arm cannot reach, and rejected strokes say why. `--mode circle` drives a circle instead.

## Benchmark

```bash
uv run python scripts/Isaac-hydraulic-actuator/run_controller.py --mode benchmark
```

The benchmark needs no simulator. It drives circles at 5 to 60 mm/s, on the nominal machine and with
disturbances, and scores how even the edge speed is, how far the edge is from the path and how much the
valves move (lower is better). It also reports the range of speeds that are about as smooth as the best one.
`--checkpoint` scores your own policy, `--pid` the joint PID of the real machine, `--model` runs the
controller on another actuator MLP.

| 30 to 60 mm/s, with disturbances | Speed ripple | Path error (RMS) | Largest bucket error | Valve travel | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Packaged controller** | **24 %** | **4.8 mm** | **2.5°** | **1.12 /s** | **1.72** |
| Previous controller (PPO on two actuator MLPs) | 35 % | 5.6 mm | 3.1° | 1.21 /s | 2.30 |
| Joint PID of the real machine | 51 % | 7.4 mm | 5.1° | 1.29 /s | 2.75 |

Ripple is the RMS deviation of the edge speed from the requested one, valve travel counts full strokes of all three
valves, and the score also covers 5 to 20 mm/s. Without disturbances the packaged controller has about 9 % ripple at
20 to 60 mm/s. Delays, valve and sensor errors raise it to 11 %; most of the rest comes from the random kicks that
stand for motion the actuator MLP cannot predict. Slow motion is relatively less even: 40 to 60 mm/s is the
smooth range.

All of this is simulation. The new controller has not run on the real machine yet.

## The actuator MLP

![Predicted and recorded joint angles over 10 s](media/actuator_rollout.png)

For each held-out recording, the 10-second window with the median error. The MLP gets the recorded valve
commands and feeds back its own predictions, with **no correction** after the start.

| Held-out path error | 1 s | 10 s | 30 s |
| --- | ---: | ---: | ---: |
| `model_booms` (boom, arm, bucket) | 0.34° | 3.07° | 6.84° |
| its predecessor, same windows | 0.50° | 4.18° | 7.81° |
| `model_slew` | | 3.0° | |

Booms: mean over 48 windows (19 for 30 s) of three recordings outside the training data. They helped to
choose between candidate models, so expect slightly larger errors on new ones. Slew: 10-second windows of separate digging
recordings with the arm moving. Errors are relative to hobby-grade, uncalibrated ISM330 IMUs, not external
ground truth. At zero valves the MLP drifts by 0.4° in 10 s.

| Directory | What | Parameters |
| --- | --- | ---: |
| `models/model_booms` | Actuator MLP: boom, arm, bucket, carriage pitch (776/530/402/23/14, ReLU) | 815k |
| `models/model_slew` | Slew MLP (64/64, tanh) | 6k |
| `models/controller` | Valve controller (actor 128/128, ELU, 20 Hz) | 40k |

Each actuator directory holds its weights, normalization arrays, metadata and a SHA-256 release manifest.
`model_booms/poses.npy` lists arm poses it has enough data for; controllers train and are benchmarked only there.
`controller_contract.json` pins the actuator, USD, observations and speed range of the controller.

## Train your own

The dataset is on Hugging Face:
[eetmie/excavator-hydraulic-actuator](https://huggingface.co/datasets/eetmie/excavator-hydraulic-actuator).
From this repository's directory (about 300 MB):

```bash
uvx --from huggingface_hub hf download eetmie/excavator-hydraulic-actuator --repo-type dataset \
    --include dataset.json --include "training/*" --include "recordings/*slew*/imu.npz" \
    --local-dir dataset/complete_dataset

uv run --project ../.. python -m training.prepare --out runs/booms
uv run --project ../.. python -m training.train_booms train --out runs/booms

# The slew model needs a recording that slews to pick its checkpoint
uv run --project ../.. python -m training.prepare --out runs/slew_data --dev-groups robot:1797853211300375-872133
uv run --project ../.. python -m training.train_slew --out runs/slew
```

`prepare --live DIR...` adds logged closed-loop runs of the robot (`ticks.csv`), and `--dev-groups` and
`--test-groups` hold recordings out. The development split selects the checkpoint, the test split only reports.
The shipped `model_booms` was trained with these settings, but also on robot runs that are not in the published
dataset; they matter most for slow, controlled motion.

**Controller.** No simulator is launched: the actuator MLP is the plant, in batched Torch on the GPU.

```bash
uv run --project ../.. python train_controller.py --name my_controller
```

With `--set seed=44` this is how the packaged controller was trained, in 33 minutes on an RTX 5080 that
ran two more trainings at the time. Any setting can be changed, for example
`--set policy_hz=50 travel_cost=0.1 disturbances.valve_delay_s=0.06`; policy rates up to 100 Hz work.
What matters:

- **Gradients through the plant.** The MLP is differentiable, so the reward is differentiated through it
  (SHAC, Xu et al. 2022) instead of estimated from trials. `--method ppo` trains with RSL-RL's PPO, which
  ended up with more uneven motion.
- **Reward.** Even edge speed first, then position and bucket angle, with small costs on valve travel. There is no
  curriculum: growing the costs in gradually made no difference.
- **Noise across the deadband.** A nearly closed valve moves nothing, so its gradient is zero there. Noise on the
  valve commands makes the edge of the deadband visible; it fades out during training.
- **Disturbances.** Every episode draws valve gains and offsets, joint speeds, delays and sensor errors. Random kicks
  stand for the motion the MLP cannot predict. Their size is set so that the previous controller moves as unevenly on
  a simulated circle as it did on the real machine.
- **No fixed deadbands or speeds.** All speeds and error scales follow from the full-valve joint speeds of the MLP.

## Repository layout

- `run_controller.py`: draw and circle demo, benchmark.
- `train_controller.py`, `hydraulic_controller/`: training environment, plant, kinematics, policy, benchmark.
- `training/`: dataset split (`prepare.py`) and the actuator MLP trainers.
- `actuators/`: MLP inference (`HydraulicActuatorNet`), NumPy and PyTorch only.
- `assets/`: self-contained excavator USDs.
- `tests/`: `uv run --project ../.. python -m pytest`.

### Older tools

The previous controller stack still works and is described in [the guide](docs/guide.md) and
[robot deployment](docs/robot_deployment.md). It is kept apart from the current one:

- `hydraulic_controller_v1/`, `run_controller_v1.py`, `train_controller_v1.py`: PPO tip and pivot controllers, with
  their releases in `models/controller_v1` and `models/controller_pivot*`.
- `export_robot_bundle.py`: robot bundles of those controllers. It does not support the current controller yet.
- `replay_pid.py`, `tune_pid.py`, `measure_speeds.py`, `compare_controllers.py`: robot PID, MPC and comparisons.
- `sim.py`: gamepad demo with `models/actuator` and `models/slew`.
- `training/dataset_add.py`: append robot recordings to the dataset. `training/actuator.py`: the previous trainer.
- `drive_logs/`: real-robot sessions. `soil2d/`: 2D soil prototype, not coupled yet.

Everything here is free-space motion; digging and contact forces are not modelled.
Development checks use `uvx pre-commit run --all-files`. License: [Apache-2.0](LICENSE). Files carrying an
Isaac Lab `SPDX-License-Identifier: BSD-3-Clause` header keep that license.
