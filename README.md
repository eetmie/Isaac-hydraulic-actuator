# Learned hydraulic actuators for Isaac Lab

A small excavator in Isaac Lab driven by learned hydraulics. An **actuator MLP** (`model_booms`) predicts
boom, arm, bucket and carriage-pitch motion from valve commands at 100 Hz, and a **PPO controller**
trained on that plant turns bucket velocity requests into valve commands. The same controller runs on
the real machine. A separate **slew MLP** (`model_slew`) is included with its trainer.

Idea from Egli, P. and Hutter, M. (2020) 'Towards RL-Based Hydraulic Excavator Automation'. Great paper!

## Run the draw demo

Tested with **Isaac Lab 3.0.0 / Isaac Sim 6.2** on Linux, run with [uv](https://docs.astral.sh/uv/).
Clone this repository into `IsaacLab/scripts/Isaac-hydraulic-actuator` and run from the Isaac Lab root:

```bash
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller.py --mode draw
```

The first run downloads Isaac Sim (about 20 GB). Draw a stroke in the drawing window and the bucket edge
follows it; the speed slider sets the cruise speed. Draw mode holds the starting bucket angle, so the
window shades what the arm cannot reach, and rejected strokes say why.

Other modes: `--mode circle` drives a circle automatically, and `--mode benchmark --viz none` scores the
controller headless on held commands, 50 mm circles and lines, under nominal and perturbed valves
(results under `runs/controller_benchmark`). Pass `--checkpoint path/to/model_N.pt` to run your own policy.

## How good is it?

![Free-running booms model rollouts against recorded IMU angles](media/actuator_rollout.png)

Three 10-second windows from held-out recordings. The actuator MLP gets the recorded valve commands and
feeds back its own predictions, with **no measured-state correction** after the start.

| Held-out path error | 1 s | 10 s | 30 s |
| --- | ---: | ---: | ---: |
| `model_booms` (boom, arm, bucket) | 0.41° | 2.31° | 4.65° |
| `model_slew` | | 3.0° | |

Booms: mean boom/arm/bucket path error over 200 windows from 4 recordings the model never saw. Slew: mean
over 10-second windows of separate digging recordings with the arm moving. Errors are relative to
hobby-grade, uncalibrated ISM330 IMUs, not external ground truth.

## Included models

| Directory | What | Parameters |
| --- | --- | ---: |
| `models/model_booms` | Actuator MLP: boom, arm, bucket, carriage pitch (776/530/402/23/14, ReLU) | 815k |
| `models/model_booms_v5` | Older actuator MLP, used only as a second PPO training plant | 696k |
| `models/model_slew` | Slew MLP (64/64, tanh) | 6k |
| `models/controller` | PPO valve controller (actor 128/128, tanh, 20 Hz), the one running on the real machine | 40k |

Each actuator directory holds its weights, normalization arrays, metadata and a SHA-256 release manifest.
The controller's `controller_contract.json` pins the exact actuator and USD it was trained with, and its
`params/` holds the full training configuration.

## Train your own

**Actuator MLPs.** The dataset is on Hugging Face:
[eetmie/excavator-hydraulic-actuator](https://huggingface.co/datasets/eetmie/excavator-hydraulic-actuator).
From this repository's directory (about 300 MB):

```bash
uvx --from huggingface_hub hf download eetmie/excavator-hydraulic-actuator --repo-type dataset \
    --include dataset.json --include "training/*" --include "recordings/*slew*/imu.npz" \
    --local-dir dataset/complete_dataset

uv run --project ../.. python -m training.prepare --out runs/booms
uv run --project ../.. python -m training.train_booms train --out runs/booms --scratch
uv run --project ../.. python -m training.train_slew --out runs/slew
```

Slew training consumes the prepared recording/collection-group train/dev/test split (no per-chunk
temporal tail holdout). Checkpoint selection uses the separate dev split, whose chunks must be long
enough for 10 s free-run windows; the test split is counted and reported but not used for selection.

Booms acceptance requires an independent test split: prepare with `--test-groups`, and the split
manifest must declare `independent_test_available` with test chunk rows. Dev still selects the
training-time checkpoint, while acceptance is evaluated on test and both dev and test metrics are
recorded in `selection.json`. Without an independent test split, training still saves the candidate
for inspection but selects the frozen baseline unless `--allow_dev_only_acceptance` is passed to opt
into dev-based acceptance.

**PPO controller.** No simulator is launched: the frozen actuator MLPs are the plant, and 4096
environments run as batched Torch on the GPU. With no options, `train_controller.py` trains with the
exact settings of `models/controller` (about 45 minutes on a laptop GPU):

```bash
uv run --project ../.. python train_controller.py --run_name my_controller
```

Design choices that matter on the real machine:

- **Smooth valves.** CAPS action smoothness (Mysore et al. 2021) in the PPO loss, plus an L1 + L2 penalty on
  valve change per policy step, keeps valve travel low. Without them the policy dithers around the
  deadband and drives the actuator model far outside its data.
- **Two plants, hidden perturbations.** Half the environments run `model_booms`, half `model_booms_v5`, and
  each episode draws a valve gain (±10 %), offset (±0.02), 0–20 ms delays and sensor noise. The critic
  sees them; the policy does not.
- **Pivot tracking.** The policy tracks the bucket pivot, so bucket rotation does not disturb the linear
  motion; requests and errors are still at the bucket edge.
- **Position loop outside the policy.** Draw and circle modes command `v_ref + kp·(x_ref − x)` with
  `kp = 3`, as in Egli & Hutter (RA-L 2022).

## Repository layout

- `run_controller.py`: draw, circle and benchmark demo.
- `train_controller.py`, `hydraulic_controller/`: PPO environment, CAPS, plant, kinematics, policy loading.
- `training/`: dataset split (`prepare.py`) and the actuator MLP trainers.
- `actuators/`: MLP inference (`HydraulicActuatorNet`), NumPy and PyTorch only.
- `assets/`: self-contained excavator USDs.
- `tests/`: `uv run --project ../.. python -m pytest`.

Everything here is free-space motion in simulation; digging and contact forces are not modelled.
Development checks use `uvx pre-commit run --all-files`. License: [Apache-2.0](LICENSE). Files carrying an
Isaac Lab `SPDX-License-Identifier: BSD-3-Clause` header keep that license.
