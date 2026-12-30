# Guide

The long version of the [README](../README.md): training, playback, PID tuning, robot export and how the integration works.

## Train the end-effector controller

Step two of the [Egli & Hutter recipe](https://doi.org/10.3929/ethz-b-000487440):
a PPO policy tracks the bucket pivot's twist `(X, Z, bucket pitch rate)` and
outputs the three valve commands directly. Operators and trajectories still
request the cutting edge's pose or twist; rigid-body kinematics converts the
edge twist to the pivot before the governor and policy. This keeps bucket
rotation from competing with linear tracking inside the policy.
The selected actuator network is the plant, so training runs as batched
Torch on the GPU with no simulator (~75k steps/s with 4096 environments; a
1,500-iteration run takes about half an hour). From the Isaac Lab root:

```bash
uv run python scripts/Isaac-hydraulic-actuator/train_controller_v1.py --run_name my_run
```

Design choices, and the measurement behind each:

- **Pivot tracking internally.** New training uses the pivot for pose, twist,
  velocity-error observations and rewards. Draw, circle, gamepad and benchmarks
  share the same edge-to-pivot conversion; all path errors are scored at the edge.
  Tip tracking remains available for historical checkpoint replay and comparisons.
- **Carriage rocking is not tracked.** The tracked twist comes from the boom,
  arm and bucket joints only. Rocking cannot be driven by the valves, and the
  learned pitch channel rings far longer than the real carriage when started
  outside the recorded ±0.3° pitch range. Resets therefore start at pitch ≈ 0.
- **Valve chatter costs reward.** An L1 + L2 penalty on valve change per policy
  step keeps commands in the range seen in the recordings. Otherwise the policy
  learns to dither around the deadband and runs the actuator model far outside
  its data.
- **Commands match the data.** Recorded tip speeds are mostly 30–150 mm/s, and
  the valves barely move the arm below |u| ≈ 0.2–0.3. Commands span 10–120 mm/s,
  are held 1–3 s and slew at 0.25 m/s². A governor keeps them away from joint
  limits and self-collision (a cached lookup grid).
- **Hidden plant perturbations.** Each episode draws a valve gain (±10 %),
  offset (±0.02) and a 0–20 ms transport delay, plus observation noise. The
  critic sees them; the policy does not. Pass `--no_randomize` for a
  deterministic baseline.
- **Position loop outside the policy.** Draw and circle modes command
  `v_ref + kp·(x_ref − x)` with `kp = 3`, as in the RA-L paper.

### Run the draw demo

The default is the weekend pivot controller in `models/controller_pivot`, with
its exact actuator in `models/actuator_pivot`, so these commands work on a fresh
clone without training. Seed 42 was packaged without ranking seeds on benchmark
scores; its [provenance](../models/controller_pivot/provenance.json) records the source.
Keep training and execution at **20 Hz**, with 100 Hz hydraulic/sensor updates;
see the [rate comparison results](policy_rate_comparison.md).
They need RSL-RL,
which the Isaac Lab environment already includes. From the Isaac Lab root:

```bash
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller_v1.py --mode draw
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller_v1.py --mode circle --speed-mm-s 40
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller_v1.py --mode gamepad --speed-mm-s 60
```

If this repository is outside Isaac Lab, select the Isaac Lab uv project explicitly.
From this repository's directory in PowerShell (replace `$HOME/IsaacLab` if needed):

```powershell
uv run --project "$HOME/IsaacLab" --extra isaacsim python .\run_controller_v1.py --mode draw --viz kit
```

Use `--mode circle` for an automatic trajectory or `--mode gamepad` for stick
control. uv manages the environment; no activation or direct `.venv` Python
path is needed. Training commands use the same `--project` without the
`--extra isaacsim` option, because they do not launch the simulator.

Playback cruises at 30 mm/s unless `--speed-mm-s` is given. Pass
`--checkpoint path/to/model_N.pt` to run your own training run instead; the
console reports the benchmark's recommended speed when a benchmark matches the
checkpoint.

The benchmark runs held commands with reversals and stops, plus quintic-timed
circles and lines, under nominal and perturbed valves. Results go to CSV/JSON
and a figure under `runs/`:

```bash
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller_v1.py --mode benchmark --viz none
```

Draw mode holds the starting bucket angle, so only part of the drawing box is
reachable. The window shades the rest dark and turns a stroke red when it enters
that area. A rejected stroke keeps its reason on screen and in the console. Draw
and circle modes also show the planned path and the executed trace in the 3D
viewport.

Gamepad mode maps the left stick to tip X/Z velocity, right stick X to bucket
pitch rate, and B to reset. Everything here is free-space motion in simulation;
digging, contact and the real machine are not validated.

## Experiment with 2D soil

The standalone [`soil2d` prototype](../soil2d/README.md) runs a prescribed bucket
through a pile using CPU or CUDA MPM, with a viewer, reaction-force logs, CSV
trajectory replay and batched benchmarks. It needs no Isaac Sim. The soil is
experimental and is not coupled to the learned hydraulic actuator yet; see its
README for setup, model assumptions and the Newton comparison plan.

The [load-aware dynamics roadmap](load_aware_dynamics.md) covers ROS-bag
data collection and validation of response to external loads. Its
[force-coupling comparison](force_coupling_comparison.md) proposes offline
tests of PD tracking and analytical force-to-motion correction. These are
planned extensions for controller training, tuning and contact tasks; a VLA
training environment is one example consumer.

## Tune the robot's joint PID

The same plant can tune the classic controller on the real machine: the
boom/arm/bucket PIDs of [kaivuriprokkis](https://github.com/eetmie/kaivuriprokkis)
(`modules/pid.py`, ported 1:1 to batched Torch). All three tools read the gains
from a sibling `kaivuriprokkis` checkout (`--robot_repo`) and need no simulator:

```bash
uv run python scripts/Isaac-hydraulic-actuator/measure_speeds.py   # what the plant can reach at all
uv run python scripts/Isaac-hydraulic-actuator/replay_pid.py       # the robot's current gains
uv run python scripts/Isaac-hydraulic-actuator/tune_pid.py         # CMA-ES, writes a pid: YAML block
```

- `measure_speeds.py` maps the achievable tip speed per direction across the
  workspace, with deadband and flow sharing between joints. That is the ceiling
  for any controller.
- The replay runs the robot's own loop (DLS IK step, then PID, then valves) over
  joint steps, ramps and tip lines under the benchmark's valve perturbations.
  Lines the plant cannot follow are flagged rather than blamed on the gains.
- The tuner scores only those feasible lines, from HOME and three central poses,
  with measured IMU jitter, and mixes the mean with the worst plant. It writes
  before/after replays next to the tuned gains.

## Compare PID, MPC and the learned controller

```bash
uv run python scripts/Isaac-hydraulic-actuator/compare_controllers.py --pid_gains scripts/Isaac-hydraulic-actuator/runs/pid_tune/<run>/pid_gains.yaml
```

Runs the robot's PID, the tuned PID, the PPO valve policy and a sampling MPC
(MPPI on the actuator network, deadband-compensated, 20 Hz) on the same
feasible tip lines under every valve/speed perturbation. Each controller sees
only measured angles, rates and its own past commands, as on the robot. In
simulation the MLP and the MPC have an advantage the PID lacks: they were trained
on, or plan with, this very network.


## Robot integration

`export_robot_bundle.py native` exports pivot policies for the native robot
runtime, including actor weights, geometry, collision checks and reference cases
for command conversion, history, governor and inference parity. See
[robot deployment](robot_deployment.md) for the native export and runtime contract.
The legacy `learned_control` bundle exporter below supports tip policies only and
rejects pivot, lookahead and preference-conditioned policies. Actor-only
TorchScript export through `ControllerPolicy.export()` does not include the
surrounding command conversion or history/governor runtime.

The legacy robot implementation runs controllers with kaivuriprokkis
`learned_control` (see its README); it needs no copy of this repository.
`export_robot_bundle.py` writes a
self-contained bundle: TorchScript actor, geometry, collision grid, contract and
reference cases the robot replays at load. First generate a robot profile whose
arm geometry is the controller USD's (once per calibration), then export:

```bash
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/export_robot_bundle.py profile \
    --source_profile ../kaivuriprokkis/configuration_files/profiles/jetson --robot jetson_bucket \
    --out ../kaivuriprokkis/configuration_files/profiles/jetson_bucket
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/export_robot_bundle.py export \
    --checkpoint models/controller_v1/model_1798.pt --robot jetson_bucket \
    --out ../kaivuriprokkis/learned_control/bundles/controller_bucket
```

`tests/test_robot_parity.py` checks the robot copy (sibling checkout) against
the training code: kinematics, governor, observations, sensors, circle and PID.
Real-robot sessions are kept under `drive_logs/`.


## Included models

`models/controller_pivot` is the default pivot policy, trained across the selected
weekend actuator and the historical actuator; `models/actuator_pivot` pins its
primary plant. `models/actuator` and `models/controller_v1` retain the historical
actuator and tip-policy baselines, and `models/slew` is an independent slew
network. Historical policies require their original hash-pinned USD; a changed
asset is rejected. The historical actuator has **not** been retrained on the
complete dataset. New MLP and PPO runs write their own artifacts and contracts.

A controller checkpoint pins the exact actuator and USD it was trained with.
If either changes, train a new controller or use the original matching artifacts;
the loader checks those hashes. See [robot deployment](robot_deployment.md).

## How integration works

At each 0.01 s step, the network predicts a velocity increment:

```text
velocity_next = velocity + model(position, velocity_history, valve_history)
position_next = position + 0.01 * velocity_next
```

The actuator selects `direct` integration automatically. The learned joints are written
directly into simulation; their physical drives and carriage springs are disabled
so they do not fight the predicted motion. This demo models free motion and does
not provide a validated contact or digging-force response. Arm limits still apply,
and a held valve at an end stop cannot induce a learned rebound.

The assets include the tested target-drive gains: arm 2400 N·m/rad and
120 N·m·s/rad; slew 600 N·m/rad and 40 N·m·s/rad. The alternative `target`
integration route remains available for compatible three-joint models; the four-channel actuator requires
`direct`.

For direct Python use, only NumPy and PyTorch are needed. From the Isaac Lab root:

```python
import sys
import numpy as np

sys.path.insert(0, "scripts/Isaac-hydraulic-actuator")
from actuators import HydraulicActuatorNet

model = HydraulicActuatorNet("scripts/Isaac-hydraulic-actuator/models/actuator", sim_dt=0.01)
model.reset()
q = np.array([-0.5498, 1.2549, -0.7540, 0.0], dtype=np.float32)  # rad: boom, arm, bucket, pitch
v = np.zeros(4, dtype=np.float32)                              # rad/s
u = np.array([0.2, 0.0, 0.0], dtype=np.float32)                # valves: boom, arm, bucket
for _ in range(100):
    v = model.predict_velocity(q, v, u)
    q = q + model.dt * v
```

This minimal loop starts with zero command/velocity history and omits the demo's
joint-limit handling. Slew uses another `HydraulicActuatorNet` instance with
one position, one velocity and one valve channel.

## Dataset → actuator MLP → PPO

The recordings are on Hugging Face:
[eetmie/excavator-hydraulic-actuator](https://huggingface.co/datasets/eetmie/excavator-hydraulic-actuator).
Download them and train the MLPs as in the [README](../README.md#train-your-own). `training/data.py` loads the
chunks. Whole collection groups, which are driving sessions, are held out: one to pick the checkpoint and, for the
arm, one normal and one slow session to test it. `--dev` and `--test` choose others.

The MLPs predict velocity increments from position, measured gyro history and valve history. `--model` continues
from an existing model, `--evaluate` only scores one. A model directory can go straight to the PPO trainer; the
contract saved with the policy pins the model and the USD:

```bash
uv run --project ../.. python train_controller_v1.py --model runs/booms --run_name controller --set gyro_observations=true
```

PPO checkpoints are saved under `logs/rsl_rl/hydraulic_controller_v1/<time>_<run>/`.
Pass a resulting `model_<iteration>.pt` to `run_controller_v1.py --checkpoint` for
playback. Training a new model does not overwrite the packaged baselines.

The dataset is already processed. To check or rerun the IMU fusion:

```bash
uv run --project ../.. python -m training.offline_fusion audit
uv run --project ../.. python -m training.offline_fusion replay INPUT_IMU.npz OUTPUT_IMU.npz
```

The tool needs a host C compiler. See [the audit](offline_fusion_audit.md) for input units and the limits of
replaying 200 Hz recordings from the 416 Hz firmware.
