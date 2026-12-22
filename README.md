# Learned hydraulic actuators for Isaac Lab

Small MLPs that make a simulated excavator move like the real one. They are trained on recordings of a small hydraulic
excavator: valve commands in, joint motion out. On top of them runs a learned controller that works the valves so the
bucket follows any path you draw.

This is the development branch. For just the demo, see [main](https://github.com/eetmie/Isaac-hydraulic-actuator).
The models are the same.

Idea from Egli, P. and Hutter, M. (2020) 'Towards RL-Based Hydraulic Excavator Automation'. Great paper!

## Try it

You need Linux, [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0.0 and [uv](https://docs.astral.sh/uv/).
From the Isaac Lab folder:

```bash
git clone https://github.com/eetmie/Isaac-hydraulic-actuator scripts/Isaac-hydraulic-actuator
git -C scripts/Isaac-hydraulic-actuator checkout dev
uv run --extra isaacsim python scripts/Isaac-hydraulic-actuator/run_controller.py --mode draw
```

Draw a stroke and the bucket edge follows it, the slider sets the speed. `--mode circle` just drives circles.
The first run downloads Isaac Sim, about 20 GB.

Or let it dig. This one runs in Newton, no Isaac Sim needed:

```bash
uv run python scripts/Isaac-hydraulic-actuator/run_digging.py
```

![The excavator scooping loam, with the requested and actual path](media/digging.png)

## How good are the MLPs?

![Predicted and recorded joint angles over 10 s](media/actuator_rollout.png)

| model | network | parameters | 1 s | 10 s | 30 s |
| --- | --- | ---: | ---: | ---: | ---: |
| boom, arm, bucket: normal operation | 256/256 ELU | 126k | 0.5° | 2.4° | 4.6° |
| boom, arm, bucket: slow motion | same model | | 0.4° | 3.2° | 6.9° |
| slew | 64/64 tanh | 6k | 0.4° | 2.6° | 5.9° |

Mean joint angle error on recordings that were not used for training. The MLP only sees the valve commands and its own
predictions, never the real angles, so the error grows with time. The IMUs on the machine are hobby grade, so some
of the error is theirs. The slew number is a bit optimistic: only three recordings have slewing in them, so the same
one also picked the checkpoint.

The valves are cheap toy valves. In the recordings the joints barely move below about 30 % command and gain little speed
above 60 %, and they slow each other down when they move together, since they share one pump. So the controller rarely
has a reason to open a valve much further than 50 %.

## And the controller?

![Path and speed on a circle, PID and learned controller](media/controller_circle.png)

| circles at 30 / 40 / 50 mm/s | learned controller | joint PID |
| --- | ---: | ---: |
| speed ripple | 24 / 21 / 21 % | 42 / 45 / 50 % |
| path error | 3.0 / 4.0 / 5.5 mm | 5.7 / 8.6 / 10.0 mm |
| largest bucket angle error | 1.6 / 2.0 / 2.5° | 3.6 / 4.9 / 6.0° |
| valve travel per second | 0.7 / 0.9 / 1.1 | 0.7 / 1.0 / 1.3 |

In simulation, with random delays, valve and sensor errors and kicks. Speed ripple is how much the speed wobbles around
the requested one. Below 30 mm/s it gets jerkier, much like the real machine does.

It works on the real machine too, and about as well as the simulation says:

| circles, real / simulated | speed ripple | path error |
| --- | ---: | ---: |
| 20 mm/s | 30 / 33 % | 3.4 / 3.6 mm |
| 40 mm/s | 23 / 21 % | 4.2 / 4.0 mm |

That is about a minute of driving at each speed, measured with the machine's own IMUs.

Get the same numbers without starting the simulator:

```bash
uv run python scripts/Isaac-hydraulic-actuator/run_controller.py --mode benchmark   # add --pid for the PID
```

## Digging

`run_digging.py` scoops random soil over and over: new soil, new surface, new path every time. The viewer plots the
requested and the actual path, the error, and how hard the soil pushes. `--headless --scoops 20` just prints the numbers.

| the same 20 scoops at 40 mm/s | learned controller | joint PID (`--pid`) |
| --- | ---: | ---: |
| mean path error | 2.0 mm | 5.3 mm |
| largest path error | 14 mm | 32 mm |
| stopped by the soil | 1 | 6 |

Neither has seen soil before. The path is a normal digging cycle, penetrate, drag, close and lift, with the shape rules
from [Yang et al.](https://arxiv.org/abs/2010.14038) and
[Terenzi and Hutter](https://arxiv.org/abs/2308.11478), and sizes from our recorded scoops.

The soil is simulated (MPM), but the MLPs know nothing about forces. So the push of the soil slows the joints with a
simple valve formula. It was first tuned until they slow down and stick about as often as in our real digging; the table
is from then. The joints are now 1.6 times as strong, so that most scoops finish. Good for watching
how the controller handles contact, not for measuring digging forces.

It needs an NVIDIA GPU and about 1 GB of its memory. On an RTX 5080 a 20 ms soil step
takes 5 ms. The side panel shows if yours keeps up with real time. If not, try `--cell-mm 20`: 60 % fewer particles,
but the soil gets a bit stiffer.

The idea comes from [sand_teleop](https://github.com/AI-MaSi/IsaacSim/tree/main/IsaacLab/sand_teleop).

## Train your own

Everything here was trained with these commands on the public
[dataset](https://huggingface.co/datasets/eetmie/excavator-hydraulic-actuator). Run them from this repo's folder.

**1. Get the data**, about 300 MB:

```bash
uvx --from huggingface_hub hf download eetmie/excavator-hydraulic-actuator --repo-type dataset \
    --include dataset.json --include "training/*" --include "recordings/*slew*/imu.npz" \
    --local-dir dataset/complete_dataset
```

**2. Train the MLPs**, about 15 minutes for the arm and a few for slew on an RTX 5080:

```bash
uv run --project ../.. python -m training.prepare --out runs/booms
uv run --project ../.. python -m training.train_booms train --out runs/booms

uv run --project ../.. python -m training.prepare --out runs/slew_data --dev-groups robot:1797853211300375-872133
uv run --project ../.. python -m training.train_slew --out runs/slew
```

**3. Train the controller**, about half an hour:

```bash
uv run --project ../.. python train_controller.py --name my_controller --set model=runs/booms/model
```

Got recordings of the controller on the real machine? `prepare --live DIR...` adds folders with a `ticks.csv`.
`training/dataset_add.py` adds recordings from the robot's `kaivuri-*-collect` programs to the dataset.

No simulator needed for the controller either. The MLP is differentiable, so the controller learns by backpropagating straight through it,
which gave smoother motion than PPO. PPO is still there: `--method ppo`. Any setting can be changed with `--set`,
for example `--set policy_hz=50 disturbances.valve_delay_s=0.06`.

## Layout

```
run_controller.py       draw and circle demo, benchmark
run_digging.py          digging demo
train_controller.py     controller training, with hydraulic_controller/
training/               dataset split and MLP training
actuators/              MLP inference, only needs NumPy and PyTorch
models/                 the released MLPs and the controller
assets/                 excavator USDs
export_controller.py    writes the controller for the robot's kaivuri-policy-collect
tests/                  uv run --project ../.. python -m pytest
```

The older stuff still works, but uses the previous controllers (`hydraulic_controller_v1/`):

```
run_controller_v1.py, train_controller_v1.py   the old PPO controllers
export_robot_bundle.py                         robot export for them
replay_pid.py, tune_pid.py, measure_speeds.py  robot PID
compare_controllers.py                         PID vs MPC vs MLP
sim.py                                         gamepad demo
drive_logs/                                    real robot sessions
soil2d/                                        2D soil prototype, not coupled yet
docs/                                          guide.md, robot_deployment.md and plans for load effects
```

The MLPs are free-space motion only, they know nothing about digging forces.

## License

Code: [Apache-2.0](LICENSE). Files with an Isaac Lab BSD-3-Clause header keep that license.
