# Load-aware hydraulic dynamics

Status: proposed extension to the current free-motion plant. Compare PD tracking and analytical force-to-motion correction against recorded machine motion before selecting a formulation. Preserve unloaded behavior while adding controllable response to external loads.

The plant supports controller training, PID/MPC tuning, contact-task evaluation and visual policy training. The learned dynamics model predicts machine motion; a policy or controller trained against it produces commands for the real machine. Runtime-contract parity and hardware validation remain separate requirements, described in [robot deployment](robot_deployment.md). Command-replay accuracy alone does not establish controller transfer.

## Known gap: the controller does not fight when stuck (2026-12-22)

In the digging demo (`run_digging.py`, branch `digging-demo`), the released 20 Hz controller does not push harder once the soil holds it. In a stalled loam scoop (seed 0, scoop 2) the boom and bucket had no speed left, yet the commands stayed at about 20 % boom, -5 % arm and 47 % bucket for some 7 s, until the scoop gave up. This is one inspected scoop, not a statistic.

Likely reasons:

- It was trained without soil: `contact` is not among the disturbances in `models/controller/config.yaml`.
- It has no integral term or long memory. The position error it sees is capped at 29 mm (`gap_limit`) and its history covers 0.6 s, so a stuck arm soon gives constant inputs and with them a constant command.

Before retraining:

- The optional `contact` disturbance exists, but the commit that added it (`c72b3e8`) notes that training with it gained too little. More of the same may not be enough; an error integral or time-stuck input, or a longer history, is worth trying.
- The demo cannot reward fighting at a full stall: its load model sets the joint speed to zero whatever the command. Force has to depend on the valve command before a harder push can free the bucket there.
- Pushing harder is not always right. Backing off or lifting out are alternatives, and the machine's pressure limits are not known.

## Recommendation

Keep the existing pretrained hydraulic model as the baseline. First compare **improved PD tracking** with an **analytical force-to-motion correction**, using identical real ROS-bag trials. The full [force-coupling comparison and simulation-only proof of concept](force_coupling_comparison.md) defines that experiment, including gain mathematics, reference windup, gravity/rocking ownership and staged validation. Neither candidate is presumed more accurate.

The bounded **load-conditioned residual MLP** described below remains a follow-up if a fitted analytical response misses important effects. Start with tunable resistance/slowdown, then fit its parameters or a small residual using recordings of this machine digging this sand. The first objective is useful differences between free motion, shallow cutting, deeper cutting, loaded lifting, stopping, and unloading; accurate force reconstruction is not a prerequisite.

Make `load_strength=0` reproduce the existing plant, `1` mean the fitted condition, and use a bounded range around `1` for simulation variation. Keep resistance, carried payload and hydraulic flow competition separate enough to tune and inspect. A single arbitrary speed multiplier can demonstrate the seam, but cannot distinguish a full bucket from a difficult cut.

ROS bags are the canonical recording artifact. Preserve synchronized sensor, motion and applied-command streams; add images and heightmaps for tasks that use them. Conversion to a policy-specific training format is outside this dynamics plan.

## What already exists

| Component | Existing contract | Consequence |
|---|---|---|
| `models/actuator_pivot` | 100 Hz; four motion channels `[boom, arm, bucket, carriage pitch]`; three valves; 0.4 s velocity history and 0.6 s valve history | Reuse weights and causal history layout; do not retrain the whole system first |
| `HydraulicPlant.step` | Predict velocity, clamp/guard, integrate joint position; no load input | Define a load-input seam and choose reference versus corrected-state history explicitly for each candidate |
| `soil2d.Soil` | Batched 2D MPM, `step(pose, twist)`, reaction wrench | Can supply a simulated load proxy; force magnitude is not yet calibrated |
| Pivot controller | 20 Hz actor, 100 Hz sensor history; currently no force input | It can initially react to changed measured motion without an input-schema change; retraining/randomization must subsequently expose it to loaded dynamics |

Sources: [plant implementation](../hydraulic_controller_v1/core.py), [actuator metadata](../models/actuator_pivot/model_meta.json), [soil interface](../soil2d/solver.py).

## Stage 1: controllable load response, before fitting data

Build one simulation-only load adapter with a traceable input/output contract:

```text
measured simulated q/v and valve history -> frozen free-motion MLP -> v_free
soil wrench / payload / contact state  -> load features            -> correction
v_next = bounded(v_free + correction)
q_next = joint_limit_guard(q + 0.01 * v_next)
```

For the first demonstration, use a smooth nonnegative attenuation for the three actuated arm channels. Estimate opposing load from joint-load sign relative to intended motion, normalize by fitted load scales, and attenuate `v_free` toward zero as resistance increases. Near zero velocity, use a hysteretic intended-motion direction from recent valve demand/model prediction rather than dividing by velocity. Give high resistance an explicit soft stall region and a bounded release time. Do not make sudden resistance changes create a velocity impulse. Keep the unmodified carriage-pitch prediction initially and label that limitation.

This heuristic models slowed motion and stalls, not contact mechanics, rebound or load-induced drift. Supporting soil forces, payload gravity and release can do work on the robot; do not apply a blanket "all contact must oppose every joint" rule to the later learned model. Start with resistance-only behavior, then add a separate payload effect when loaded-lift data exist.

Expose a few interpretable knobs: resistance strength, three directional load scales, onset/release time, payload scale, and shared-flow sensitivity. Fit these before increasing network capacity. Preserve existing valve delay/deadband histories. A bound on corrective velocity or acceleration is a numerical guard, not a physical torque limit.

## Optional follow-up: fit a small residual using the bags

Use the current MLP, frozen, on causal **actual** velocity histories. Train a compact residual (for example two 64-unit hidden layers as an initial engineering choice) to predict the next-velocity error. Inputs should contain q, the current/recent velocities and all three valve histories, the nominal prediction, and load features. One shared network sees all three joints so it can represent simultaneous boom/arm/bucket motion and shared hydraulic effects.

One candidate form is:

```text
v0 = F_frozen(history)
delta = residual_bound * tanh(G(history, load) - G(history, zero_load))
v_next = v0 + load_strength * delta
```

The subtraction anchors the residual to zero when the entire load state/history is zero. Keep limits on final velocity and change per tick; test the stop behavior explicitly. Train on the same discrete 10 ms transition used at runtime, not an uncalibrated acceleration equation. Start by correcting only the arm channels. Add a bounded carriage-pitch correction only if loaded rocking errors matter in held-out recordings; the current fourth output already contains learned rocking, so a second mechanical rocking model could double-count it.

**Important recurrence change:** `HydraulicPlant.speed_scale` currently retains an unscaled `_v_model` history for its intended speed-randomization semantics. A learned load correction must use the corrected physical velocity as its subsequent input when trained from measured loaded histories. Do not merely change `speed_scale` every tick while leaving an imaginary unloaded velocity hidden in the model. Keep load adaptation and existing domain perturbation semantics separate, and use `MeasuredHistory` for controller observations. [Current history handling](../hydraulic_controller_v1/core.py).

Fit one-step prediction first, then short rollout losses (e.g. 0.1, 0.5 and 1 s) with real startup histories. Evaluate complete open-loop digging strokes; a small one-step residual error can still drift badly over seconds. Version the combined model and load feature normalization independently of the original released weights.

## Load features without installing force sensors

The minimum viable fit predicts **motion under a load proxy**, not true forces. Use features obtainable consistently from simulated or recorded geometry: penetration relative to the current heightmap, bucket angle, insertion/cutting direction, swept area/depth, contact flag, approximate bucket fill and recent load proxy. Include confidence/validity for incomplete maps. Preserve history through contact exit because material may remain in the bucket.

Replay the measured bucket trajectory through `soil2d` offline to produce candidate reaction features. This uses the observed initial terrain and actual bucket motion; it must not use future motion to build a feature presented as available at the start of a prediction interval. Store replay settings, frame/origin transform and force scale with the derived stream. These wrenches are simulated estimates, not ground-truth force labels. A simpler penetration/speed proxy should remain a baseline: it may generalize better than a poorly scaled detailed force estimate.

Without measured force, soil stiffness/force scale and hydraulic sensitivity are confounded: many parameter pairs can explain the same slowdown. Fix a plausible soil scale and fit motion response, or fit a deliberately dimensionless resistance index. Do not simultaneously optimize arbitrary soil and hydraulic force parameters and claim their values are physically identified.

Weigh the material emptied from each completed scoop into a tared container. This cheaply anchors payload mass and lets loaded lifts be separated from in-ground resistance. A final scoop weight is a training label/summary, **not** a causal input for earlier timesteps. Optional chamber pressures, supply pressure or motor/pump electrical measurements improve load interpretation if already accessible, but the first dataset need not wait for them. Cylinder pressure-to-load conversion additionally needs piston areas, geometry and friction/inertia treatment; pressure alone is not a direct bucket-force measurement.

The residual is a **simulation plant component** and does not need to run on the real robot: the real robot supplies its own dynamics. A deployed controller that uses new load features needs a causal estimator for them. Perfect simulated wrench/fill can remain plant or privileged-training inputs. Forward-model reuse in a deployed model-based controller is a separate integration choice.

## Exact soil-to-arm mapping

`Soil.wrench()` reports `[Fx, Fz, torque_ccw]` on the bucket, in N/Nm, averaged over the completed soil frame and taken about its bucket origin. Positive soil rotation is CCW in the XZ plot, equivalent to **negative world Y**. Effective width is already included in the result; do not multiply by bucket width again. [Declared convention](../soil2d/README.md).

1. Establish a rigid transform from the soil bucket origin and profile to the actual CAD bucket. The supplied soil2d bucket is an illustrative profile; replace/align it to this robot's traced bucket before fitting. Angle conversion includes this fixed profile offset as well as the sign change.
2. Express force in the same arm plane/frame as the Jacobian. For nonzero slew, rotate world force/terrain into that plane; the current planar controller assumes fixed slew. Start validation at fixed heading.
3. Convert moment sign: `My_at_origin = -torque_ccw`.
4. If the Jacobian refers to point `p` (tip or pivot) instead of soil origin `o`, shift moment: `M_p = M_o + (o-p) cross F`. Its Y component is `My_p = -torque_ccw + (oz-pz)*Fx - (ox-px)*Fz`.
5. Compute `tau = J_p.T @ [Fx, Fz, My_p]`. The returned four-column Jacobian includes carriage pitch. Use the first three loads for the initial arm correction; retain the fourth for diagnostics and later rocking work. [Jacobian convention](../hydraulic_controller_v1/kinematics.py).

Verify with independent virtual-work checks: `tau dot qdot` equals `wrench dot tip_twist`; shifting the reference point leaves joint loads unchanged; a known downward payload gives the expected gravitational moment. Include pure force, pure torque and nonzero bucket offsets. Do not feed torque about the soil origin directly to the tip Jacobian.

## Causal coupling and performance

For the first coupled implementation, set soil `frame_dt=0.01` with its existing `dt=0.0005` (20 substeps), retaining both hydraulic and load histories at 100 Hz. At tick t, use the latest completed wrench to predict the next robot motion, advance soil over that actual bucket displacement, and use its new mean wrench on the following tick. Compute bucket twist from the start/end poses with continuous angles. This is an explicit, one-tick-delayed coupling; bound/filter its response and compare step sizes before treating it as stable. Do not step the soil repeatedly while iterating a robot prediction unless a proper state rollback exists.

The existing default soil frame is 20 ms. Holding its wrench for two hydraulic ticks is a possible throughput option after comparing penetration, contact onset and stall behavior against the 10 ms version. Rendering and map publication have their own clocks. Record the load sample's acquisition/availability times and age.

Keep correction and history operations batched on the GPU. Current `Soil.step` accepts NumPy and `wrench()` calls `.numpy()`, so a device-array adapter is needed before many-environment training; share the impulse buffer and divide by `frame_dt` on device. Reuse CUDA graphs, avoid a CPU transfer for every environment/tick, and time soil, network, state coupling, sensing and recording separately. A small residual should be cheap compared with soil and rendering, but measure rather than assume.

If full soil2d is still too expensive for large batched training or data collection, fit a compact load surrogate to its traces plus measured motion response and retain full soil for selected validation. Use coherent per-episode/region parameters, not independent random load every tick. Otherwise the policy learns jitter rather than terrain response.

## First recording session: concrete pilot

The following is a proposed **pilot budget**, not an established sample-complexity requirement. Inspect coverage/error after this batch before collecting more.

| Block | Suggested pilot | What it separates |
|---|---|---|
| Free motion | 5-10 min warm-machine motions, each arm axis in both directions, combined motions, command releases | Baseline error, temperature/session shift, hydraulic delays and shared flow |
| Loaded lifting | Empty + two or three weighed payload amounts; 3 repeats at two reaches | Payload vs cutting resistance and direction dependence |
| Controlled cuts | 3 depths × 2 speeds × 2 bucket angles × 3 repeats = 36 short strokes | Depth, rate, orientation and repetition variability |
| Combined digs | About 10-15 complete penetrate/curl/lift/hold/dump cycles | Coupled valves, retention, contact exit and release |
| Recovery | Several ordinary stop/reverse/withdraw cases under moderate contact | Stall recovery and neutral response; do not deliberately overload the machine |

Include loose freshly leveled sand and repeatedly worked sand; record preparation, approximate moisture condition and depth, since the same sand can have different packing. Reset/level between designated repeated trials and explicitly mark trials that reuse disturbed terrain. Keep one entire session/day and one depth/angle combination untouched for evaluation. End with a short free-motion repeat to detect drift over the session.

Record **ROS bags** containing raw IMU/gyro packets where available, derived joint angles/rates including carriage pitch, actual applied valve commands/PWM after limiting, requested operator/controller commands, healthy/stale flags, acquisition timestamps and receipt timestamps, depth/images, sensor-derived heightmaps, calibrated transforms, episode/reset/contact annotations, and payload weights. Use existing topic names where present; add a small versioned diagnostics message for new fields rather than relying on CSV side channels. Store model/config/calibration/firmware hashes and joystick deadband/scaling in bag metadata or a companion immutable manifest.

The 100 Hz model input at t uses the latest complete sensor packet available by t and the command actually applied during the relevant interval. Record command issue/application distinction when possible. Do not nearest-neighbor join to a future packet or use centered smoothing as a causal input. Preserve raw streams and dropout masks; reject/resegment discontinuities and warm the model with at least its full 0.6 s command history. Prefer 1-2 s pre-roll and a neutral tail around each trial. Camera/map rates need not be 100 Hz; associate each sample with its timestamp and age. Heightmaps are essential context here, not a substitute for synchronized proprioception.

## Acceptance gates

1. **Identity:** load disabled reproduces the pinned baseline; empty/no-contact cases do not materially degrade. Test full histories and reset, not just isolated states.
2. **Useful response:** increasing controlled resistance gives slower forward progress/stall where expected; removal recovers smoothly. Loaded lifting and unloaded motion differ in the direction seen in bags. Report behavior by trial class, not a single pooled RMSE.
3. **Held-out motion:** compare baseline, tuned attenuation and residual on per-joint velocity error and 0.1/0.5/1/5 s position rollouts; report stop-distance/time, stall detection/recovery, bucket-tip path, and carriage motion separately. Split entire trials/sessions before making overlapping windows or normalizers.
4. **Numerical behavior:** finite long rollouts, no unexplained neutral drift, limited transitions on force onset/release, independent batched histories, no reset leakage, and invariance of wrench-to-load mapping under reference-point changes.
5. **Controller robustness:** test the unchanged pivot controller against the fitted plant, then retrain/randomize only if it needs adaptation. Evaluate on held-out learned load models/parameter ranges and ultimately actual recorded or measured machine behavior; success on the training model is insufficient.
6. **Performance:** report warmed p50/p95/p99 and environments × simulated seconds per wall second for 1/8/32 environments, plus the actual collection cost including sensing and bag recording. Current-machine slowness is not a blocker; it identifies the next optimization.

## Example: VLA training environment

A camera-and-heightmap environment such as `sim-scratchpad` is one consumer of the loaded plant. It can generate ROS-bag demonstrations or support policy training using the same action semantics as deployment. Heightmaps have already been useful in the Newton + SmolVLA experiment; preserve their frame, encoding, missing-cell convention and timing when transferring. The hydraulic project owns motion/load response; the environment owns task logic, cameras, observation processing and episode recording. Its visual PBD soil currently prescribes bucket motion and does not provide calibrated reaction forces.

This use case does not require coupling the hydraulic model to a particular VLA architecture or dataset converter. Evaluate the plant independently with command replay, then evaluate the controller or VLA with its real runtime contract.

## Research and design basis

- Egli & Hutter use a measured hydraulic dynamics model for excavator tracking, supporting reuse of the existing learned machine model rather than requiring a full hydraulic circuit simulator. This does not establish load calibration for this robot. [A General Approach for the Automation of Hydraulic Excavator Arms Using Reinforcement Learning](https://www.research-collection.ethz.ch/entities/publication/1eac0d1e-5ff5-4d6f-a2c6-cf6da894db31).
- Egli et al. demonstrate excavation with randomized soil parameters and adaptation through proprioception. This supports prioritizing plausible variability and observed response over exact identification of every soil parameter; their full-size-machine result is not evidence of performance on this robot. [Soil-Adaptive Excavation Using Reinforcement Learning](https://www.research-collection.ethz.ch/entities/publication/d126621d-6d1b-42c5-870c-bd69dd6195a4).
- Semi-parametric model learning has been evaluated as a way to combine a prior with learned model correction. The proposed frozen-MLP residual is our engineering adaptation, not a reproduction of that paper's inverse-dynamics methods. [Comparing Semi-Parametric Model Learning Algorithms for Dynamic Model Estimation in Robotics](https://arxiv.org/abs/1906.11909).
- Werner et al. use GPU-parallel MPM, material state and a calibrated machine interface for cross-machine soil manipulation. That supports maintaining the distinction between soil/task representation and machine response; their controller/solver is not claimed to be implemented here. [Size Doesn't Matter: Material-State Reinforcement Learning for Excavator Transferable Soil Manipulation](https://arxiv.org/abs/2609.12677).

The equations, pilot size, residual architecture and staged gates above are recommendations derived for this codebase. They remain to be implemented and tested. First useful deliverable: synchronized same-sand ROS bags plus a replayable benchmark showing where the current free-motion model overpredicts speed, then a load knob that reproduces the observed slowdown without damaging no-load behavior.
