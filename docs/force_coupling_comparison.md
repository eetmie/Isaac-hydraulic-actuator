# Force coupling: comparison and simulation-only proof of concept

Proposed experiment for [load-aware hydraulic dynamics](load_aware_dynamics.md). Earlier position-target experiments reacted to collisions but had poor tracking accuracy. Compare improved PD tracking and analytical force-to-motion correction against recorded machine motion; neither formulation is presumed more accurate.

## Decision to test

Compare the improved existing PD-target route with an explicit force-to-motion correction around learned motion. Keep the unloaded direct MLP as a reference. A more complete effort-driven articulation and a learned residual are additional candidates if the first comparison exposes a need for them. Select using held-out real ROS bags and measured compute cost, not apparent realism in a viewport.

| Candidate | How load affects motion | Main question |
|---|---|---|
| Reference: direct MLP | No new force feedback | How accurate is the current free-motion model on these recordings? |
| A: improved PD targets | MLP supplies position and velocity references; an implicit drive and articulation respond to load | Can feedforward, effort limits and bounded target lag preserve free-motion accuracy while matching slowdown? |
| B: analytical load correction | Soil wrench becomes joint torque, which drives a small virtual mass/damping/stiffness model around MLP motion | Can an interpretable, inexpensive correction match loaded motion without an extra full articulation tracking loop? |
| Optional C: calibrated effort actuator | Effort/feedforward law plus rigid-body dynamics and applied soil wrench | Does a mechanical actuator model justify the extra calibration and solver work? |
| Optional D: learned residual | Frozen MLP plus a bounded learned correction conditioned on load | What remaining effects cannot be captured by the simpler fitted law? |

The initial experiment should prioritize A versus B. A manually calculated PD torque is not a separate physical hypothesis unless its effort law, limits, feedforward or state handling differ.

## What the existing code already supports

- [VelocityIntegratedActuator](../actuators/velocity_integrated_actuator.py) integrates a position reference and can also send velocity feedforward.
- [sim.py options](../sim.py) default to velocity feedforward and independent model reference history; legacy position-only and physical-state feedback remain selectable. These are useful ablations when investigating the historical inaccuracy.
- Position limits clamp accumulated references, but contact-induced tracking error can still grow while the bucket is blocked. Add an explicit bound/re-anchoring rule for reference lag, and measure release/catch-up motion.
- [Learned-carriage setup](../sim_common.py) currently requires direct integration. Both packaged arm plants contain learned carriage pitch. A PD comparison needs an intentional adapter; removing the guard alone is insufficient.
- [Robot gravity setup](../sim.py) disables physical gravity because its effect is embedded in the learned motion. A mechanical actuator comparison must decide how gravity is represented and compensated, and check link masses/inertias. Do not inherit this setting blindly or count gravity twice.

## Force and gain mathematics

First transform the soil-on-bucket wrench to the correct frame and origin, then compute generalized load `tau_L = J^T w`. Preserve the soil solver's CCW versus positive-Y convention and do not multiply its effective bucket width twice; see the mapping section in the soil plan.

### A: physical articulation driven by references

The drive law is conceptually:

```text
tau_act = clip(tau_ff + Kp * (q_ref - q) + Kd * (v_ref - v), effort_limits)
M(q) * dv/dt + h(q,v) = tau_act + tau_L
```

The existing articulation drive already turns position/velocity error into effort. Manually moving the same PD equation into Python does not identify the hydraulic force law. PhysX solves its drive implicitly; a torque computed once at the start of a tick is a different integration scheme and can be less stable at the same gains. Prefer the existing implicit drive for the baseline. [PhysX implicit-drive derivation](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_downloads/6acf3afb8f69452757e0e766b5a22978/implicitDrives.pdf).

Fit directional effort limits, reference lag bounds and gains using measured response. A one-joint starting parameterization is `Kp = I_eff * omega_n^2`, `Kd = 2*zeta*I_eff*omega_n` for a force/torque drive. This is a local spring-damper approximation; effective inertia varies with pose, and it does not establish real hydraulic stiffness. Acceleration-drive gains have different semantics. [NVIDIA articulation stability guidance](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.2/dev_guide/guides/articulation_stability_guide.html).

### B: analytical compliance around nominal learned motion

Let `q_ref, v_ref` be the nominal MLP motion and `delta_q, delta_v` be offsets caused by incremental external load. One candidate is:

```text
M_a * d(delta_v)/dt + D_a * delta_v + K_a * delta_q = tau_L
d(delta_q)/dt = delta_v
q = q_ref + delta_q
v = v_ref + delta_v
```

For joint angles in radians: virtual inertia is kg m^2, damping N m s/rad, and stiffness N m/rad. These are fitted effective response parameters, not automatically the actual hydraulic cylinder parameters or Isaac's numerical drive gains.

For step `dt`, backward Euler gives the proposed update:

```text
delta_v_next = solve(M_a/dt + D_a + dt*K_a,
                     tau_L + M_a*delta_v/dt - K_a*delta_q)
delta_q_next = delta_q + dt*delta_v_next
```

Start with positive diagonal inertia, nonnegative damping/stiffness and a bounded operating range; consider a coupled 3x3 response only if combined-joint data justify it. This is our proposed reduced model, not an implemented or calibrated hydraulic law. The implicit step improves the linear subproblem's numerical behavior; it does not guarantee stability of delayed soil coupling, saturation and changing parameters.

Zero load and zero offsets reproduce the nominal trajectory. After a loaded interval, finite stiffness pulls toward the nominal reference and can cause artificial catch-up. Test low/zero stiffness during valve-driven motion, a deliberately anchored hold state, bounded offset and controlled re-anchoring. Do not let a stopped machine retain an arbitrarily distant moving target. Decide separately whether payload can cause backdrive or whether the simplified model should stall; fit that behavior from stop/hold recordings.

**History ownership differs by architecture.** In this nominal-reference formulation, the MLP retains its nominal reference history; the downstream controller observes corrected physical motion. In the learned-residual formulation from the original plan, the MLP and residual consume corrected physical velocity history. These are separate candidates. Mixing their history rules without defining the recurrence can count load effects twice.

Only incremental external effects should enter the correction: for example soil resistance and added payload. The free-motion MLP already embeds the real robot's unloaded response. Apply each load once: as articulation effort for A/C, or as a motion correction for B/D, not both.

## Simulation-only proof of concept

All candidate fitting and comparison runs can be performed offline. Real recordings provide reference behavior; no live robot connection is needed during evaluation. Initial synthetic checks are possible before bags arrive, but cannot establish real-world accuracy.

### Phase 0 — contracts and no-load preservation

1. Pin the actuator/checkpoint, geometry, units, histories and ROS-bag schema.
2. Use 100 Hz learned updates. Hold the nominal reference through any faster physics substeps; do not call the learned model at the substep frequency.
3. First isolate arm response with the same prescribed/replayed carriage pitch for every candidate. Explicitly record this as an arm-only experiment. Full rocking prediction is a subsequent test; do not simultaneously prescribe learned rocking and generate a second physical rocking response.
4. Check no-load prediction, reset, finite rollout, force signs, effort saturation and timestep sensitivity. Score initial warmup separately.

### Phase 1 — identical input loads, to isolate the actuator

Use the same prescribed load pulses/ramps for all candidates: opposing motion, release, payload-equivalent loading and combined-axis cases. If real force measurements exist, replay them. Otherwise replay-derived soil forces are **model estimates**, not measured force labels.

The same time-varying load applied to different trajectories is an actuator sensitivity experiment. It is not yet a self-consistent digging simulation. Its value is identifying parameter sensitivity, stall/recovery behavior and computation cost without conflating actuator differences with soil evolution.

### Phase 2 — coupled digging with recorded commands

For each held-out ROS-bag trial:

1. Initialize robot pose, causal history and soil geometry from its initial state/heightmap. Configure the documented sand preparation and payload assumptions.
2. Replay the **actual applied valve commands** at their recorded times, including clipping, delays and releases. Use matching initial state and pre-roll for every candidate.
3. Let each simulated robot move freely according to its candidate dynamics. Drive its soil model with its own predicted bucket trajectory; feed the resulting wrench back causally on the documented update schedule.
4. Compare the predicted motion with the recorded joint/bucket motion. Do not overwrite predicted joints from recorded poses after initialization; that would hide rollout error. Keep one-step teacher-forced diagnostics separate and explicitly labeled.
5. Record each simulated experiment as a ROS bag with the same observations/actions plus diagnostic topics. Conversion to a downstream training format remains outside scope.

For separately simulated soil, begin with the most recent completed soil-step wrench and a known one-step delay; then test substepping or predictor/corrector coupling if delay sensitivity matters. At equal soil settings, A and B will generally generate different force histories because their trajectories differ. That is expected in this coupled phase.

Replay of recorded commands removes the live policy's reaction to simulation error. After choosing a promising actuator, run a separate closed-loop policy experiment with the same policy and observations to test robustness. Good command-replay fidelity alone does not prove controller transfer to the real machine; see [robot deployment](robot_deployment.md).

## What the real bags need to contain

Minimum: timestamped applied valves, measured angles and angular rates (including carriage pitch), raw/derived sensor health, calibration/TF, initial and evolving heightmap(s), images/depth where available, episode boundaries, sand preparation and payload annotations. Preserve raw time and arrival time when available. Use at least the full 0.6 s command-history pre-roll; 1-2 s is preferable.

Paired free motion and shallow/deep cutting with similar command patterns are particularly useful. Weighed loaded lifts separate payload from cutting resistance. Include releases, ordinary stop/hold and withdrawal. Force/pressure measurements improve identification but are not required to compare prediction of measured motion. Without them, force scale and response gain can be confounded; report fitted effective response, not a uniquely recovered physical stiffness.

Fit on complete trials, then evaluate untouched trials/sessions and at least one held-out load/depth condition. Keep model selection and final evaluation separate. The original recording pilot remains a reasonable starting batch, not a guaranteed sufficient sample size.

## Outputs and selection criteria

For every candidate, store configuration/source/model hashes, fitted parameters, simulation ROS bags and a summary containing:

- Free-motion error and loaded joint/tip trajectory error over short and full-stroke rollouts.
- Speed reduction, stall onset, stop distance/time, hold drift, and recovery/catch-up after release.
- Payload lifting and combined-joint behavior; rocking scored separately at first.
- Saturation, limit events, numerical failures, and sensitivity to timestep/load scale.
- Matched warmed compute timing, then end-to-end timing with identical soil, sensing and ROS-bag recording.

A diagonal analytical update or a 3x3 solve should be inexpensive relative to a full soil solver; this is an operation-count expectation, not a measured result. Additional physics substeps, contacts and host/device synchronization can dominate the physical-articulation candidate. Benchmark both at the same sensor/soil quality and acceptable prediction error before choosing.

First useful deliverable: the same bag trial replayed through the current MLP, improved PD and analytical correction, with overlaid actual/predicted motion and a runtime table. No candidate is presumed more accurate until this comparison is run.
