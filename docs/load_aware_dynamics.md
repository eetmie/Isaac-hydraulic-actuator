# Load-aware hydraulic dynamics

Status: `LoadGate` is implemented in the plant ([`core.py`](../hydraulic_controller/core.py)) and unit-tested.
Its parameters are not fitted to the machine yet, and neither the PPO environment nor Isaac playback sets
`plant.load` yet.

The actuator MLP was trained on free motion only, and it stays frozen: it holds the real machine's behaviour.
External load acts **outside** the network, as a bounded speed factor per arm joint:

```text
tau_L = J(q)^T w                                     # bucket wrench -> boom/arm/bucket load [N m]
rho*  = clip(-tau_L * tanh(v_free / eps) / tau_stall[joint, direction], 1 - max_boost^2, 1)
rho   = max(rho*, rho + dt/(lag + dt) * (rho* - rho))   # rises at once, releases over `lag`
v     = sqrt(1 - rho) * speed_scale * v_free          # orifice flow: sqrt(supply - load pressure)
q    += dt * v
```

- **Free history:** the network keeps its own free velocity `v_free` as its velocity history. It receives the
  physical `q`.
- **Observations:** they use the physical velocity (`HydraulicPlant.velocity_history`).
- **Parameters:** stall torque per joint and direction, `lag`, and `max_boost` for loads that aid the motion.
  They live on `plant.load_gate` and are randomized per episode like `deadband.ticks`.
- **Carriage pitch:** not gated.
- **Identity:** an infinite stall (the default) or a zero load gives exactly the free plant, bit for bit. This
  is tested in `tests/test_load_gate.py` and was checked on the GPU against the previous plant over
  4096 envs × 20 s.

## Why this form

A valve meters flow through an orifice, so joint speed falls as `sqrt(1 - load/stall)` and stops at relief
pressure ([Nan & Hutter 2024](https://doi.org/10.3929/ethz-b-000667484) eq. 1;
[Werner et al. 2026](https://arxiv.org/abs/2605.09465) calibrate the same law by stalling the tool in the
ground). The construction has these properties:

- **Bounded speed:** for any finite load, speed stays within `[0, max_boost] × speed_scale × v_free`.
- **Fails loudly:** a non-finite load, a stall ≤ 0 or NaN, `lag` < 0 or `max_boost` < 1 raises `ValueError`.
  Nothing is silently repaired. This check costs one GPU sync per tick.
- **No windup:** the position is always physical.
- **Bounded release:** release follows a bounded ramp.
- **Stays in the training data:** the network never leaves its free-motion velocity and valve inputs. This
  relies on `hist_q == 1` (true for both released actuators); with a longer angle history, a stalled angle
  history would contradict the free velocity history.

### Experiments (2026-12-01, `models/actuator_pivot`)

**Whose velocity history the network sees.** Two variants were run offline in torch: valve open and joint
blocked for 2 s, then released, over 54 pose/joint/valve cases.

- **Network fed the physical velocity:** it believes in the stall, and partial loads compound. A load that
  should allow 50 % speed collapses to about 7 %, because the network leans on its own history.
- **Network keeps its free history:** it stays in distribution. Its release is bounded by the gate's lag.

**Old route: MLP velocity → integrated target → PhysX PD drive.** This was run in Isaac Sim on the 200
held-out windows, with the arm drive at K=2400 and D=120:

- **Free space:** tracking costs almost nothing, 4.20° vs 4.20° path error at 30 s with sim clamps. Link
  inertias are tiny and gravity is off.
- **Network fed measured joint state:** worse, 4.26°. At K=24 it reaches 7.05°. At K=24000 it is unstable
  (pre-clamp 29.8 rad/s).
- **Against a box:** the reference winds up about 10° and the uncommanded arm folds about 60°. Drive torques
  are unbounded (the USD sets no effort limits).
- **Measured-state variant in contact:** chatter at zero valve, and an 80 rad/s break-free at K=24000.

**GPU stress sweep.** 16384 episodes × 20 s, 43 s wall time on an RTX 5070 laptop GPU, 5.3 ms per 100 Hz
tick for all 16384 environments.

Setup:

- **Poses:** uniform over the full joint range, not only digging poses.
- **Valves:** random piecewise-constant valves.
- **Gate parameters:** stall ×0.6–1.4 per joint and direction, `lag` 10–100 ms, `max_boost` 1–1.3.
- **Load magnitudes:** 0.05–5× stall.
- **Load kinds:** steps, ramps, 1–50 Hz on/off chatter, payloads, penalty walls with friction
  (stall depth 0.1–50 mm), and 1e6 spikes. The sweep also injected inf/NaN loads; those now raise
  instead.

Ratios below are against the free plant, with the same valves and starting pose.

| Plant | Non-finite | Peak accel p99 | Release peak | Network input beyond free range | Speed at 30–70 % stall (√-law expects 0.73) |
|---|---:|---:|---:|---:|---:|
| Gate (network keeps free history) | 0 | 1.00 | ≤ 0.97 | 0 episodes | 0.74 |
| Gate, network fed physical velocity | 0 | ≤ 1.29 | ≤ 1.36 | 780 episodes | 0.29 (collapse) |

**Neutral drift** with all valves closed is 0.0005 rad/s, the same as the free plant.

**Walls:**

- **Stiff walls** (stall depth 0.1–1 mm) are penetrated 1.7 mm at p50 and 7.5 mm at p99, about one tick of
  travel.
- **Lagged pressure rise:** with it, the joints coasted into the wall for the whole lag, 12 mm at p50
  regardless of stiffness. The attack is therefore instant.
- **Grazing motion** penetrates further, up to 14× the stall depth. Only the joints whose load reaches stall
  stop.

The scripts live in the session scratchpad, not the repo. Re-run them before quoting the numbers.

## Using it

**Torch PPO training.** Before each `plant.step()`, compute the bucket wrench from a cheap contact model and
set `plant.load = J[:, :, :3]^T @ w`, using `plant.kinematics.pose_jacobian(plant.q)`. Keep contact
parameters coherent per episode, not per tick.

**Do not make the wrench depend on `plant.v`.** Compute damping, viscous drag and Coulomb-friction direction
from penetration, or from the free velocity `plant._v_model`. With instant attack and lagged release, a load
of `-c * plant.v` locks into a period-2 limit cycle (s alternating 0 / 0.5) once `c*v/stall > ~1`.

Couple one tick late: wrench from the current pose, then step.
A downstream policy cannot see why it stalls from kinematics alone (Egli's thesis), so consider the gate
factor, or `rho`, as a privileged observation.

**Isaac Sim.** Keep the plant authoritative and write joints directly. Use PhysX only to *measure* contact:

1. Read a `ContactSensor` on the bucket.
2. Map the force with `J^T`.
3. Set `plant.load`.

A directly written body reports penalty-like contact forces, so check their scale. If that is unreliable, the
alternative is a velocity drive with stiffness 0 and effort limit = stall torque, re-anchored each tick to the
measured `q`, which cannot wind up.

**Wrench to joint load.** `pose_jacobian` rows are `[x, z, angle about +Y]` at the tip.

- Express the wrench at the same point and frame.
- For `soil2d`, `My = -torque_ccw`.
- Shift the moment: `M_p = M_o + (o - p) × F`.
- Do not apply the effective width twice.
- Use the first three Jacobian columns. Carriage pitch is ungated.
- Check with virtual work: `tau · qdot = w · twist`.

## Fitting from digging recordings (no force sensors)

The network stays frozen. Only the gate (and later a contact model) is fitted:

1. **Replay.** Run the frozen network on each recording's applied valves, the measured `q`, and its own free
   history: exactly the runtime recurrence.
2. **Observe the slowdown.** Over short windows with |v_free| > 0.05 rad/s, compute
   `s_obs = Σ v_meas·v_free / Σ v_free²` and `rho_obs = 1 - s_obs²`.
   - Free-motion segments should give `s ≈ 1`. Their spread is the noise floor.
   - Stalls, breakouts and releases give `lag` and the shape of the response.
3. **Fit the absolute stall torque.** It needs one known load:
   - a weighed payload lift, where `tau = J^T m g` and `tau_stall = tau / rho`;
   - or relief pressure × cylinder area × lever arm.

   Without one, everything stays in "fraction of stall" units. That is enough for randomization but is not
   in newtons.
4. **Fit the load model.** Fit the contact or soil model to reproduce `rho_obs`. Soil force scale and stall
   are confounded without force data, so fix one.
5. **Fine-tune by rollout.** The gate is a few differentiable tensor operations, so fine-tune
   `tau_stall`, `lag` and `max_boost` (and the soil parameters) with a 0.5/1/2 s rollout loss on joint angles.
6. **Later: learned correction.** If needed, add a zero-initialized learned correction *inside* the gate,
   `s = max_boost · sigmoid(logit(s_law / max_boost) + r(·))`. It can only reshape the gate, so it remains
   bounded. Candidates: flow sharing between joints, pose- or valve-dependent stall (linkage, open-centre
   valves).

**Gates before trusting a fit:**

- Free-motion 1/10/30 s error is unchanged with no load.
- Held-out `s(t)` RMSE and correlation per joint.
- Stall detection and onset-time error, and breakout and release time.
- Per-stroke joint and tip error at 1/5/10 s.
- The stress sweep stays clean.

Split by whole session, and keep one depth/angle condition unseen.

**What the recordings need:**

- Applied valve commands and measured joint angles and rates, at 100 Hz with causal timestamps.
- At least 0.6 s of pre-roll.
- Free motion from the same session.
- Cuts at a few depths and speeds.
- Stalls and releases.
- Weighed payload lifts, for absolute scale.
- Heightmaps if the contact model should use depth.

## Known limits

- **Constant stall torque:** the √-law with one stall torque per joint and direction is an assumption. The
  linkage makes stall depend on pose, and open-centre valves make it depend on valve opening.
- **No backdrive:** loads above relief do not backdrive a joint. A stalled joint holds.
- **Sticky reversal:** `rho` is one value per joint and carries over when the valve reverses, so backing out
  of a stall recovers over about `lag` (0 → 0.83 in 0.12 s at lag = 0.1) rather than at once.
- **Flow sharing:** redistribution when one function stalls is not modelled.
- **Carriage pitch:** rocking under load is not modelled.
- **Grazing contact:** penetration under grazing contact belongs to the penalty contact model, not the gate.

## Superseded proposals

Earlier versions of this page and `force_coupling_comparison.md` proposed the following:

- **PD targets into the articulation:** measured above. It winds up and folds uncommanded joints.
- **A spring-damper correction around the MLP reference:** its force is unbounded, and it pulls the joint
  back after release.
- **A residual fed physical velocity history:** the history itself collapses partial loads.
- **A ROS-bag/VLA programme:** proposed before any seam existed.
