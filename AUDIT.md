# Training audit

Date: 2026-12-21
Branch: `training-fixes`

Scope: static review of the PPO hydraulic controller training loop (`train_controller.py`,
`hydraulic_controller/`) and the supervised actuator MLP pipeline (`training/`, `actuators/`).
No training, benchmarks, simulation, or tests were run during this review. The controller training
does not use Isaac Sim/PhysX; it runs the frozen actuator MLP batches in pure Torch. Viewport support
is planned as an optional headless sidecar (Viser preferred), not part of the training path.

## 1. Status of this branch (already addressed)

Commit `a1aeea1` ("Fix the acceleration reward reference and give the critic the plant id") adds:

- Fixed acceleration-reward reference: `_last_command` is now snapshotted before `_update_command`
  and reset rows start from their own command (`hydraulic_controller/env.py:377-383`). Previously the
  command difference was always zero, so the term rewarded low acceleration rather than matching
  commanded acceleration.
- Critic sees which actuator network each environment runs (`_plant_id`, critic-only one-hot) in
  addition to the hidden valve/offset/speed-scale/delay perturbations (`env.py:182-185, 421-439`).
- Per-term reward logging: `Reward/track`, `Reward/angular`, `Reward/accel`, `Reward/effort`,
  `Reward/action_rate`, `Reward/termination` (`env.py:365-373`).
- Regression tests for the acceleration reference and critic observation width
  (`tests/test_env_options.py`, `tests/test_hydraulic_controller.py`).

The packaged controller configuration (`models/controller/params/*.yaml`) is pinned by
`tests/test_env_options.py::test_training_defaults_recreate_the_packaged_controller`; avoid changing
default agent/env values without updating or intentionally versioning the packaged run.

## 2. PPO controller / RL training audit

### 2.1 Current setup

- `HydraulicControlEnv` is `rsl_rl.env.VecEnv`; frozen actuator MLP(s) are the plant. 4096 envs at
  20 Hz policy (decimation 5 of 100 Hz hydraulics), 3 valve actions via tanh, 176-D policy obs
  (q, 0.4 s velocity history, 0.6 s commanded-valve history, tracked pivot pose/twist, admitted
  command, error, 4-step lookahead).
- PPO in `train_controller.py`: 24 steps/env/rollout (1.2 s at 20 Hz), 4 minibatches, 5 epochs,
  Adam LR 3e-4 fixed, entropy 0.002, init std 0.5, `obs_normalization=True`, actor 128×128 tanh,
  critic 256×256 tanh. Time-scaled `gamma=0.99**(20/policy_hz)` and `lam=0.95**(20/policy_hz)`;
  reward tracking terms scaled by `policy_dt/0.05`.
- Asymmetric actor-critic: policy gets noisy/delayed sensor observation; critic gets clean plant
  observation plus privileged perturbations (`env.py:421-439`).
- CAPS auxiliary-loss regularizer (`hydraulic_controller/caps.py`): temporal 0.5, spatial 2.5,
  sigma 0.05 normalized obs.
- Task: target twist holds 1–3 s, 10% zero linear speed, 40% zero pitch rate, slew/step commands,
  30% motion-start episodes; `CommandGovernor` clips requested twist to joint-speed/kinematic limits
  and collision geometry and returns an intervention fraction.
- Reward terms: coarse+fine Gaussian tracking (sigmas 0.08→0.03 m/s and 0.01 m/s), angular tracking
  (0.3→0.1 rad/s, weight 0.5), acceleration (weight 0.4, sigma 0.1 m/s²), effort 0.02, L1/L2
  action-rate penalty (0.5/1.0, rate scale curriculum 0.2→1.0), flat termination penalty 10.
  Optional error/carriage/pose-priority terms default off.

### 2.2 Strengths / keep

- Batch size (98,304 transitions/iteration), minibatches (24,576), epochs (5), discount/lambda time
  scaling, asymmetric critic, observation normalization, and asymmetric privileged information are
  internally consistent and standard for RSL-RL PPO.
- Observation and command history layout matches the deployment/runtime contract; pivot tracking
  decouples bucket rotation from translation; governor makes admitted commands feasible and is
  applied before the policy in deployment too.
- `check_for_nan`, TensorBoard metrics (tracking errors, valve du mean/p99, saturation, termination
  rates, governor fraction, curriculum progress, reward components) give good visibility.
- CAPS + action-rate penalties address real valve chatter/dither on the physical machine.

### 2.3 Remaining issues and limitations

- **Curriculum is one coupled schedule** (`env.py:280`): `progress` simultaneously lerps
  `track_sigma`/`angular_sigma` and `action_rate_scale`, while CAPS, acceleration weight, effort,
  command speed range, and tracking weights are fixed for the entire run. Tracking-first and
  smoothness-first phases cannot be isolated.
- **`curriculum_steps=0` edge case**: `progress = min(1, counter / max(1, curriculum_steps))` gives
  `0` when `curriculum_steps <= 0`, locking initial loose sigma and 0.2 action-rate scale instead of
  using final values. Use equal `(target, target)` tuples for fixed settings, or fix progress to
  return 1.0 when disabled.
- **Resume restarts curriculum**: `common_step_counter` starts at 0 in `__init__`; resuming a Phase A
  checkpoint silently re-enters the loose beginning of the curriculum and reloads optimizer state.
  Phase transitions need explicit phase/progress state or a policy-only load path.
- **Curriculum progress is iteration-based**, not physical-time-based; `curriculum_steps` is
  `curriculum_iterations * num_steps_per_env` (`train_controller.py:204`). Changing `--policy_hz` or
  `--rollout_s` changes why/how fast progress moves; `--max_iterations < curriculum_iterations` leaves
  curriculum unfinished. Also action-rate L1/L2 penalties are per policy step, not time-scaled, so
  rate sweeps change L2 weighting; compare physical valve travel per second.
- **Randomization gaps** (defaults in `models/controller/params/env.yaml`):
  - `joint_speed_scale_range=(1.0, 1.0)` is off, while `hydraulic_controller/benchmark.py` tests
    `machine_20pct_slower` (0.8) and `machine_30pct_faster` (1.3) as measured model-vs-machine speed
    spread; older configs used `(0.75, 1.3)`. Enabling a range such as `(0.8, 1.2)` is a high-value
    sim-to-real candidate.
  - `deadband_ticks=()` disables the closed-to-open spool dead-time model despite the docstring
    noting learned-model onset (50–90 ms) differs from the machine (110–130 ms); enable if measured
    ticks are available.
  - With `gyro_observations=True`, `noise_v`, `noise_pose`, `noise_twist` in `env.yaml` are inert;
    only `gyro_noise_std`, `gyro_bias_max`, `noise_q` (used as `angle_noise_std`), and
    `sensor_delay_max_steps` act through `SensorObservation`.
  - `--no_randomize` turns off perturbation/noise but not reset-pose sampling, motion-start pool, or
    command randomization; for a deterministic baseline also override `motion_start_prob=0`, etc.
- **Speed range is not a curriculum**: `speed_min=0.01`, `speed_max=0.12` m/s are sampled uniformly
  magnitude regardless of pose/direction; `command_speed_mode="achievable"` exists using `SpeedTable`
  but is opt-in. `speed_max` also feeds `ControllerSettings` (governor cap, reward normalisation,
  motion-start clip, controller contract), so changing it mutates the runtime contract.
- **`SpeedTable` limitations**: built from the primary actuator model only, not twin
  `model_booms_v5`; steady-state pinned-pose speeds ignore delays/transience; cache key hashes only
  the primary `mlp_state_dict.pt` + asset + grid size, not normalisation/meta files.
- **Benchmark speed recommendation is not applied**: `benchmark.py` sweeps held speeds 10–120 mm/s
  (and trajectories 10–60 mm/s) across nominal/perturbation plants and `recommend_speed()` picks the
  fastest trajectory speed with median max error ≤ 10 mm; `run_controller.py` only prints a matching
  recommendation and defaults to 30 mm/s.
- **No periodic deterministic evaluation / best-checkpoint selection** in `train_controller.py`;
  checkpoints save every 100 iterations. Training reward alone is not a task metric.
- **Motion-start pool overhead**: `MotionStartPool.refresh()` redrives 4096 rows for 120 ticks every
  120 policy steps (every 5 iterations) — roughly one extra training iteration of plant steps per 5
  iterations (~20% overhead). Raise `motion_pool_refresh_steps` or shrink the pool if throughput matters.
- **Phase/transition setup**: `--resume` loads optimizer state; CAPS can be switched off via
  `--caps_temporal 0 --caps_spatial 0` (agent config falls back to plain PPO), but phase transitions
  should be tested for checkpoint load compatibility and should reset/lower optimizer state in Phase B.

### 2.4 Recommended curriculum: tracking-first, then smooth-on-top

**Phase A — tracking first**

- Disable smoothness shaping: `--caps_temporal 0 --caps_spatial 0`,
  `--set action_rate_l1=0 action_rate_l2=0 accel_weight=0` (keep termination penalty; effort zero/tiny).
- Fix tracking sigmas at target accuracy instead of the coupled ramp, e.g.
  `--set track_sigma=[0.03,0.03] angular_sigma=[0.1,0.1]`.
- Sample constant-velocity holds over a wide speed envelope (absolute + achievable-relative), with
  zero commands and transitions; evaluate per-speed tracking.
- Gate: deterministic benchmark tracking metrics plateau/meet target across nominal and perturbed
  plants (held speed ratio/RMSE, trajectory error, stop residual, angular error, terminations).
  Select checkpoint by tracking metrics, not reward.

**Phase B — smooth movement on top of Phase A**

- Initialize from Phase A (policy weights; prefer policy-only init or reset optimizer/LR).
- Keep tracking sigmas/weights fixed at Phase A; ramp action-rate scale and/or CAPS temporal/spatial
  from 0 to target over N iterations; use lower LR (~3e-5–1e-4) for fine-tuning.
- Prioritise constant velocity: longer `command_hold_s` (2–5 s), lower `command_step_prob` (0–0.05),
  higher `zero_pitch_rate_prob`, speeds within the discovered tracking/smooth band plus margin.
  Existing action-rate + CAPS temporal/spatial penalise valve chatter; optionally add action
  second-difference/jerk or steady-window twist-variance penalties if dither remains, logging each.
- Gate/selection: retain checkpoints keeping tracking within predeclared Phase A tolerance while
  minimising valve travel/p99/saturation/ripple (Pareto). Use deterministic eval every save interval.

**Speed-range discovery**

Two ranges must be kept separate:

1. **Plant physical reach** from `speed_limits.py` (`SpeedMapConfig` / `SpeedTable`): steady-state
   achievable tip speed by pose/direction, valve deadband/spool curves; use both twin models or
   worst-case and remember it ignores transient dynamics.
2. **Policy reliable tracking range** from `benchmark.py` rollouts: sweep log-spaced speeds from
   below deadband (~2–5 mm/s) to plant limit across poses/directions and all plant perturbations.
   Report per speed: speed ratio, velocity RMSE, steady-window twist ripple/std, valve du mean/p99
   and per-second travel, saturation, governor intervention, stop residual, settling/failures, and
   trajectory mean/max error.

Define `v_min` (lowest speed with acceptable steady error/no creep), `v_max_track` (highest speed
meeting tracking tolerance without saturation/failure), and `v_smooth_max` (highest speed meeting
smoothness/ripple target after Phase B). Use Phase A to find the tracking ceiling; Phase B samples
`[v_min, v_smooth_max]` plus ~10–20% margin. Keep `speed_max` fixed during probing (it mutates the
contract); add separate command-sampling bounds or evaluate via benchmark.

## 3. Actuator MLP training audit (`training/`, `actuators/`)

Static read-only review; no training/tests/benchmarks/GPU run. No P0 release blocker found. The
booms MLP pipeline (`prepare.py` → `train_booms.py` → `HydraulicActuatorNet`) is logically coherent;
the main risks are validation/split integrity and artifact provenance.

### 3.1 Dataset preparation and splitting

- **[P1] `train_slew.py` bypasses canonical prepared split and checksum validation.**
  `prepare.py` is documented for both booms and slew (`training/prepare.py:1-2`), but
  `train_slew.load` reads `dataset/complete_dataset` directly (`training/train_slew.py:31-47`) and
  never reads `split_manifest.json` or verifies `output_sha256`; no frozen split, chunk checksum,
  or recording/group holdout for slew.
- **[P1] Slew uses per-chunk temporal tail split, not recording/group holdout.**
  `cut = int(0.9 * len(v))` per chunk (`training/train_slew.py:111-116`); adjacent chunks within the
  same recording make dev nearly identical to train, and there is no independent test split.
  `models/model_slew/model_meta.json:47` documents the weak split; line 50 claims selection on
  separate `heightmap_tests_complete` episodes that `train_slew.py` does not implement.
- **[P2] Slew dev evaluation uses very few chunks/windows.** `windows(dev_segs, 1000, 250, ...)`
  needs a long dev tail (`training/train_slew.py:94,135`). In the current data, 15 of 22 slew chunks
  yield zero dev windows; only 7 chunks contribute 53 dev windows, 31 of which come from the single
  long recording `20261221_134025_779459_872133_1_slew`; checkpoint selection by `path_error`
  (`training/train_slew.py:101-106,146-151`) is dominated by that recording.
- **[P2] Booms default split has no test set and dev may have been seen by baseline.**
  `prepare.py:87-88` defaults `--dev-groups=["v2_20260909"]`, `--test-groups=[]`;
  `training/prepare.py:75` records `independent_test_available: false`, and line 76 notes the
  historical dev group may have been seen by the existing baseline, yet `train_booms.py:306-315`
  accepts/rejects on that dev set.
- **[P2] Slew data validation incomplete.** `prepare.py:43-51` validates booms arrays/continuity/
  finiteness/canonical target equality, but slews-specific fields (`u_rotate`, `source_raw_row`,
  `source_control_row`, `command_timestamp_s`, `state_age_s`, command range) are not validated;
  `train_slew.load` does not check `t` gaps, finite values, equal `v`/`u` lengths,
  `source_raw_row` bounds/monotonicity (`training/train_slew.py:36-44`).
- **[P3] Duplicate source paths/basename collisions not rejected.** `prepare.py:64-67` uses
  `Path(row["source"]).name` for split assignment and destination name; duplicates could overwrite or
  place the same chunk in train and dev.
- **[P3] `train_slew.load` keeps `np.load` handles open and filters at recording level.**
  `training/train_slew.py:36-38`; a recording with one active chunk causes all its chunks to pass
  `max(np.mean(...)) < 0.05`, and non-slew-named high-slew recordings would demand `imu.npz` not
  fetched by the documented download command.

### 3.2 Features, targets, causality, history

- **Booms alignment/causality consistent.** `Predictor.next_velocity` builds
  `[q, v_history[41 taps], u_history[21 taps at stride 3]]` (`training/train_booms.py:65-68`),
  matching `HydraulicActuatorNet` runtime ordering (`actuators/hydraulic_actuator.py:239-246`).
  Legal indices exclude first 61 and final horizon samples (`train_booms.py:243-246`); targets are
  next-row same-packet gyro rates (`training/prepare.py:50-51,73`); no future leakage.
- **Slew features causal and runtime-consistent.** `features` builds newest-first 11 gyro taps and
  21 command taps at stride 3 (`training/train_slew.py:50-54`), matching `Slew.rollout`
  (`train_slew.py:69-77`); `windows` starts at `WARM=60` and predicts `v[s+1:s+length+1]` from
  history ending at `s` (`train_slew.py:90-98`); no direct future leakage.
- **[P2] Startup history mismatch.** `HydraulicActuatorNet` zeroes velocity/command buffers and primes
  only the position buffer (`actuators/hydraulic_actuator.py:148-158,191-196`), while both trainers
  discard the first 60/61 samples rather than training zero-padded histories
  (`training/train_booms.py:150-154,243-246`; `training/train_slew.py:114`), apart from explicit
  rest penalty. The comment at `actuators/hydraulic_actuator.py:156-157` references a nonexistent
  `make_history_matrix`; `test_actuator_training.py:20-21` skips startup steps.
- **[P2] `Predictor` validates only history shape.** `training/train_booms.py:58-63` checks
  history lengths/strides but not `target_mode=="delta_velocity"`, `include_q`, joint/command widths,
  or `in_dim`/`out_dim`; it always adds `vh[:, 0]` as delta-mode (`train_booms.py:68`) though
  `HydraulicActuatorNet` supports `velocity` mode (`actuators/hydraulic_actuator.py:120-121`).
- **[P2/uncertain] Slew raw-gyro indexing unvalidated.** `train_slew.load` converts raw IMU gyro z
  and indexes by `source_raw_row` (`training/train_slew.py:42-44`) without bounds/monotonicity/grid
  alignment checks. Inspected dataset has repeated/skipped raw rows (diffs 0/1/3) and
  `command_timestamp_s - t ≈ -8 ms`; whether intentional export timing or causal shift is unproven.
- **Activity imbalance unaddressed.** Booms samples legal indices uniformly with only zero-rest
  penalty (`train_booms.py:255,266-268`); slew samples one-step/free-run windows uniformly with a
  recording-level >5% filter (`train_slew.py:37,123-142`); long rest periods are not reweighted.

### 3.3 Optimizer / training settings

- **Booms:** `--scratch` reinitializes Linear layers, fits normalizers on a random 200k train sample
  (`training/train_booms.py:141-167`), then 8,000 one-step AdamW steps (lr 1e-3, wd 1e-5, cosine to
  1%, batch 2,048, MSE normalized delta) (`train_booms.py:168-183`). Main loop: 400 steps AdamW
  lr 1e-5, wd 0, batch 64, horizon 100, smooth-L1 normalized abs velocity + position error +
  0.2-weight rest term, grad clip norm 2.0, eval every 100 steps, dev-rollout search
  (`train_booms.py:248-317`). No mixed precision/augmentation/main-phase LR schedule/early stopping;
  `torch.manual_seed` only, no deterministic CUDA setup (`train_booms.py:233`).
- **Slew:** 60 epochs Adam lr 1e-3, chunk batch 1,024 (partial batch equal weight)
  (`train_slew.py:122-130`); free-run 2,000 steps Adam lr 1e-4, 256 windows × 100 steps, normalized
  velocity MSE + path error + rest loss (`train_slew.py:134-145`). No weight decay/LR schedule/grad
  clip/mixed precision; `calibrate_rest` sets final bias so zero input predicts zero delta
  (`train_slew.py:79-83`).
- **[P2] Slew checkpoint selection can fail/return None.** `state=None` assigned only inside
  `if step % 100 == 0` (`train_slew.py:137-151`); `--steps < 100` raises at line 152; empty dev
  windows cannot score; `rest_drift` computed after training only warns (`train_slew.py:208-219`)
  and is not part of selection despite `REST_LIMIT` and metadata claims.
- **[P3] Normalizer sample vs full-train scaling inconsistency.** Normalizers fit on random 200k
  subset (`train_booms.py:163-167`) while loss `scale` uses all train targets (`train_booms.py:248`).

### 3.4 Validation and model selection

- **Booms selection uses fixed dev cases every eval.** `evaluate` uses seed 731 and default count 24
  (`training/train_booms.py:80,336`), evaluating 0.01/1/10/30 s rollouts plus synthetic hold/stop;
  paired/reproducible but repeated selection on the same small sample can overfit; `path_deg`,
  `rest10_deg`, `stop_rate` slice `:3`, ignoring carriage pitch (`train_booms.py:104-108,129-131`).
- **[P2] Synthetic rest/stop evaluation truncated in chunk order.** `cases[:count]`
  (`train_booms.py:111`) takes first 24 cases from concatenated chunk order; with default dev chunks
  they come almost entirely from first recording/chunks, so other dev recordings are never exercised
  by acceptance metrics (`train_booms.py:307-308`).
- **Booms acceptance is explicit but dev-only.** Requires finite metrics, improved 10 s path error,
  bounded `rest10_deg`, `stop_rate_rad_s`, 30 s endpoint regression (`train_booms.py:303-315`); no
  test-set gate by default.
- **Slew selection/metadata disagree.** Selection by `path_error` on 10 s dev windows
  (`train_slew.py:146-151`) vs metadata claiming zero-rest-first and heightmap evaluation
  (`models/model_slew/model_meta.json:50-110`); no heightmap evaluation in repo trainer, so packaged
  slew selection provenance is not reproducible here.

### 3.5 Architecture, serialization, metadata, contract

- Runtime/training architecture matches shipped artifacts: `MLP` Linear/parameterless activations
  stable keys (`actuators/hydraulic_actuator.py:35-56`); `HydraulicActuatorNet` reads metadata and
  applies delta reconstruction (`hydraulic_actuator.py:94-146,127-170,250-256`); booms in_dim 231 =
  4+41×4+21×3, slew 32 = 11+21 (`model_meta.json`); tests check equivalence
  (`test_actuator_training.py:10-27`, `test_slew_training.py:9-27`).
- **[P2] Booms candidate saving lacks release manifest.** `save_candidate` writes only weights,
  normalizers, metadata (`train_booms.py:186-211`; `MODEL_FILES` line 25); README says every actuator
  directory has SHA-256 release manifest; packaged `model_booms` has one; new candidates do not.
- **[P2] Slew `save` manifest self-hash/stale-file bug and metadata mismatch.** `save` hashes every
  file in `out` (`train_slew.py:192`) before writing `release_manifest.json` (line 193); reused output
  dirs include stale files/old manifest hash. Writes `"version": "slew"` (line 186) vs shipped
  `"Slew-V2"` and richer schema (`model_slew/model_meta.json:39,44-112`); shipped manifest cites
  external source script. Generated metadata is not format-compatible with packaged artifact.
- **[P3] Metadata validation partial.** `HydraulicActuatorNet` checks `x_mean.numel()` but not
  `x_std`/`y_mean`/`y_std` lengths or positivity (`hydraulic_actuator.py:132-140`); relies on
  `load_state_dict` strict shape checks for hidden-size mismatch.
- **[P3] Booms provenance partially stale.** Windows absolute path in
  `models/model_booms/model_meta.json:59`; `save_candidate` stores `str(original)` (`train_booms.py:191-199`);
  dataset/split hashes, seed, baseline fingerprint only in `selection.json` (`train_booms.py:220-230`),
  not `model_meta.json`.

### 3.6 Tests and performance

- Existing tests are real behavior checks (`tests/test_dataset.py:40-82`;
  `test_actuator_training.py:10-27`; `test_slew_training.py:9-27`;
  `test_release.py:34-39,42-55`).
- **[P2] Coverage gaps:** no tests for `train_booms.train` selection/acceptance, `init_scratch`
  normalizer fitting, synthetic rest/stop sampling, generated booms manifests; no tests for
  `train_slew.load` filtering/splitting/features/windows/train edge cases/save manifest/generated
  schema; startup history untested (`test_actuator_training.py` skips `i<61`); `test_release` checks
  listed hashes but not required-file completeness/metadata schema; no `model_booms_v5` training
  contract equivalence test.
- Performance: `train_booms.load_chunks` loads all arrays and duplicates `q`/`v`/target tensors on
  GPU (`train_booms.py:53-54,239-242`); `init_scratch` materializes 200k×231 sample
  (`train_booms.py:163-164`); `train_slew` materializes full feature/window tensors
  (`train_slew.py:114-118,134-140`); booms free-run loops horizon in Python
  (`train_booms.py:259-265`).

### 3.7 Prioritized MLP recommendations

1. **P1** Bring slew under frozen split/manifest/checksum contract; validate slew fields; refuse
   mismatched data.
2. **P1** Replace slew per-chunk tail split with recording/group-level train/dev/test splits and
   require dev chunks long enough for eval horizon; report window counts per recording.
3. **P2** Fix slew checkpoint selection edge cases (`steps < eval_every`, empty dev, `None`) and align
   metadata claims (`Slew-V2`, heightmap entries) with actual code/evaluation.
4. **P2** Fix booms split provenance/selection bias: require/guard test split, prefer clean dev group,
   stratify synthetic rest/stop cases across dev chunks/recordings, include carriage pitch in
   selection metrics.
5. **P2** Full data validation (ranges, finiteness, lengths, `t` continuity/gaps, raw-row bounds/
   alignment, duplicate paths). Close `np.load` handles.
6. **P2** Consistent artifact serialization: booms `release_manifest.json` over explicit model files
   with dataset/split/seed/baseline metadata; slew save hashes explicit six model files only, writes
   manifest last, guards reused output dirs, matches packaged schema.
7. **P2** Reconcile training/runtime startup history (zero-padded training or primed runtime
   histories; remove stale `make_history_matrix` comment; test first 61 steps after reset).
8. **P2** Strengthen `Predictor` contract checks (`target_mode`, `include_q`, widths, in/out dims).
9. **P3** Normalize optimization experiments (weight decay/LR schedule/grad clipping consistency,
   activity/rest weighting, deterministic seeding).
10. **P3** Add missing tests for the invariants above and `model_booms_v5` contract equivalence.

## 4. Visualization / progress checking (planned, not implemented)

- Preferred optional viewport during training: **Viser** via Isaac Lab visualizers
  (`isaaclab_visualizers` / `ViserVisualizer`, `NewtonViewerViser`), default disabled/headless.
  Backends available in this repo's environment: `newton_gl`, `viser`, `rerun`, `newton_rtx`, `kit`.
- Proposed flag: `train_controller.py --viz {none,newton_gl,viser,rerun}` default `none`; separate
  viewer process using Isaac Lab `SimulationContext` + a Newton backend (`NewtonCfg`, **not**
  `PhysxCfg`/Kit) and the excavator USD; sync throttled `q` snapshots from the training plant
  (~20 Hz) through a bounded queue; display one env. Viser/Rerun can run headless (`open_browser=False`)
  and record `.viser`/`.rrd`; Newton GL opens a lightweight window.
- Live plots: Isaac Lab visualizers expose `add_live_plots(managers={}, scalars={...})` for
  reward/tracking/valve scalar groups.
- Existing `run_controller.py` visualization uses `PhysxCfg` + Kit and is unsuitable inside the pure
  Torch training loop; its benchmark mode (`hydraulic_controller.benchmark.run_benchmark`) is
  PhysX-free and can be called directly for deterministic checkpoint evaluation.
- No viewport sidecar is implemented in this branch yet; smoke-test after active training finishes.

## 5. Recommended experiment/test pipeline (faster machine)

1. **Tooling first**: keep acceleration-reference fix; use per-term reward logs already added; add
   deterministic checkpoint eval (reduced `BenchmarkConfig` or fixed-seed rollouts) and run manifests
   (command, seed, git state, env/agent YAML, contract hash, benchmark JSON).
2. **Smoke** (short `--max_iterations 20–50`, small `--num_envs`): reset/step, logs, contract, resume,
   checkpoint eval, and Viser sidecar overhead/recording once implemented.
3. **Baseline**: packaged defaults × 3 seeds at full budget (3500 iters) to measure seed variance and
   set tracking tolerance; architecture runs (`tanh128`, `elu128`, `tanh256`) are reference points.
4. **Screening** (reduced budget e.g. 1000 iters, 1 seed; confirm top candidates at 3500 iters ×
   2–3 seeds), one variable per run:
   - Smoothness: CAPS (`--caps_temporal`, `--caps_spatial`, `--caps_sigma`), action-rate penalty via
     `--set action_rate_l1/l2`, entropy/init_std, LR/schedule.
   - Policy rates: `10/20/25/50` Hz first (valid: `5,10,20,25,50,100` divide 100 and 5–100); keep
     rollout time fixed; make lookahead time-consistent (`lookahead_steps = round(0.2 * policy_hz)`);
     compare smoothness per second.
   - Architecture/secondary: width/activation, rollout_s, curriculum_iterations.
   - Robustness separately: `joint_speed_scale_range=[0.8,1.2]`, deadband ticks, achievable commands,
     error weights.
5. **Selection**: Pareto tradeoff—minimise valve travel/chatter (`du_mean`, `du_p99`, saturation,
   integral/ripple) subject to tracking within a predeclared tolerance (moving speed error, angular
   error, benchmark trajectory error, terminations), across seeds and perturbed plants; use
   checkpoints/stability, not training reward alone.
6. **Viser**: display one env + live plots for top candidates; record `.viser` at checkpoints (e.g.
   500/1500/3500) for inspecting starts/stops, deadband dither, saturation, steady tracking.

## 6. Packaged model / contract impact

- No fix changes packaged `model_booms`, `model_booms_v5`, or `model_slew` weights unless retrained.
- Retraining after slew split/startup-history/feature changes changes model outputs and requires
  re-evaluating/updating `release_manifest.json` and `models/controller/controller_contract.json`
  hashes; the PPO controller was trained against existing `model_booms`/`model_booms_v5` plants.
- Changing `HydraulicActuatorNet` feature order or `include_q` semantics breaks packaged models and
  the controller contract unless contract version and models are updated.
- Metadata-only fixes for `model_slew`/`model_booms` alter release manifest hashes (and booms
  metadata changes invalidate `controller_contract.json` model fingerprint) without changing runtime
  inference behavior.
- Keep `tests/test_env_options.py::test_training_defaults_recreate_the_packaged_controller` green
  unless intentionally versioning a new packaged controller run.
