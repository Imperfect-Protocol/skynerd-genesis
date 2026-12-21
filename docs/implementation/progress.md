# Implementation progress

## Queued, pipelined GPU tensor inference (ADR-010)

- New `src/brain/gpu/`: `types.ts` (structural WebGPU surface),
  `sparse.ts` (CSR index map + COO construction + CPU SpMV), `wgsl.ts`
  (MLP/CSR/delta-rule kernels), `engine.ts` (job queue, batcher,
  pipeline slot ring, resident weights, staging readback ring,
  backpressure, CPU fallback, stats), `index.ts` exports.
- Kernels: MLP uses `@workgroup_size(64)`, one sample per invocation,
  workgroup-shared weights for models <= 8 KiB; sparse CSR SpMV uses
  row-tiled 2D dispatch; delta rules use flat `(sample, rule)` tiling.
- **Fairness:** per-client queues with weighted fair allocation
  (`{ client, weight }` per job), rotating round-robin ties and a
  `maxStarvationFlushes` guard (default 4); `fairness: "fifo"` remains
  available. Fast producer loops cannot starve slower ones.
- `PretrainedBrain.attachGpu(engine)` registers frozen classifiers once;
  `probabilitiesAsync(task, frame)` queues inference. The browser app
  attaches the engine to the renderer's existing `GpuDevice` device.
- Tests: `test/brain-gpu.test.ts` — CPU-fallback MLP parity, CSR sparse
  parity/compression, delta-rule sigmoid parity, WGSL checks, resident
  weights/buffer reuse, 2-slot pipeline backpressure, weighted fairness
  vs FIFO and 3:1 client weights, map-failure fallback,
  `PretrainedBrain` async parity. Full suite: **806 checks passed,
  0 failed**.
- Design white paper: `docs/papers/gpu-tensor-inference.md`; ADR:
  `docs/adr/ADR-010-queued-pipelined-gpu-tensor-inference.md`.

## 10 ms sampling + eight trained lesson policies

- School/learning clock moved to **10 ms (100 Hz)**: `SCHOOL_DT = 1/100`,
  `DECISION_EVERY = 20` (decision window remains 0.2 s), mission/waves
  clocks and tick thresholds halved, lesson sampling
  `SAMPLE_INTERVAL_MS = 10`, control trace `TRACE_SECONDS_PER_TICK =
  0.01` and capacity 600 (six seconds at 100 Hz), main fixed `DT = 0.01`,
  AstraMonitor decision window 20 ticks, `PHASE_BAND_TICKS` 10/100.
- Trained and preloaded eight lesson policies using the raw-input +
  self-run loop:
  - `takeoff`: 7,976 ticks, error fraction 2.91%, max 0.01174 rad
  - `level_cruise`: 2,000 ticks, 0% errors, max 0.000001 rad
  - `climb_to_5000`: 13,029 ticks, 1.06% errors, max 0.00855 rad
  - `descend_to_1000`: 13,957 ticks, 1.58% errors, mean 0.00021 rad
    (one level-off transient peak 0.048 rad; open-loop max 0.0107 rad)
  - `turn_left_180`: 3,724 ticks, 0% errors, max 0.000004 rad
  - `turn_right_180`: 3,724 ticks, 0% errors, max 0.000004 rad
  - `steep_turn_left_180`: 2,392 ticks, 0% errors, max 0.00023 rad
  - `steep_turn_right_180`: 2,392 ticks, 0% errors, max 0.00023 rad
- `weights-store.ts` preloads all eight CSV files; boot pretraining
  restores each lesson head and continues on top; `FlightSchoolShow`
  uses the matching trained pattern brain for all eight live scenarios.
- Remaining lessons trained and saved too (20 CSV files total):
  climbing/descending/steep-climbing/steep-descending turns,
  stall/spin recovery left/right, and comprehensive. Climbing and
  descending turns and steep-climbing turns close out at 0% error;
  steep-descending turns finish at ~7.2% samples above 0.001 rad (max
  ~0.005 rad) with exact open-loop fit. Stall/spin/comprehensive
  policies fit the instructor trajectory (open-loop ~2-9% error) but
  their own-flight runs still diverge in the unstable stall/spin
  phases, so those remain open training work.
- Raw training targets are unclamped control demands; the servo clamps
  applied levers, allowing linear banks to represent saturated commands.
- Full suite: **833 checks passed, 0 failed**.

## Takeoff recording + saved initial weights

- `weights/takeoff-pattern-policy.csv` is the canonical saved weights
  file (`src/brain/learning/pattern-policy-csv.ts`): metadata comments
  plus `element,output,term,index,value` rows for every bias and weight.
  `src/app/weights-store.ts` preloads it (Node sync via fs; browser via
  fetch from `/weights/...csv`); `takeoff-pattern-brain.ts` and
  `boot-curriculum.ts` both read this CSV. Vite copies `weights/` into
  `dist/weights/` and the dev/standalone servers serve `.csv`.

- Added `tools/takeoff-record.mjs`: runs the complete takeoff lesson
  (runway -> rotate -> climb -> level off at 1000 ft) at 5 ms, records
  Instructor vs AI Steering Y to
  `experiments/results/takeoff-steering-y.csv`, writes a summary report
  to `experiments/results/takeoff-instructor-vs-ai-report.json`, and
  saves the trained deltified policy snapshot to
  `weights/takeoff-pattern-policy.csv`.
- `PatternPolicy.snapshot()` / `restore()` / `fromSnapshot()` added;
  `boot-curriculum.ts` restores the CSV checkpoint as the initial
  weights for the takeoff lesson head (when its tensor-map hash and
  dimensions match), then pretraining continues on top of it. The CSV
  is preloaded at app startup (`src/app/weights-store.ts`) for both the
  boot dialog and the live UX control chart.
- Training target is the instructor's **raw control decision** from the
  inputs at each tick (`LessonSample.rawControls`), not the hand-eased
  trajectory. `LiveLessonPatternBrain` feeds the raw decision through
  the force-input `ImpulseServo` (rate-limited, zero force holds) to get
  the applied lever. `tools/takeoff-record.mjs` now runs the policy on
  its own (Solo:AI), collects own-flight input samples with the
  instructor's expected raw actions, compares applied Steering Y with
  the instructor twin at every 5 ms tick, and retrains until close
  enough (`errorFraction <= 0.03`, mean <= 0.001 rad, max <= 0.015 rad,
  lesson completed). The saved checkpoint is the best self-run result.
- Latest self-run result: lesson completed in 15,960 ticks (79.8 s),
  Steering Y error fraction **2.77%** at 0.001 rad, mean absolute error
  **0.000079 rad**, max **0.00969 rad**; open-loop Pair:Instructor error
  fraction **3.24%**, mean 0.000098 rad, max 0.00392 rad.
- `tools/takeoff-plot.mjs` renders the recorded self-run CSV to
  `experiments/results/takeoff-steering-y.svg` and `.html`.
- `tools/lesson-record.mjs` generalizes the same raw-input + self-run
  training loop to any lesson. Trained and preloaded checkpoints now
  also cover:
  - `weights/level-cruise-pattern-policy.csv` — self-run completed
    4,000 ticks, Steering Y error fraction 0%, max 0.000003 rad.
  - `weights/turn-left-180-pattern-policy.csv` — self-run completed
    7,445 ticks, error fraction 0%, max 0.000003 rad.
  - `weights/turn-right-180-pattern-policy.csv` — self-run completed
    7,445 ticks, error fraction 0%, max 0.000003 rad.
  `weights-store.ts` preloads every trained lesson CSV; boot
  pretraining restores each lesson's checkpoint and continues on top;
  `FlightSchoolShow` uses the trained pattern brain for all four
  lessons.
- Deviation metric: no mean-normalized accuracy; each sample is an error
  only when `|AI - Instructor| > thresholdRad` (default 0.001 rad),
  otherwise ignored. Report records `errorSamples`, `errorFraction`,
  `peakCount`, contiguous peaks, self-run history and open-loop check.
- Real cause fixed: the level-off pitch-capture branch was stateless and
  chattered at the `|rateQ| > 0.02` boundary (raw elevator toggled
  ±0.07 rad every 8 ticks, producing a 0.08 s triangle limit cycle and
  34 of the 43 peaks). `PhaseCursor.captureDone` now latches the
  one-way handoff into normal hold and is exposed as a mode context
  feature so the policy can separate capture from normal hold.
- `PatternPolicy.fitLeastSquares()` solves the same input->expected
  output backprop objective per element bank for fast initial/self-run
  fits. Hebbian mistake rule remains: `trainBatch` accepts
  `mistakeThreshold`/`mistakeRate`; mistake samples pair active delta
  features with the desired outcome and depress the mistaken firing
  (dormant channels contribute zero), while Adam backprop sets the
  update quantity. `trainMistakes()` provides mistake-only correction.
  `test/brain-hybrid-pretrain.test.ts` covers active-delta wiring,
  dormant-channel silence and exact least-squares fit.
- UX wiring: `FlightSchoolShow` loads the takeoff CSV into a
  `LiveLessonPatternBrain` (`src/app/takeoff-pattern-brain.ts`) and
  passes it to `SoloFlight`; the AI line on the control chart is the
  servo-applied deltified policy output, and when the AI holds the
  controls those outputs drive the machine.

## Mission → waypoint → execution prototype (turn 180)

- Added `src/app/turn-180-mission.ts`:
  - `MissionTensor.turn180(direction)` outputs signed heading goal delta
    (`±180°`) and bank target, not a lesson selector.
  - `WaypointTensor` selects one-hot over 8 execution slices
    (`left/right × start/maintain/stop/settle`) from remaining heading
    delta and bank.
  - `stackTurn180ExecutionTensor()` stacks the trained left/right turn
    banks into one 8-slice `PatternPolicy` execution tensor.
- `FlightSchoolShow` routes `turn_left_180` / `turn_right_180` through
  the mission-stacked brain; both directions match instructor and fly
  solo with 0 error samples (max ~0.000004 rad).
- Test: `test/brain-mission-tensors.test.ts`.

## Unified tensor UI (boot dialog + live AI table)

- `src/app/unified-tensor-view.ts` defines the nine displayed tensors:
  `FlightTensor`, `LocationTensor`, `EnergyTensor`, `ControlsTensor`,
  `DeltaTensor`, `MissionTensor`, `WaypointTensor`, `IntuitionTensor`,
  `ExecutionTensor`.
- Boot dialog brain view (`boot-brain.ts`) now draws those nine cubes
  and their unified synapses; the details table maps pretraining rows
  onto the unified tensor rows. No legacy ten-tensor cubes remain.
- In-flight AI State table (`astra-monitor.ts` / `main.ts`) now shows
  only the nine unified tensors with live data: fuzzy class
  percentages per channel, delta summaries, mission one-hot, waypoint
  normal/emergency elements + expected anomaly, Intuition urgency/gate,
  and Execution X/Y/R/T demands. The arbiter/legacy tensor columns were
  removed from the table.
- Tests: `brain-ux-monitor.test.ts` and `brain-boot-pretrain.test.ts`
  updated for the unified views.

## Unified ReLU fuzzy tensor network

- Added `src/brain/tensors/fuzzy.ts`: `FlightTensor` (ASI, VSI, HEAD,
  PITCH, BANK, TURNCOORDINATOR), `LocationTensor` (ALT, HEAD),
  `EnergyTensor` (STALL, CLIMB, DESCEND), and `ControlsTensor` (STEER X/Y,
  RUDDER, THROTTLE). Every reading is encoded by ReLU fuzzy class
  interpolation between adjacent profile centres (no exact values enter
  the network).
- Added `src/brain/learning/unified-network.ts`: `FuzzyFeatureBuilder`
  builds current class activations, temporal class deltas, goal class
  deltas, and fuzzy context deltas. `UnifiedTensorNetwork` stacks the
  mission dimension, waypoint element weights, anomaly-expectation
  dimension, execution weights, and the always-active Intuition gate in
  one combined checkpoint.
- `weights/unified-tensor-network.csv` is the one combined weight file
  for all 20 lessons + the spin-left mission script. `weights-store.ts`
  preloads it; `takeoff-pattern-brain.ts` routes every lesson through
  `UnifiedMissionBrain` (no lesson-name routing switch).
- `tools/unified-network-record.mjs` records instructor trajectories and
  runs on-policy self-run rounds per mission, blending/keeping the best
  execution banks, waypoint/anomaly/emergency weights, and calibrating
  the ReLU Intuition gate so nominal states stay at zero and unexpected
  stall/spin states activate emergency waypoints.
- Anomaly expectation is a weight dimension: 1 for spin/stall entry
  phases (and comprehensive entry phases), 0 for every other mission.
- Test: `test/brain-unified-network.test.ts` covers ReLU fuzzy classes,
  combined CSV loading, mission/waypoint one-hot selection, anomaly
  expectation, Intuition zero gate, and live unified brain routing.

## Recovery IntuitionTensor (stall / spin)

- Added `src/app/recovery-mission.ts`: mission goal deltas,
  phase execution selection, trained `IntuitionGateTensor`,
  `RecoveryIntuitionTensor`, and `TwoBrainArbiter`. Two brains share the
  aircraft: the mission brain follows the plan, while Intuition is the
  second/survival brain. Recovery is not a mission; the mission goal
  deltas keep running underneath the continuous survival blend.
- `IntuitionGateTensor` loads `weights/spin-left-intuition-gate.csv`:
  26 context banks (5 spin-left mission waypoints + 21 lesson phases),
  50 inputs (EnergyTensor axes + normalized flight state + mission goal
  deltas), 3 continuous outputs: `expectedAnomaly`, `spinEstablished`,
  `spinCleared`. These gate signals are trained weights, not hard-coded
  booleans.
- `tools/intuition-gate-record.mjs` records instructor spin/stall
  trajectories, labels the demonstrated phase sequence, and solves the
  batch least-squares gate network (fit all-output accuracy 99.68%).
- `RecoveryIntuitionTensor` reads EnergyTensor stall/departure/trend,
  asks the trained gate for `expectedAnomaly`, and blends recovery
  demand over mission execution with a smooth attack/release override
  weight. Intentional entry anomalies are ignored; an unwanted
  stall/spin during recovery modifies raw demand (push/add power for
  stall, opposite rudder/unload/idle for spin).
- `SpinLeftMissionWaypointTensor` encodes fly north -> cause spin ->
  recover -> reach 3000 ft -> fly west and advances on the trained
  `spinEstablished` / `spinCleared` outputs. Heading goals are computed
  from the aircraft's actual current heading against absolute NORTH /
  WEST targets, so a recovery that leaves the nose pointing west does
  not get treated as if it were still north.
- `LiveLessonPatternBrain.predictObserved` accepts an optional raw-demand
  modifier; recovery lessons route through the mission brain.
- Stall recovery no longer skips its push into a climb: `PushElement`
  now completes only after the nose-down, unstalled dive is actually
  established (pitch, airspeed, and alpha), instead of ending while a
  falling aircraft is still stalled. The roll feedforward is also
  disabled in deep stall / low speed so it cannot demand huge aileron.
  Retrained `stall_recovery`, `comprehensive` (clamped physical targets
  for boot e2e), and the Intuition gate weights.
- Tests: `brain-mission-tensors.test.ts` covers trained gate loading,
  phase and waypoint gate outputs, mission-script transitions, intuition
  blending, stall recovery staying wings-level without departing into a
  spin, and all three recovery flights completing.

## Tensor-map training sets for tactile / goal / phase

- Added `src/app/tensor-map-training.ts` (`buildTensorMapTrainingSet`)
  deriving labelled datasets from instructor demonstration trajectories:
  - `TactileClass` (`TactileTensor`, 3 tactile features -> 7 classes)
  - `GoalClass` (`GoalTensor`, 6 desired channels -> 7 goal regimes)
  - `PhaseClass` (`PhaseTensor`, deltified pattern -> 21 element/phase
    classes)
- `tools/tensor-map-pretrain.mjs` demonstrates pretraining one
  `MlpClassifier` per task.
- Boot pretraining now includes all 7 Stage A tasks: InstrumentTensor
  (Pitch/Bank/Altitude/Stall), TactileTensor (TactileClass), GoalTensor
  (GoalClass), PhaseTensor (PhaseClass); each has its own input width,
  labels, shared-weight region and non-zero sample progress in the
  pretrain table. Test: `test/brain-tensor-map-training.test.ts`.
- Full suite: **821 checks passed, 0 failed**.

## 5 ms sampling overhaul

- School/learning clock moved from 50 Hz (20 ms) to 200 Hz (5 ms):
  `SCHOOL_DT = 1/200`, `DECISION_EVERY = 40` (decision window remains
  0.2 s), school/mission tick thresholds scaled ×4, pitch-integral
  update uses `SCHOOL_DT`, `classifyOutcome` takes dt.
- UI clocks: main fixed-dt 0.005, school-show/waves-show 1/200,
  control trace 5 ms (capacity 1200), AstraMonitor dt/decision window
  0.005 / 40 ticks, lesson sampling `SAMPLE_INTERVAL_MS = 5`.
- Comprehensive e2e still passes at 5 ms (96k samples; controls
  99.72/99.71/99.83/99.68%, instruments 99.57–99.82%).

## Takeoff tensor-map search — best found variant

- Fuzzed absolute, raw-demand and impulse output modes with/without
  previous-control feedback; hill-climbed the best map.
- Best map saved at `config/learning/tensor-map-takeoff-best.json`:
  `pattern_internal` 60 delta terms (10 cross channels, 13 temporal,
  `alt-vsi`/`vsi-alt` cross-time pairs) + 1 goal delta (`pitch-goal_pitch`)
  = 61 delta terms; previous-control feedback appended; absolute policy.
- Best takeoff alignment found (60 passes × 40 epochs, lr 0.02, seed 3):
  **min 99.9690%, mean 99.9832%**
  - Steering X 99.994%, Steering Y 99.969%, Rudder 99.993%,
    Throttle 99.976%
  - max normalized errors: 0.0083 / 0.0225 / 0.0086 / 0.0104
- More passes oscillate (80 passes dropped to 99.907%); raw-demand mode
  improved throttle to 99.95% but hurt Steering Y; direct impulse mode
  remained poor (min ~89.7%).

## Force-input impulse servo (ADR-012)

- Added `src/brain/learning/impulse-servo.ts`: force demand in [-1,1]
  integrates at bounded surface/throttle rates, zero force holds the
  lever, external `disturb()` models wind/tactile yoke movement.
- Tensor map JSON gained an `actuator` block (`outputSemantics: "force"`,
  `integration: "rate_limited"`, `holdOnZero: true`,
  `tactileFeedback: "delta"`, max surface/throttle rates).
- Takeoff design trials (paper §5.2): absolute pattern 99.75% Steering Y;
  direct linear impulse target 88.58%; raw-demand + rate-limited force
  servo 99.853% Steering Y / 99.90% throttle (best current).
- Tests: `test/brain-impulse-servo.test.ts` (hold on zero, pull/push
  integration, limits, tactile disturbance correction) + actuator map
  check. Full suite: **818 checks passed, 0 failed**.
- UX chart note: `FlightSchoolShow` still flies the legacy
  `AiPilot`/`ServoPolicy` path, which springs toward neutral and updates
  at 5 Hz; the new tensor map/impulse path is not wired into the UX yet.

## Configurable tensor map (ADR-011)

- Added `config/learning/tensor-map-default.json` declaring inputs
  (instruments 7, tactile 3, goal 6, phase 21), outputs (Steering X/Y,
  Rudder, Throttle), internal/goal delta banks, tensor ranks/axes/
  dimensions and typed connections (`what` = goal deltas, `how` =
  internal deltas).
- Added `src/brain/tensors/tensor-map.ts`: fail-closed `loadTensorMap`,
  `defineTensorMap` (configuration as code) and `DEFAULT_TENSOR_MAP`
  imported from the JSON file (`resolveJsonModule` enabled in both
  tsconfigs). Lesson sample channels, scales, labels, delta banks and
  goal extraction now derive from the map.
- Tests: `test/brain-tensor-map.test.ts` — JSON/default parity, output
  contract, rank/axis sizes, internal/goal separation, what/how
  connections, fail-closed invalid rank/channel, custom code map.
- Fuzzing: `src/app/tensor-map-fuzz.ts` + `tools/fuzz-tensor-map.mjs`
  mutate the tensor map (channel subsets, temporal/cross-time pairs,
  goal pairs, what/how bank wiring), validate each variant, train the
  deltified policy on a headless lesson, and rank by worst-channel then
  mean AI-vs-instructor servo-line alignment. Test:
  `test/brain-tensor-map-fuzz.test.ts`. `lesson-samples.ts` now accepts
  a `TensorMap` argument so custom variants drive feature construction.

## Deltifying tensor architecture (ADR-009)

- **Goal deltas / what-vs-how split:** `goalDeltaTerms` and
  `temporalGoalTerms` in `delta.ts` add actual-minus-desired and
  desired-change terms with `group: "goal"`. Lesson snapshots now carry
  desired channels (`goal_asi`, `goal_vsi`, `goal_head`, `goal_pitch`,
  `goal_bank`, `goal_throttle`) derived from reference errors, and both
  pattern and dynamics banks are split into `INTERNAL_*` (how) and
  `GOAL_*` (what) term lists. Pattern delta terms: 69 internal + 12 goal
  = 81 (+12 context = 93); dynamics: 145 internal + 12 goal = 157.

- New `src/brain/tensors/delta.ts`: `DeltaTermSpec` (`left(t) -
  right(t-lag)`), `Deltifier` with explicit-unknown history, `DeltaRuleSpec`
  (`A - B > C -> K`) and `DeltaRuleTensor` emitting a named-axis
  `TensorFrame` (`DeltaRules` multi-label + confidence). Helpers build
  same-time cross-channel, temporal same-channel, cross-time
  different-reading and explicit-pair terms.
- `src/app/lesson-samples.ts`: pattern and dynamics inputs are now delta-only
  (no absolute readings or constant flags): same-time perception deltas,
  temporal perception/control deltas, curated cross-time pairs, and
  `perception(t) - control(t-1)` dynamics deltas, plus relational reference
  errors (`target - reading`), accumulated error/heading deltas, rates and
  `alpha - pitch`. Deltas are scaled by 1/2 to stay in `[-1,1]`.
- `src/app/boot-curriculum.ts`: dynamics and policy secondary-loss gradients
  flow through the delta features back to the four control channels.
- `src/app/control-chart.ts`: control-trace vertices are drawn every 2 px.
- Tests: `test/brain-delta.test.ts` (term construction, translation
  invariance, unknown gaps, rule/tensor outputs), updated hybrid-pretrain
  and control-chart expectations. Full suite: **763 checks passed, 0
  failed**; comprehensive e2e controls 99.72/99.70/99.81/99.38%, instruments
  99.26–99.81%.
- Sampling note: simulator physics remains the golden-frozen 50 Hz (20 ms)
  clock; the delta architecture accepts lag ticks and can run at 2 ms once
  the physics clock contract is changed and re-frozen.

## Boot dialog: the endless grouped Flight School, now with backprop

- The initial Flight School dialog is the original **endless** classroom
  screen again (`src/app/main.ts` `bootTraining`): ten Astra cubes with
  pulsing synapses, a filling bar, the live briefing table, and the DONE
  button ("stop the endless classroom and fly") as the only way into
  the world. DONE freezes whatever the brain has become at that moment.
- The briefing sheet shows **one row per tensor** (all ten Astra tensors),
  followed by **every Flight School lesson**, arranged in progression
  groups with a visual separator per group
  (`src/app/boot-groups.ts`): deterministic tensors → basic flight
  (including basic climbs/descents/turns) → takeoff → steep turns →
  stall recovery → spin recovery → comprehensive flight. The TRAIN and
  NEXT GROUP buttons are gone: every group header is marked `TRAINING`
  and all groups run simultaneously.
- Each group owns a **Web Worker** (`boot-group-worker.ts`). The host
  seeds one `SharedArrayBuffer` of tensor weights (`SharedBrainWeights`);
  every worker attaches `MlpClassifier` views to those same cells and
  backprops into them on its own schedule. There is no active group, no
  barrier, no lock and no `Atomics` — the threads deliberately race.
  One lesson iteration costs **`tensorIterations` (100 by default)**
  tensor backprop iterations, then one pass over that group's lessons.
  The four perception classifiers (`FlightTensor · PitchClass`,
  `FlightTensor · BankClass`, `LocationTensor · AltitudeBand`,
  `EnergyTensor · StallMargin`) are trained on labelled episodes split
  by complete episode, with no truth leakage into inference features.
- **Trusted intermediate supervision** (`lesson-samples.ts`,
  `MlpClassifier.outputError/inputError/trainWithOutputError`): the
  instructor's twin flies each lesson deterministically; the lesson's
  commanded **servo stops** (four channels, plus hold) supervise a lesson
  head whose inputs are the already trained tensors' outputs (trusted as
  pseudo-targets), and that servo error is propagated back into the
  tensors too — error flows both ways, as specified.
- Accuracy is measured **where each scenario backpropagates from**: the
  perception tensor outputs on the initial class rows, the servo outputs
  on the flight-lesson rows (`accuracy @ output` in the briefing table).
  The filling bar is the mean over **all** scenario rows (`totalAccuracyOf`):
  a row whose accuracy is not yet computed contributes 0, so the bar reads
  100% only when every row is 100%, not merely when the group schedule has
  advanced.
- Only DONE ends the classroom, freezing the four checkpoints into a
  `PretrainedBrain` transplanted into the live Astra stack; the legacy
  flight stack starts from its priors and adapts online (Stage B
  Hebbian). `?pretrain_iterations=N` auto-presses DONE after N chunks
  for tests.
- Cross-origin isolation headers (`Cross-Origin-Opener-Policy: same-origin`,
  `Cross-Origin-Embedder-Policy: require-corp`) are set by the dev server,
  the standalone/Wasmer server and Vite dev/preview so `SharedArrayBuffer`
  is available. When isolation is unavailable the host falls back to the
  headless interleaved loops.
- Tests (`test/brain-boot-pretrain.test.ts`, `test/brain-pretraining.test.ts`):
  full curriculum coverage, shared-buffer writes visible across classifiers,
  one worker per group with one shared buffer, worker progress messages,
  100-step cadence, trusted-backprop gradient, DONE freezing,
  deterministic headless checkpointing, idempotent stop, monitor wiring.
  The real worker race is intentionally nondeterministic.

## Graphics pipeline migration to `imperfect-graphics`

- The local rendering pipeline (`src/pipeline/**`, 21 files) was deleted;
  the app now consumes the sibling workspace library `imperfect-graphics`
  (reached via this repo's `imperfect-graphics` symlink).
- App code (`main.ts`, `cockpit.ts`, `render-state.ts`,
  `ground-render.ts`) imports the package directly:
  `import ... from "imperfect-graphics"` (no local shim module).
- Toolchain: both tsconfigs switched to `module: esnext` +
  `moduleResolution: bundler` (needed for the library's extensionless
  specifiers; SkyNERD's own `.js` specifiers still typecheck — bundler
  mode maps them to `.ts`), with `paths` mapping the package to
  `./imperfect-graphics/src/*` and `preserveSymlinks: true` so tsc emits
  the library into `build*/imperfect-graphics/`. The build scripts run
  `tools/fix-graphics-imports.mjs` after every tsc pass to give the
  emitted library files `.js` import extensions (the browser is
  unbundled — dev-server serves `build-web/` raw — and Node ESM also
  requires extensions). The dev server re-runs the idempotent fixer
  after each `tsc --watch` rebuild. Runtime resolution of the bare
  package specifier: an import map in `index.html` for the unbundled
  browser, `tools/graphics-loader.mjs` (registered by
  `tools/test-run.mjs`) for Node tests, and `vite.config.js` alias for
  real `vite build` runs.
- `test/pipeline.test.ts` now gates the LIBRARY's laws through the same
  door, with an explicit migration check (surface exports present;
  local `src/pipeline` gone). Geometry expectations updated to the
  library's current truth (position+uv quad stride 20 B; cone
  20 verts / 48 indices / 32 B stride).
- Verification: `tsc -p tsconfig.json`, `tsc -p tsconfig.web.json`,
  `node tools/fix-graphics-imports.mjs` (idempotent), `node --check
  dev-server.mjs`, and `node build/test/run.js` → **674 checks passed,
  0 failures**.

All milestones M0–M11 implemented in `src/brain/**` beside the untouched,
golden-frozen `src/learning/**` stack (ADR-002). Every milestone gate ran
with the existing commands:

- `tsc -p tsconfig.json` (exit 0, strict)
- `node build/test/run.js` (**581 checks passed, 0 failed**; original
  236 checks unchanged and still passing)

## Milestone log

### M0 — Repository and simulator reconnaissance: COMPLETE
- Deliverable: `docs/implementation/discovery-report.md`.
- Findings: synthetic 1111 kg battle-C172 simulator; no force sensors;
  no sensor-error model; no log-sigmoid scheduler (ISRLU stun sweep is
  the legacy baseline, ADR-001); frozen Python-parity learning stack.
- Gate: PASS (236/236 baseline checks).

### M1 — Core tensor contracts and deterministic time: COMPLETE
- `src/brain/core/`: branded ids, `SimClock`/`FrameOrdering`,
  `AxisSpec`/`AxisActivation` (cardinality, finite values, confidence,
  normalization, explicit unknown vs zero), `TensorSpec`/`TensorFrame`
  preserving `A x B -> C x D` named axes, JSON round-trip.
- Tests: `test/brain-contracts.test.ts` — cardinality, NaN/Inf,
  unknown vs zero, stale/out-of-order, normalization, axis order across
  serialization, unflattened shape notation. Gate: PASS.

### M2 — Simulator adapter, recording and replay: COMPLETE
- `src/brain/adapters/`: `SensorFrame` (raw channels, units, frames,
  validity, confidence, separate `TruthFrame`), `SimulatorPlant`
  (deterministic seed reset, separate commanded vs measured actuators),
  `EpisodeRecorder`/`EpisodeReplay` JSONL, unit conversions.
- Tests: `test/brain-adapter.test.ts` — exact replay, absent sensor
  invalid, unit conversions, command/measurement separation. Gate: PASS.

### M3 — Axis encoding and perception tensors: COMPLETE
- `src/brain/config/profile.ts` (versioned profile; synthetic model
  constants, ADR-004); `src/brain/tensors/encoding.ts` (soft scalar,
  cyclic sectors, multi-label, confidence); LocationTensor,
  FlightTensor, ControlsTensor (force-based, synthetic fixture only,
  ADR-003).
- Tests: `test/brain-perception.test.ts` — centres, adjacent classes,
  0/360 wraparound, force polarity, invalidity propagation, no truth
  leakage, held-out dataset metric (100% agreement on 1440 frames).
  Gate: PASS.

### M4 — EnergyTensor and ManeuverTensor: COMPLETE
- AoA-based StallMargin with explicit unknown (ADR-005); asymmetry /
  departure require configured evidence; multi-scale sim-time windows,
  hysteresis, phase machine, frame-loss robustness.
- Tests: `test/brain-energy-maneuver.test.ts`. Gate: PASS.

### M5 — MissionTensor and IntuitionTensor: COMPLETE
- Schema-validated `MissionRequest` (reject reasons), MissionProposal;
  IntuitionTensor perception-only input guard, hazard/severity/
  recovery-profile/urgency/authority proposals, abstention on unknown
  hazard/unconfigured profile.
- Tests: `test/brain-mission-intuition.test.ts`. Gate: PASS.

### M6 — Deterministic ActionArbiter: COMPLETE
- Priority state machine with explicit reason codes, envelope guard,
  configured fallback; A1–A10 cases + 200 randomized envelope/determinism
  property checks; no learning hook.
- Tests: `test/brain-arbiter.test.ts`. Gate: PASS.

### M7 — ServoTensor with non-learning baseline: COMPLETE
- Bounded supervisory demands (7/7/5/7) and continuous lever targets with
  independent clamp + rate limit; deterministic closed-loop `BrainFlight`
  runner with complete action/response log and baseline metrics
  (500 ticks, alive, mean|VS| 2.53 m/s, effort 0.889).
- Tests: `test/brain-servo.test.ts`. Gate: PASS.

### M8 — Actuator feedback, ErrorTensor, OutcomeEvaluator, PlasticityGate: COMPLETE
- Separate commanded/measured tracking, saturation/fault detection,
  signed error conventions, nine-component OutcomeVector, lexicographic
  safety modulator, explicit gate block reasons.
- Tests: `test/brain-outcome.test.ts`. Gate: PASS.

### M9 — Hebbian eligibility traces and shadow learning (+ Appendices A/B): COMPLETE
- Sim-time exponential traces (short/long), sparse weight store with
  bounds and exact checkpoints, reward-modulated updates, off/shadow/
  sim_experiment modes, anti-Hebbian declared groups, pair-based STDP
  reference rule with arrival-time delays and independent flags, event
  encoder, per-neuron temporal instrumentation (tick barriers, delivery
  delays, EMA readout, overflow/stale failure).
- Tests: `test/brain-learning.test.ts`, `test/brain-temporal-stdp.test.ts`
  — shadow replay byte-identical to learning-off; all Appendix A/B
  acceptance items covered. Gate: PASS.

### M10 — Controlled experiments and ablations: COMPLETE
- `src/brain/evaluation/`: metrics with deterministic bootstrap CIs,
  config hashing, paired-seed runner (B0/B1/H1/H2/H3/A1–A4), report
  formatter; config `experiments/configs/astra-v01-default.json`.
- Run artifact: `experiments/results/astra-v01-default-f132d2f0a3ad9b29/`
  (20 seeds × 3 scenarios × 9 variants, config hash
  `f132d2f0a3ad9b29`). Negative result retained: H1/H2/H3 control metrics
  equal B1 in v0.1 because learned weights are not yet wired into Servo.
- Tests: `test/brain-experiments.test.ts`. Gate: PASS.

### M11 — Robustness, fault and generalisation campaign: COMPLETE
- `src/brain/adapters/fault-injection.ts` (sensor noise/delay/dropout/
  bias/stuck; actuator lag/saturation/stuck/reversed);
  `src/brain/evaluation/robustness.ts` (11 fault cases, OOD detection,
  extended-adaptation weight drift).
- Run artifact: `experiments/results/astra-v01-robustness-1fc6c9c6f76e0614/`
  (10 seeds, hash `1fc6c9c6f76e0614`).
- Tests: `test/brain-robustness.test.ts`. Gate: PASS.

## Gap-closure pass (after full audit against plan + appendices)

- **Fail-closed config loader** (`src/brain/config/loader.ts`, JSON config
  under `config/learning/`, aircraft profile JSON under
  `config/aircraft_profiles/`): rejects missing mode-required values,
  placeholders, hardware I/O, trainable arbiter, empty anti-Hebbian groups.
- **Contract polish:** `SensorFrame` schema version, `TensorSpec` profile
  config version (serialized), `FrameOrdering.assertFresh`, declared
  input-axis validation (`missingInputs`), active-feature top-K cap with
  truncation logging (`src/brain/mapping/active-feature-set.ts`).
- **Schemas & fixtures:** `data/schemas/*.json`, labelled fixtures in
  `data/fixtures/` (mission requests + hazard/profile catalogue).
- **Property suite:** `test/brain-gap-closure.test.ts` covers all §11.2
  properties (finite outputs, cardinality, confidence monotonicity, safe
  servo bounds, off/shadow invariants, bounds, arbitration determinism).
- **Stage A pretraining** (`src/brain/learning/pretraining.ts`,
  `tools/run-pretraining.mjs`): deterministic MLP, episode-level split,
  frozen checkpoints, per-class precision/recall/F1/confusion/ECE
  (`classificationMetrics`), artifacts in `experiments/checkpoints/` and
  `experiments/results/astra-pretrain-2a5eeea6c37dcfea/`.
- **Appendix A.7 comparison** (`src/brain/temporal/scheduler-comparison.ts`,
  `tools/run-gap-experiments.mjs`): legacy ISRLU stun scheduler vs
  per-neuron / projection-delay / per-synapse-delay / history-axis /
  EMA-readout modes on one recorded episode; report in
  `experiments/results/astra-scheduler-comparison-4482ee01a81ff9ca/`.
- **Appendix B gaps:** continuous differential-Hebbian baseline
  (`differential-hebbian.ts`), conjunction/context gating
  (`conjunction.ts`), STDP timing + delay sweeps
  (`src/brain/evaluation/stdp-sweeps.ts`, report in
  `experiments/results/astra-stdp-sweeps-9aa1592ca6dc03d2/`).
- **Guarded learned servo bias:** `LearnedServoMap` applies bounded
  power-demand bias only in `sim_experiment`; off/shadow outputs remain
  identical. Experiment artifacts refreshed as `astra-v03-default`
  (hash `a7cb1bdd94726453`); H1 differs from B1 on some metrics.
- **Expanded metrics & forgetting:** experiment summary now includes
  fallback/critical-envelope/proposal-rejection/update-magnitude metrics;
  robustness report adds mean weight, saturation count and a forgetting
  probe (unrelated retention 1.0, delayed negative modulation reduces).
- **ADR-007:** CPU-first tensor compute; WebGPU tensor service deferred
  pending profiling case + parity harness.

Final suite: **655 checks passed, 0 failed**; original 236 frozen-stack
checks unchanged.

## UX update — all tensors in the live AI State table and boot dialog

- **Boot dialog (initial Flight School screen)**: `src/app/boot-brain.ts`
  now draws TEN cubes — Mission, Intuition, Location, Flight, Energy,
  Controls, Maneuver, Servo, ActuatorFeedback, Error — in three tiers
  (perception / proposals / action+evaluation) with synapses following
  the plan §2.1 dataflow (Intuition never receives the servo command).
  Cube fill is the per-tensor classification-confidence EMA accumulated
  across the whole classroom session (`BootTrainer.monitorSubject` feeds a
  read-only `AstraMonitor` on the champion student's live aircraft).
  The legacy 8-cube layout and `tensorCounts` were removed.
- The live AI State table continues to show all ten Astra tensors during
  school learning and drone-attack flight (previous UX commit).

- `src/app/astra-monitor.ts`: read-only `AstraMonitor` observing any live
  `Aircraft` at the 5 Hz decision cadence (perception → Mission/Intuition →
  ActionArbiter → Servo demands → ActuatorFeedback/Error, plus shadow
  learning proposals). Never writes to the aircraft or controls.
- `src/app/main.ts`: AI State table now shows every Astra tensor —
  Mission, Intuition, Location, Flight, Energy, Controls, Maneuver, Servo,
  ActuatorFeedback, Error — plus an arbiter/learning column (source, mode,
  reason, agreement, hazard, shadow-learning proposals). Works in the
  flight school (learning) and the drone-attack game (in flight) for the
  selected aircraft; horizontal scroll styling added in `web/style.css`.
- `test/brain-ux-monitor.test.ts` verifies all ten tensors populate live,
  honest unknowns (force channels), decision cadence and zero control writes.
- Final suite: **669 checks passed, 0 failed**; `tsc -p tsconfig.web.json`
  also compiles the browser app cleanly.

## AI State control trace chart

- The in-game AI State tab now has a control-trace panel above the Astra
  table. Four stacked faces — **Steering X**, **Steering Y**, **Rudder**,
  **Throttle** — draw the instructor and AI lines with a 25%-opacity band
  between them (`src/app/control-chart.ts`).
- `src/app/control-trace.ts` records both hands at every 50 Hz simulation
  tick (one vertex per 20 ms), retaining six seconds of history and
  resetting at each new attempt. `SoloFlight` exposes the instructor twin's
  eased levers and the AI pilot's own proposed levers; the chart remains
  read-only and is hidden for the instructor-less drone-wave scenario.
- `test/brain-control-chart.test.ts` covers the channel names/order, 20 ms
  cadence, bounded history, per-frame vertices, band closure/opacity, and
  live instructor/AI sampling.

## Stage A continuous control/perception objective

- Lesson datasets now record every 20 ms instructor transition with four
  continuous controls and ten perception outputs: ASI, VSI, ALT, HEAD,
  PITCH, BANK, RPM, and tactile Steering X/Y/Rudder
  (`src/app/lesson-samples.ts`). The old discrete servo-stop classifier is
  no longer the lesson objective. By default each lesson records the whole
  instructor flight from spawn to landing; `lessonTicks` remains an
  explicit test-only cap.
- `src/app/boot-curriculum.ts` trains an element-gated `PatternPolicy`
  (`src/brain/learning/pattern-policy.ts`) from relational pattern vectors:
  ALT/HEAD readings, ASI/VSI/PITCH/BANK/RPM, current yoke/rudder, and the
  instructor's bank/pitch/speed/VS/heading reference errors. Each lesson is
  mission-conditioned; each maneuver element owns a proportional control
  bank. No sample index or previous-lever residual is used, so training
  engraves control relationships rather than replaying the trajectory.
  Primary control weight is 4.0. A dynamics regressor learns
  `(perception, controls) -> next perception`; its seven-instrument error is
  a strong secondary constraint (weight 2.0).
- `src/brain/learning/hybrid-regressor.ts` and
  `src/brain/learning/pattern-policy.ts` implement the explicit hybrid
  update from ADR-008: ordinary backprop plus a bounded, local Hebbian term
  modulated by the backprop descent gradient. The four frozen perception
  classifier checkpoints and Stage B online learning remain separate.
- `test/brain-hybrid-pretrain.test.ts` verifies the channel contract, every
  tick transition recording, finite gradients, error reduction and a
  measurable hybrid-versus-pure-backprop difference.
- `test/brain-comprehensive-e2e.test.ts` uses the REAL boot defaults to run
  the full 24,031-frame comprehensive flight and requires every control to
  reach 99% / 1% tolerance and every instrument to reach 95% / 5% tolerance,
  with per-channel mean, worst-case and within-tolerance diagnostics.

## Known gaps / next allowed work
- WebGPU tensor compute (`GpuTensorService`) is deferred per ADR-007; CPU
  is the deterministic reference implementation.
- Simulator does not support mass/CG/environment variations.
- Pretraining covers two classes as a working pipeline, not a full
  multi-tensor campaign.
- No physical-aircraft or hardware I/O exists by design; no result is
  evidence of real-aircraft safety or certification.
