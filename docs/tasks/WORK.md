# Worklog

## engineering-guidelines

- **Who:** Nexus Auto
- **Started:** 2026-12-21
- **Status:** Done
- **Details:** [docs/tasks/engineering-guidelines.md](engineering-guidelines.md)
- **Completed:** 2026-12-21
- **Summary:** Added root engineering guidelines and applied task bookkeeping and README hygiene to `skynerd_genesis`.

## targeted-module-refactor

- **Who:** Nexus Auto
- **Started:** 2026-12-21
- **Status:** Done
- **Details:** [docs/tasks/targeted-module-refactor.md](targeted-module-refactor.md)
- **Completed:** 2026-12-21
- **Summary:** Split pilots, flora, fault injectors, and episode recorder/replay into focused one-class-per-file modules with compatibility facades; all 893 checks pass.

## contributing-and-agents

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/contributing-and-agents.md](contributing-and-agents.md)
- **Completed:** 2026-12-23
- **Summary:** Added root CONTRIBUTING.md and AGENTS.md adapted to the standalone skynerd-genesis repository, its submodule, deterministic fixtures, task bookkeeping, and verification commands.

## correct-aileron-stall-and-spin

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/correct-aileron-stall-and-spin.md](correct-aileron-stall-and-spin.md)
- **Completed:** 2026-12-23
- **Summary:** Corrected independent lifting-surface AoA/stall forces, Euler angular dynamics and rudder recovery; physics checks pass, one AI tracking check fails pending retraining.

## fix-pitch-teleport

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/fix-pitch-teleport.md](fix-pitch-teleport.md)
- **Completed:** 2026-12-23
- **Summary:** Removed the quaternion snap and replaced it with a pitch-rate limiter; pitch is continuous through the ±30° envelope, 325 checks pass.

## player-trim-keys

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/player-trim-keys.md](player-trim-keys.md)
- **Completed:** 2026-12-23
- **Summary:** Added D/E persistent elevator trim and a cockpit trim gauge; trim regression tests pass.

---

© 2026 Sadhbh Code, Imperfect Protocol, and contributors.

## pluggable-physics-models

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress
- **Details:** [docs/tasks/pluggable-physics-models.md](pluggable-physics-models.md)

## no-ai-player-mode

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Details:** [docs/tasks/no-ai-player-mode.md](no-ai-player-mode.md)
- **Completed:** 2026-12-23
- **Summary:** Added `?no_ai=1` (player-only, no weights/training/tensors, plots kept); traced boot hang to `prepareLesson`'s unbounded takeoff demo loop under corrected rigid-sum physics.

## paused-gpu-rendering

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress
- **Details:** [docs/tasks/paused-gpu-rendering.md](paused-gpu-rendering.md)

## paired-control-surface-aoa-plots

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress
- **Details:** [docs/tasks/paired-control-surface-aoa-plots.md](paired-control-surface-aoa-plots.md)

## create-instructor-phase-ticks

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Details:** [docs/tasks/create-instructor-phase-ticks.md](create-instructor-phase-ticks.md)
- **Summary:** Added `src/learning/instructor-data.ts`, `tools/create-instructor.mjs` (`npm run create:instructor`), generated `weights/instructor-phase-ticks.json` (21 lessons, 12 capped at `100_000` ticks), added 10 simulated seconds idle exit + `DEMO_MAX_TICKS` safety cap to `prepareLesson()`, and wired loading into both the browser app and `tools/unified-network-record.mjs`. All 21 lessons now load in ~2 ms; `build:node` and `build:web` pass; `school.test` passes (130 checks); pre-existing `player-pilot.test` AI tracking failure remains.

## spin-recovery-instructor

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Details:** [docs/tasks/spin-recovery-instructor.md](spin-recovery-instructor.md)
- **Summary:** Updated `StallEntryElement`, `StallWaitElement`, `DropWingElement`, `SpinElement`, `OppositeRudderElement`, and `DiveElement` in `src/learning/school.ts` (no weight retraining): neutral yoke (`aileronOverride: 0.0`) through stall entry at `18°` pitch, opposite aileron with `rudder: 0.0` for spin entry, `SpinElement` waits for `180°` rotation (`Math.abs(r.turned) >= Math.PI`), `OppositeRudderElement` forces strictly neutral yoke (`aileronOverride: 0.0`, `elevatorOverride: 0.0`), and `DiveElement` stays neutral at idle until 70 mph before pulling up at `10°` to 3000 ft. Rebuilt `build:node` and `build:web`, regenerated `weights/instructor-phase-ticks.json`, and traced both spin lessons.

## tune-c172s-physics-and-controls

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Details:** [docs/tasks/tune-c172s-physics-and-controls.md](tune-c172s-physics-and-controls.md)
- **Summary:** Reapplied C172S POH tuning: `aero.ts` (`mass = 1157 kg`, `alphaStall = 17°`, `clMax = 1.50`, `cd0 = 0.030`, `kInduced = 0.0545`, `thrustMax = 2450 N`, linear `engineThrottleFromInput` mapping `0.0 → 0.1` idle), `surfaces.ts` (asymmetric C172S deflection limits and normalized helpers), `school.ts` (`idleThrottle = 0.0`), `player-pilot.ts` (normalized trim `-1..0..1` mapped to full C172S trim tab `-19°..+22°`), `test/physics.test.ts`, `reference/c172-physics-frozen.json`, and `weights/instructor-phase-ticks.json`.

## right-handed-flu-frame

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Details:** [docs/tasks/right-handed-flu-frame.md](right-handed-flu-frame.md)
- **Summary:** Standardized the simulation on right-handed FLU (`+X` forward, `+Y` left, `+Z` up, `X × Y = +Z`): swapped `left_wing`/`left_aileron` to `+Y` and `right_wing`/`right_aileron` to `-Y` in `aero.ts`, normalized `chordwise` before projecting `liftDir`, updated `RigidBody.bank` to `atan2(left.z, up.z)`, aligned top-down `sx(y)` in `main.ts`, updated `test/physics.test.ts` roll-moment sign assertions, and regenerated `reference/c172-physics-frozen.json` and `weights/instructor-phase-ticks.json`. Verified 50 mph right-yoke stall-spin produces `p < 0`, `bank < 0`, `r > 0` (CCW/left), `hdg > 0`, and `dY > 0` (falling left). All 212 checks through `brain-ux-monitor.test` pass; only pre-existing `brain-control-chart.test` AI tracking check fails pending retraining.

## tune-c172-drag-cow

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Details:** [docs/tasks/tune-c172-drag-cow.md](tune-c172-drag-cow.md)
- **Summary:** Raised whole-airframe C172 drag and steepened fixed-pitch prop falloff in `src/physics/aero.ts` (`cd0 = 0.045`, `cdAlpha = 0.12`, `thrustMax = 2600 N`, `propFalloffSpeed = 88 m/s`, `propFloor = 0.25`). Peak climb $V_y$ now lands at `80–85 mph` (`531 fpm`), full-throttle level top speed caps at `~121 mph`, and 140 mph hits `-705 fpm`. Regenerated `reference/c172-physics-frozen.json` (6/6 bit-exact) and `weights/instructor-phase-ticks.json` (`9` lessons now complete cleanly including `level_cruise`, `climb_to_5000`, `descend_to_1000`, `stall_recovery`, and `spin_recovery_left`).

## complete-right-handed-flu

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Details:** [docs/tasks/complete-right-handed-flu.md](complete-right-handed-flu.md)
- **Summary:** Finished the right-handed FLU migration (+X forward, +Y left, +Z up) across physics, cockpit/GPU camera, HUD, instruments, flight-school control laws, guardian, mission/plan headings, adapters, tests, and fixtures. Flipped the vertical-fin side force in `src/physics/aero.ts` (fixing rudder direction and weathercock stability), corrected the cockpit's screen-right axis and compass/pitch-ladder/heading-tape orientation, aligned heading/bank/rate signs in `school.ts`, `instruments.ts`, `simulator-adapter.ts`, `guardian.ts`, `plan-executor.ts`, and `main.ts`, and renamed the second axis `left` throughout. Regenerated `reference/c172-physics-frozen.json` and `weights/instructor-phase-ticks.json`. Right rudder now turns right, right yoke banks right, elevator pulls nose up, and a 60° bank elevator pull stays smooth (p/q/r ≤ 46°/s, no all-surface stall spin). Builds pass; `node tools/test-run.mjs` reaches 212/213 checks with only the pre-existing `brain-control-chart.test` AI tracking failure.

## tame-light-flight-feel

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-24
- **Status:** In progress
- **Details:** [docs/tasks/tame-light-flight-feel.md](tame-light-flight-feel.md)"

## accurate-flight-physics

- **Who:** ASI:One (ASI:Work)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/accurate-flight-physics.md](accurate-flight-physics.md)
- **Summary:** Kept the DATCOM elevator, retuned the C172 to published data (`cmAlpha` 0.9, `cm0` -0.05, `cmDe` 1.155, Cmq floor -12.4, flapped-tail CL envelope ±1.8), and fixed the core integrator bug in `src/physics/rigid-body.ts`: the body-frame Euler equation's `−ω×v` term leaked back into the world velocity because it was converted with the start-of-step axes; attitude now advances first and the conversion uses the new axes, so the flight path follows the nose. Also fixed the AoA chart's wing clobber (`control-trace.ts`), the `clP` sign in the school roll feedforward, stale `vertical_stabilizer` names in tests/chart, and the stale bank sign + thrust model in `tools/verify-c172.mjs`. Takeoff rotation at 61-67 mph preserved; cruise equilibria 91/98/108 mph; pitch-hold +373 fpm at 85.7 mph. Regenerated `reference/c172-physics-frozen.json` and `weights/instructor-phase-ticks.json`. `npm test` reaches the documented 212/213 (only the pre-existing brain-control-chart takeoff-tracking failure).

## genetic-student-pretraining

- **Who:** ASI:One (ASI:Work)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/genetic-student-pretraining.md](genetic-student-pretraining.md)
- **Summary:** Replaced the per-lesson pattern-brain boot with a genetic classroom (`src/learning/genetic-classroom.ts`): N=10 ServoPolicy students fly the curriculum headlessly per generation, fitness = Σ best per-lesson report-card scores, top-5 survive unchanged and the rest are rebred via uniform crossover (`weaveBrains`, extracted from `AiPilot.weaveWith`) + multiplicative Gaussian-bounded mutation (`mutateBrain`). Done freezes the top-5, which land in the classroom as selectable brains: `Solo/Pair: Student i`, `Pair: Player & Student i`, `Pair: Instructor & Student i` (`mode#i` dropdown encoding, live memory swap with park/restore so every student keeps its own Hebbian learning). A selected student's own tensor brain flies (no per-lesson pattern brain); the legacy `Solo: AI` pattern-plan mode remains. 171 new checks in `test/genetic-classroom.test.ts`; full suite green except the documented brain-control-chart takeoff-tracking failure.

## mixed-backprop-hebbian-learning

- **Who:** ASI:One (ASI:Work)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/mixed-backprop-hebbian-learning.md](mixed-backprop-hebbian-learning.md)
- **Summary:** Implemented the mixed backpropagation + Hebbian learning across all eight tensors. `TensorNetwork.decide` now materializes a `FiredTrace` (the sensors' classified cells, the goal's held self-loop, both panels' wire companies + bridge, the servo's moved levers) with every decision; `ServoPolicy.reinforce` fires ALL of them with the signed, eligibility-decayed reward — positive = Hebbian promote, negative = anti-Hebbian noise cancellation. The error wave's hops now attenuate multiplicatively by the local error (the weighted negated difference, the chain rule) instead of the old additive growth, and `teach()` returns its error size. Solo flight learns: `AiPilot.step` runs the twin's error wave and turns the same delta into Hebbian credit (±0.5, matched = promote, deviated = cancel) — previously solo `ai` mode learned nothing. New `test/mixed-learning.test.ts` (8 checks); full suite green except the documented brain-control-chart takeoff-cap failure.

## worker-gpu-pretraining

- **Who:** ASI:One (ASI:Work)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/worker-gpu-pretraining.md](worker-gpu-pretraining.md)
- **Summary:** Pre-training now runs on a fixed pool of 4 Web Workers (the M2's performance cores): `pretrain-worker.ts` flies each worker's student slice on ShadowFlights (error wave + per-observation Hebbian/anti-Hebbian every window), `pretrain-orchestrator.ts` dispatches classes with a fresh random sample budget per class (the GA's mix-and-match trigger), breeds between classes (top-5 elites survive, N−5 rebred via crossover + mutation), and the boot table shows tensors (real per-tensor memory-update counts) and flight lessons (total samples, current-class samples, iterations) — no student rows. Done freezes the k-best into the classroom, still learning in flight. Offline weights training untouched (classic backprop). GPU: memory-gather kernel + resident banks + CPU-fallback parity landed in `src/brain/gpu`; the sparse-map recall oracle is the documented remaining step (see the task doc's honest caveat). 13 new checks; suite green except the documented brain-control-chart failure.

## player-flaps-wheel-brakes

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/player-flaps-wheel-brakes.md](player-flaps-wheel-brakes.md)
- **Summary:** Added player-only four-detent wing flaps (F/R) and independent left/right main-wheel toe brakes (C/V; trim remains D/E). Flaps are separate `left_flap`/`right_flap` lifting surfaces at wing hinge stations with their planform area deducted from the parent wing panels, local-airflow/wake loads, lift/drag/stall/pitching-moment increments, 6°/s slew, and Vfe limits (110 KIAS at 10°, 85 KIAS at 20°/30°). Wheel brakes act at the existing main-wheel contact patches through a shared tyre friction circle with differential-braking yaw, slew, and diagnostics. `Aircraft`/`RigidBody` accept optional neutral-default auxiliary controls so AI/instructor stay neutral; player targets propagate only through `player`/`both-player`; cockpit selector/toe-brake indication and recorder fields added. Regenerated `reference/c172-physics-frozen.json` via `tools/freeze-physics.mjs` because splitting out the flap force points changes local-flow distribution slightly. `auxiliary-controls.test` passes (207 checks); builds pass; full suite still hits only the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## flap-aoa-plots

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/flap-aoa-plots.md](flap-aoa-plots.md)
- **Summary:** Added `left_flap`/`right_flap` to the left/right wing SURFACE AoA faces alongside wing and aileron, with deeper colour (`0.35×` vs wing `0.5×`) and stronger stroke (`1.8 px` vs wing `1.0 px`). Updated live readouts, `AOA_SURFACES` (now 10 lifting surfaces), and control-chart plot tests.

## flaps-balloon-and-bindings

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/flaps-balloon-and-bindings.md](flaps-balloon-and-bindings.md)
- **Summary:** Restored `R` as the flight restart key and moved Flaps Up to `G` (`F`/`G` flap detents, `C`/`V` wheel brakes; `KeyR` no longer captured by player controls). Moved `left_flap`/`right_flap` force points onto the wing quarter-chord line (`x = 0`) with the wing centroid preserved, removing the excessive trailing-edge nose-down moment so flap extension balloons the aircraft: from trimmed cruise, full flap extension raises VSI from about -0.7 to +1.4 m/s after 3 s (net +2.1 m/s) and pitches the nose up instead of down. Updated aerodynamic tests, added a trimmed-cruise balloon regression check, updated control hints, and regenerated `reference/c172-physics-frozen.json`. Builds/typechecks pass; `auxiliary-controls.test` passes 209 checks; full suite still stops only on the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## flap-aoa-plot-visible

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/flap-aoa-plot-visible.md](flap-aoa-plot-visible.md)
- **Summary:** Made flap AoA diagnostics report the local airflow angle relative to the deflected flap chord (`rotateAroundAxis` about span/dihedral) while keeping flap force/stall physics on the parent-section incidence + hinge circulation increment. The SURFACE AoA plot now separates the thicker deeper flap trace from the wing trace as flaps extend (10°/20°/30° deflection), with a regression check on `surfaceAoAsFromDiag`. Builds/typechecks pass; `auxiliary-controls.test` passes 210 checks; full suite still stops only on the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## hinged-surface-aoa-plots

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Status:** Done
- **Completed:** 2026-12-25
- **Details:** [docs/tasks/hinged-surface-aoa-plots.md](hinged-surface-aoa-plots.md)
- **Summary:** Fixed the stabilizer/elevator AoA plot showing one line: the elevator is hinged in physics, but its diagnostic alpha was the fixed parent stabilizer incidence, so it plotted over the stabilizer trace. `SurfaceAeroDiag.alpha` now uses the deflected chord for both flaps (trailing-edge-down -> `alpha + deflection`, correcting the prior sign) and elevators (trailing-edge-up -> `alpha - deflection`), while force/stall models keep parent-section incidence and circulation increments. Added physics/auxiliary regression checks; node/web builds and typechecks pass; full suite still stops only on the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## nexus-medium-pretraining-plan

- **Who:** Nexus Medium (executing planner plan)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/nexus-medium-pretraining-plan.md](nexus-medium-pretraining-plan.md)
- **Summary:** Rebuilt pre-training around atomic whole lessons (fixed 60,000 samples per student per lesson, early flight restarts the same lesson, 0/N→N/N wrap, per-lesson completion counts where 10 students = 10 iterations, generation-barrier weights-only GA) with the two-group table (`TENSORS POST-TRAINED`, `GROUPED FLIGHT LESSONS`); students keep stable ids/rng streams and independent deep copies of the AI baseline derived from `weights/unified-tensor-network.csv`, and Done returns all N brains in Student 1..N order. Replaced the single Controls dropdown with independent `PIC` (Player/Instructor/AI/Student 1..N; default Player) and `Student` (None/AI/Student 1..N) selects, added Drone Attack default seating (pair 1 Instructor+AI, later pairs Student 1+2..9+10 wrapping) with per-drone brain copies and seated labels, and added Scenario 2: Free Flight (runway start, touchdown stays alive, full-stop landing ends without auto-advance, restart respawns). New/extended tests: `test/pretrain-orchestrator.test.ts`, `test/nexus-medium.test.ts`; full suite green except the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## pretrain-table-diagram-and-lesson-accounting

- **Who:** Nexus Medium (executing planner correctness pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/pretrain-table-diagram-and-lesson-accounting.md](pretrain-table-diagram-and-lesson-accounting.md)
- **Summary:** Replaced the legacy 8-tensor boot-table rows with a direct projection of the 3D architecture diagram's 9 tensor nodes (Inertial, Navigation, Interoceptive, Controls, Temporal, Manoeuvre, Intuition, Skills, Executive) using `humanizeLabel`; removed `TENSOR_ROW_NAMES` and the legacy `tensorFireCounts`/`tensorFires` plumbing, showing diagram activity in row details and `–` accuracy for tensor rows. Added per-lesson accuracy streaming/aggregation (`LessonProgress.accuracy`, `PretrainProgress.lessons[].accuracy`, retained `result.best` at generation end) and fixed per-lesson sample/iteration accounting so completed lessons hold `N/N` instead of dropping to `0/N` while active lessons keep their own `0/N → N/N` counter and invariants. Set `PRETRAIN_STUDENTS = 4`, `PRETRAIN_ELITES = 2` (5 independent brain models: AI + Student 1..4), derived UI counts from constants, and deep-copied model snapshots twice in Drone Attack so every drone owns an independent copy. Implemented the Free Flight mission state machine (`runway-roll → rotate → climb-to-1000 → air-time → land-on-runway → stopped`, plus `failed` for crash/out-of-bounds/30 min cap) with runway-only landing geometry (`RUNWAY`/`isOnRunway` in `src/core/world.ts`), full-stop zeroing, explicit failure narration, and restart reset. Added pure Node-testable `pretrain-boot-rows.ts` and tests for diagram alignment, distinct per-lesson accuracies, two-generation sample/iteration consistency, N=4 brain inventory, Drone Attack pairs/copies, and Free Flight states. Full suite green except the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## whole-model-pic-student-and-freeflight

- **Who:** Nexus Medium (executing revised planner pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/whole-model-pic-student-and-freeflight.md](whole-model-pic-student-and-freeflight.md)
- **Summary:** Switched the AI/Student brain path to whole `UnifiedNetworkSnapshot` models (`cloneUnifiedSnapshot` deep-copies every bank; `getAiBaselineSnapshot` returns a fresh clone of the loaded CSV model; pre-training fine-tunes students through `UnifiedManoeuvreBrain` and GA recombines/mutates whole-model banks only). Made PIC the sole controller selector (`Player`/`Instructor`/`AI`/`Student i`, no `both-*`), with Student as a separate learning-only brain whose updates persist on canonical student instances without affecting PIC; added live PIC/Student brain swapping, active-model `AstraMonitor` snapshots, and PIC-vs-Student control trace/chart fields and labels (`Student=None` hides the orange series). Updated Drone Attack to store whole-model copies, seat stored originals for pairs 1–3 and fresh copies from pair 4 onward, and isolate per-drone working brains. Fixed Free Flight bounds with a 9000 m mission area, non-dead bounded-mission narration, and removed the runwayM+0.5 ground tolerance so flight near 100 ft is airborne. Updated tests for whole-model equality/isolation, PIC×Student invariants, early-Done AI vs Student 1 equivalence, Drone Attack source rules, and Free Flight bounds. Full suite green except the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## second-seat-dropdown

- **Who:** Nexus Medium (revised planner pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/second-seat-dropdown.md](second-seat-dropdown.md)
- **Summary:** Renamed the second dropdown to `Second Seat` with the 8 options `None`, `Instructor`, `Passenger`, `AI`, `Student 1..4`; PIC remains the sole controller selector. `Second Seat = Instructor` plots the deterministic instructor hand as the orange comparison line, `Passenger`/`None` hide the orange line/band, and `AI`/`Student i` remain separate learning-only whole-model brains. Updated `seating.ts`, `index.html`, `main.ts`, `school-show.ts`, `SoloFlight`, tests, and probes. Node/web builds clean; suite passes 378 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## panel-collapse-scenario-sync

- **Who:** Nexus Medium (revised planner pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/panel-collapse-scenario-sync.md](panel-collapse-scenario-sync.md)
- **Summary:** Added the pure `dragPanelWidth()` 64 px collapse/reopen law for the map and plots grips (`map-hidden`/`plots-hidden` classes, independent `syncPlotsVisibility()` for data-driven hides, resize preserves hidden state) and changed full-screen `#leftPanel` to `rgba(8, 19, 29, 0.20)` with no backdrop blur. Added `FlightSchoolShow.currentScenario()` and `refreshScenarioDropdown()` using pure `syncLessonScenario()` so auto/manual Next Manoeuvre keeps `state.scenario`, `els.scenario`, and the fullscreen mirror in sync while leaving Drone Attack and Free Flight untouched. Node/web builds clean; suite passes 385 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## ai-pristine-second-seat-learning

- **Who:** Nexus Medium (final revised planner pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/ai-pristine-second-seat-learning.md](ai-pristine-second-seat-learning.md)
- **Summary:** Enforced that instance 0 (`AI`) never learns anywhere: `Second Seat = AI` now uses the pristine snapshot with learning disabled (comparison-only orange line), while `Second Seat = Student i` learns continuously from the PIC's actual lever commands and persists in `students[i - 1]`; `Instructor`/`Passenger`/`None` update no weights. Added an AI-pristine Second Seat check. Node/web builds clean; suite passes 386 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## tensor-dimension-notation

- **Who:** Nexus Medium (quick visual pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/tensor-dimension-notation.md](tensor-dimension-notation.md)
- **Summary:** Added `formatTensorShape()` / `formatTensorDimensions()` and audited numeric input/output axes for all 9 tensors in `UNIFIED_TENSOR_SPECS`; tensor cube labels now render one canonical `input shape -> output shape` string (e.g. `5×1 -> 33×1`, `2×1 -> 32×1`, `21×1 -> 21×1`), with rank/dims derived from axes and no duplicated `· dims` in info/hover/cube labels. NavigationTensor's audited input stays 2 raw readings -> 32 fuzzy classes. Node/web builds clean; suite passes 390 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## tensor-actual-dimensions

- **Who:** Nexus Medium (T9 revised pass)
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/tensor-actual-dimensions.md](tensor-actual-dimensions.md)
- **Summary:** Updated tensor dimensionality to show audited actual stored shapes: relays Inertial/Navigation/Controls render `63×1`, `32×1`, `42×1` with no arrow; Temporal `480×1`, Manoeuvre `21×67`, Skills `21×21` own-shape only; genuine vector tensors render `596×1 -> 5×1` (Interoceptive), `372×1 -> 1×1` (Intuition), `546×1 -> 4×1` (Executive). `formatTensorDimensions` handles empty input axes as own-shape only. Node/web builds clean; suite passes 391 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` takeoff-tracking failure.

## diagram-description-taxonomy

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/diagram-description-taxonomy.md](diagram-description-taxonomy.md)
- **Summary:** Added ordered `READINGS`/`PARAMETERS`/`INPUTS`/`STORES`/`OUTPUTS` node field taxonomy (`architecture-fields.ts`) and populated honest fields for every architecture node. Fuzzy encoders now show readings/parameters/outputs; relay and derived tensors show `STORES` only (NavigationTensor: `ReLU fuzzy classes: ALT, HEAD`); genuine tensor consumers show `INPUTS`; spec providers show `PARAMETERS`. Selection info panel and hover balloon both render the same ordered rows via `nodeFieldRows`, omitting empty fields. Node/web builds clean; suite passes 396 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` failure.

## diagram-field-dimensions-and-training-status

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/diagram-field-dimensions-and-training-status.md](diagram-field-dimensions-and-training-status.md)
- **Summary:** Completed the expanded T10 requirements: added `PASS-THROUGH` and `TRAINING` rows (ordered after `OUTPUTS`) and dimensions on every non-training listed item across all architecture nodes. `IntuitionTensor` now shows its stored `21×372 -> 21×1` per-manoeuvre bank, the explicit 372-feature `INPUTS` breakdown (284 current+delta, 22 Skills, 66 Manoeuvre), `1×1` urgency output, and `PASS-THROUGH` metadata (parameters 66×1, manoeuvreIndex/phaseIndex/headTo 1×1). Every node's `TRAINING` row and description state deterministic vs learned/evolved/online-trained status with rationale and fixed safety guards. Node/web builds clean; suite passes 397 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` failure.

## diagram-labels-below-balloons

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/diagram-labels-below-balloons.md](diagram-labels-below-balloons.md)
- **Summary:** Raised the selection info description balloon (`#bootInfo`, z-index 40) and hover balloon (`.brain-tooltip`, z-index 50) above the diagram label overlay (`#bootLabels`, z-index 20) so labels no longer draw on top of description balloons.

## deep-dive-documentation-and-links

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/deep-dive-documentation-and-links.md](deep-dive-documentation-and-links.md)
- **Summary:** Created the docs/documentation deep-dive set (README, chapters 01–11, glossary, CONTRIBUTING, REVIEW_CHECKLIST, 07 component pages for all 9 tensors plus fuzzy/plan/spec providers, and 08 per-tensor ML pages) with metadata blocks, T10 taxonomy, audited dimensions, training status, code references and limits. Added `src/app/documentation.ts` node-to-GitHub mapping for every architecture node, `Read documentation →` link in the boot info panel, header `Documentation` link in `index.html`, and CSS. Added `tools/docs-check.mjs` (lint/links/spell) with `tools/docs-dictionary.txt` and npm docs scripts; added T11 mapping/link tests. Node/web builds clean; docs-check all green; suite passes 402 checks through `nexus-medium.test` with only the documented pre-existing `brain-control-chart.test` failure.

## solid-buildings-and-3d-tower

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/solid-buildings-and-3d-tower.md](solid-buildings-and-3d-tower.md)
- **Summary:** Added normal-blend solid object canvases for centre/side panes (`objectsCanvas`, `objectsCanvasL/R`) layered between world and additive light/HUD, with `drawSolidObjects` source-over and clouds kept additive. Rebuilt the control tower as a 3D three-box assembly (two-storey base 16×12×8 m, 6×6×22 m shaft, wider 12×12×4 m glass cab with roof slab), shaded by orientation and sorted far-to-near via exported `CONTROL_TOWER_BOXES`/`buildControlTowerFaces`/`sortTowerFaces`. Node/web builds clean; full suite 549 checks green (including previously failing brain-control-chart test).

## instructor-procedures-idle-rpm-stall-spin

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/instructor-procedures-idle-rpm-stall-spin.md](instructor-procedures-idle-rpm-stall-spin.md)
- **Summary:** Added shared RPM law (`IDLE_RPM=700`, full 2700, 0 only engine off, 1/14 bar at idle), `Aircraft`/`RigidBody.engineOn` with thrust/RPM cut, runway stopped idle `A` shutdown and `Q`/restart; player/cockpit/DroneView agree. Made instructor gust-aware with pure `gust-compensation.ts` (global + local wing roll/alpha compensation, consistent lateral/vertical signs) + VSI integral and shared `runwaySteeringRudder()`; removed the `stepMachine()` attitude teleport/yaw-rate zeroing in favour of bounded nosewheel/ground steering in `gear.ts`/`rigid-body.ts`. Validated calm/crosswind takeoff centered and rotating 62 mph, steep climbing turns 60° bank/full opposite rudder/positive VSI (calm + gusty), stall sequence 40-45 mph neutral nose drop → neutral dive to 80 mph → gentle pull to 0° → full throttle → level off. Tuned stall/spin physics and added T13 tests; regenerated physics reference and instructor phase ticks. Node/web builds clean; full suite green.

## second-seat-player-overlay-recording

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/second-seat-player-overlay-recording.md](second-seat-player-overlay-recording.md)
- **Summary:** Replaced Second Seat `Passenger` with `Player` across seating, UI, types and docs. Added bounded Player overlay corrections on top of PIC Instructor/AI/Student controls (trim/flaps/brakes included), with no double application when PIC is Player and no weight learning. Replaced the single-session recorder with pure multi-run `CorrectionRecorder` (keeps every restart/lesson/scenario/PIC/Second-Seat run, never clears, bounded per-run capacity/dropped count) capturing per-tick metadata, base/correction/final controls, surfaces, aircraft state, surface AoA/stall and gust context. Toolbar/fullscreen expose one JSON-only `download corrections` button exporting `corrections/2` with all runs, all Student 1..4 whole-model snapshots, pristine AI metadata/reference hash and pretraining metadata; download uses Blob/anchor with URL revocation and never clears. Node/web builds clean; docs-check green; full suite green.


## screen-space-lens-flares

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/screen-space-lens-flares.md](screen-space-lens-flares.md)
- **Summary:** Added pure screen-space 2D flare geometry (`src/app/lens-flare.ts`) with screen-axis streaks and screen sun-centre ghost chain independent of camera roll/attitude. `drawLensFlare` now renders on the additive light layer for both CPU and GPU paths and on each side pane's own yawed projection; removed `setFlareAlign` reliance and set `GPU_FLARE_MODE = 0` in `main.ts` so the GPU world-polar rotating flare is permanently disabled. Preserved flare families/tints/strength/exposure additively under instruments; added T15 geometry and wiring tests. Node/web builds clean; docs-check green; full suite green.


## physics-first-gear-stall-spin-repair

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/physics-first-gear-stall-spin-repair.md](physics-first-gear-stall-spin-repair.md)
- **Summary:** Removed `stepMachine()` runway-pin attitude/position/velocity/rate rewrites and `holdGroundDeck`; implemented per-wheel height-map gear contact with local ground normal, spring/damper loads, tyre friction and physical nose-wheel steering (zero speed = no yaw). Removed all named ad-hoc aero hacks and replaced them with coherent physical parameters: high-lift wing CL envelope/curvature preserving low-alpha slope, dynamic aileron-to-wing stall coupling, separated-flow damping reduction, fin/rudder geometry, and fixed local-air wind double-counting. Tuned instructor takeoff rotation/cross-track/gust/level-hold laws and validated calm/crosswind/gusty takeoff, steep turns, stall sequence and gust/aileron/spin persistence/recovery. Added gear spring/height-map/stationary-rudder/rolling-steering and source-audit tests; regenerated frozen physics reference and instructor ticks. Node/web builds clean; docs-check green; full suite 562 checks green.


## eye-polar-flares-and-curved-side-panes

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/eye-polar-flares-and-curved-side-panes.md](eye-polar-flares-and-curved-side-panes.md)
- **Summary:** Replaced per-pane screen-space flares with a shared eye-polar angular field (fixed angular geometry; brightness/exposure scale only intensity), rendered per pixel in the GPU tone pass and matching CPU helper; kept old GPU world-polar flare disabled at mode 0. Added curved eye-centred cylindrical projection for left/right panes only (horizontal angle maps to x, vertical stays flat perspective; front remains flat pinhole), with seam-exact rays, curved overlays/objects, and matching WGSL pane ray/projection functions. Updated T15/T16 tests and bookkeeping; node/web builds, docs-check and full 567-check suite green.


## projection-mode-dropdown

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/projection-mode-dropdown.md](projection-mode-dropdown.md)
- **Summary:** Added the Projection dropdown with Flat (one full-width flat viewport), Three-View (three flat pinhole panes), and Partly Curved (flat centre + curved eye-centred side panes, default). Passed shared eye axes through the GPU uniform so the eye-polar flare stays continuous even across yawed three-view panes, and fixed high-bank side-pane terrain overdraw by routing behind-eye vertices through standard near-plane clipping. Added dropdown/mode tests; fixed early projection initialization so module evaluation reaches splash dismissal and boot; node/web builds, docs-check and full suite green.


## flare-visibility-and-projection-polish

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/flare-visibility-and-projection-polish.md](flare-visibility-and-projection-polish.md)
- **Summary:** Added the Projection dropdown to the full-screen controls (synced with the toolbar). Added deterministic 5-ray eye-to-sun terrain visibility sampling (centre + 4 edge rays): no hits hides flare, one edge ray keeps current size, centre hit expands to 2.5x, edge-only hits interpolate; applied size scaling to CPU/GPU eye-polar flare and scaled the sun's inner glare with a 65% base size. Raised sunrise/sunset/dawn/dusk sun elevation slightly. Node/web builds, docs-check and full suite green.


## projection-fov-slider

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/projection-fov-slider.md](projection-fov-slider.md)
- **Summary:** Added a FOV range slider after the Projection dropdown: Flat 67–120° default 90°, Three-View and Partly Curved 90–180° default 120°. Each mode remembers its value, updates min/max/readout on switch, and focalForFov maps the requested whole-view horizontal FOV to the shared cockpit focal. Added pure range/focal tests; full suite 573 checks green; builds and docs-check green.


## flare-ema-visibility

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/flare-ema-visibility.md](flare-ema-visibility.md)
- **Summary:** Smoothed 5-ray sun visibility with an EMA (size, anchor and glare), anchored the flare at the sun centre when unoccluded or the normalised average of visible edge rays otherwise, and shared the smoothed anchor/scale through the GPU flareCenter uniform, sky glow and CPU glare. Added pure anchor/EMA tests; builds, docs-check and full suite green.


## pilot-eye-viewport-centre

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/pilot-eye-viewport-centre.md](pilot-eye-viewport-centre.md)
- **Summary:** Moved the pilot eye line / projection centre from the full cockpit canvas centre to the centre of the visible central viewport above the controls strip. Added centerY through CPU cameras, HUD/tapes, curved pane rays and side viewports, and an off-centre pinhole + viewCenter uniform on GPU so all panes and seams stay aligned. Added ray tests; builds, docs-check and full suite green.


## pilot-eye-hud-midpoint

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/pilot-eye-hud-midpoint.md](pilot-eye-hud-midpoint.md)
- **Summary:** Lowered the pilot eye line to the midpoint between the controls panel's upper edge and the HUD heading indication's bottom edge (`HEADING_INDICATION_BOTTOM = 30`). Added constant/test; builds, docs-check and full suite green.


## terrain-object-collision-physics

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/terrain-object-collision-physics.md](terrain-object-collision-physics.md)
- **Summary:** Added physics-first terrain/object collision (shared LandUse height/water map, Flora trees/boulders/houses, tower boxes) with hull/gear/obstacle spring-damper-friction contacts, physics damage model, water buoyancy/drag and `sunk` outcome. Removed scripted off-runway crash, enabled gentle grass landings, and added blue SUNK vs red CRASHED UI. Added deterministic T17 tests; full suite 591 checks green.


## spin-recovery-instructor-update

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/spin-recovery-instructor-update.md](spin-recovery-instructor-update.md)
- **Summary:** Updated instructor spin recovery: antiSpin holds full opposite rudder constant by spin sign until rotation stops (neutral yoke, no rateR sign flip), spin entry holds a deeper 40–45 mph stall with stronger nose-up/pro-spin controls, recovery stays idle through dive and firm pullout to level before full throttle and 3000 ft level-off. Regenerated `weights/instructor-phase-ticks.json` (spin left 17,903 / right 19,856 / comprehensive 84,260 ticks, 0 capped) and added T18 tests; full suite 597 checks green.


## in-flight-readiness-overlay

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/in-flight-readiness-overlay.md](in-flight-readiness-overlay.md)
- **Summary:** Added the dimmed Syndinerd-style in-flight readiness overlay (spinner ring, title/subtitle, determinate/indeterminate progress, status/aria-live, z-index 140 between boot 100 and splash 150). Wired pure `flightReadiness()` into boot/skip/no-AI entry, GPU/side readiness flags, first-frame settle, CPU/side fallback and safety timeout; fades out with aria-hidden/hidden and pointer-events none. Added T19 helper/DOM/style tests; full suite 608 checks green.


## lens-flare-2d-panel

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/lens-flare-2d-panel.md](lens-flare-2d-panel.md)
- **Summary:** Moved lens flares to a whole-panel flat 2D `#flareCanvas`: 3D projection math gives the flare centre X,Y via `projectDirectionToPanel`, then 2D Canvas draws ring/streaks/ghosts with perfect circles/straight lines squashed only the MichaelNerd ring to 4:3 (`FLARE_ASPECT`), sized ghosts small-medium-big-medium-small with the big 36% of ring and hollow radial gradient (same 4:3 aspect), grew ring/streak geometry to 120% with the hot centre unscaled, anchored flare at the actual sun centre, added terrain-stencil occlusion for only the hot centre, and adds 7 small radial star streaks (from centre, 50% of outer ring, blue/gold/purple, rolling with aircraft bank direction at 1/3 speed, glow 2x central glow size, additive soft low-alpha blend with blurred edges) to both flare families, shows the flare only when the centre ray is unoccluded, scales strength and dynamic HDR exposure by the number of unoccluded rays (0 rays +2 dB, 1 ray 0 dB, 5 rays max dim) with a long 2.0 s exposure EMA, always centres it on the actual sun, and uses visibility EMA tau 0.12 s. Shifted NERDVision blue and MichaelNerd purple, removed GPU per-pixel eye-polar flare, updated tests, and sped EMA tau to 0.25 s.


## sun-mood-brightness-attenuation

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/sun-mood-brightness-attenuation.md](sun-mood-brightness-attenuation.md)
- **Summary:** Applied per-sun brightness attenuation in SKY_MOODS: noon +3 dB, sunrise -6 dB, sunset -6 dB, dawn/dusk unchanged (+0 dB); added pipeline test.


## star-streak-fade-and-sun-dim

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/star-streak-fade-and-sun-dim.md](star-streak-fade-and-sun-dim.md)
- **Summary:** Reduced small star streak additive alpha further and dimmed sunrise/sunset sun brightness an extra 2 dB (now -8 dB). Updated pipeline test and docs.


## skip-pretrain-and-train-button

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/skip-pretrain-and-train-button.md](skip-pretrain-and-train-button.md)
- **Summary:** Skipped the initial pre-training screen so normal boot goes straight to the in-flight world; added Train buttons in the toolbar and fullscreen controls that open bootTraining on demand and replace the school with trained students on DONE. Added test/bookkeeping.


## scenario-mood-defaults

- **Who:** Nexus Medium
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/scenario-mood-defaults.md](scenario-mood-defaults.md)
- **Summary:** Added per-scenario time-of-day and flare defaults applied on every scenario switch/auto-advance; changed climb lesson to 1000→1500 ft and descend lesson to 1500→1000 ft with updated labels and regenerated instructor ticks; documented night attenuation as 0 dB.


## restore-rendering-overlay

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/restore-rendering-overlay.md](restore-rendering-overlay.md)
- **Summary:** Restored the visible Rendering the world… readiness overlay on initial boot (waits for splash to clear, minimum 450 ms visible, entry-pending gate) and on Train Done (shows immediately over Pre-Train while finishing/rebuilding, then waits for the new flight frame). Updated flight-readiness tests and docs.


## game-start-defaults

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/game-start-defaults.md](game-start-defaults.md)
- **Summary:** Changed game-start defaults to PIC AI, Second Seat Instructor, and Lesson 1: Takeoff; FlightSchoolShow now derives its initial control mode from seating defaults and index.html selects AI/Instructor. Updated tests and docs.


## noon-nerdvision-flare

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/noon-nerdvision-flare.md](noon-nerdvision-flare.md)
- **Summary:** Changed the Noon default lens flare from None to NerdVision (`panavision`) and updated the scenario defaults test.


## night-sun-gain-3db

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/night-sun-gain-3db.md](night-sun-gain-3db.md)
- **Summary:** Set the Night sky mood's sun/mood brightness to `1.0 * dbGain(3)` (+3 dB) and updated the pipeline test.


## free-flight-seating-defaults

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/free-flight-seating-defaults.md](free-flight-seating-defaults.md)
- **Summary:** Added per-scenario seating defaults so Free Flight applies PIC Player / Second Seat None (other scenarios use AI / Instructor), applied on scenario switches and auto-advance; updated tests.


## rendering-overlay-on-splash

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/rendering-overlay-on-splash.md](rendering-overlay-on-splash.md)
- **Summary:** Splash fade now starts world entry immediately with the Rendering overlay on top of the fading splash (z-index 160), matching the Train Done transition; updated flight-readiness tests and docs.


## tower-and-curved-runway

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/tower-and-curved-runway.md](tower-and-curved-runway.md)
- **Summary:** Rebuilt the control tower as a wider-terminal backface-culled 3D mesh (windows, roof, shaft, glazed cab, antenna) and fixed curved side-pane runway/ground texture mapping by reconstructing ground points from the curved pane ray with a height refinement; updated tests and docs.


## terrain-seams-and-tower-shadow

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/terrain-seams-and-tower-shadow.md](terrain-seams-and-tower-shadow.md)
- **Summary:** Removed the tower's elliptical ground shadow; fixed curved-pane terrain reconstruction using pane ray + exact forward depth instead of height-refinement artifacts; cleared skipped far-field slots and guarded the tile index against stale/size-0 quads.


## seating-defaults-only-if-untouched

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/seating-defaults-only-if-untouched.md](seating-defaults-only-if-untouched.md)
- **Summary:** Scenario seating defaults now apply only to PIC / Second Seat dropdowns the user has not manually changed; touched choices persist across scenario switches and training rebuilds. Added resolver tests and docs.


## c172-physical-specs

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/c172-physical-specs.md](c172-physical-specs.md)
- **Summary:** Restored C172S/POH aero (CLmax 1.50, flap gain 0.33, no curvature hack), 10 deg nosewheel steering, per-wheel static compression, hull-volume/water-depth buoyancy/drag, 1157 kg profile references; removed Free Flight velocity zeroing/2 m ground fallback/0.5 damage override and water timer, with sinking from hull submergence and initial-condition-only perturbation. Updated instructor stall/steep-turn speeds, regenerated physics reference and instructor ticks, added regression checks (633 green).


## fix-fullscreen-toggle

- **Who:** Nexus Auto
- **Started:** 2026-12-26
- **Status:** Done
- **Completed:** 2026-12-26
- **Details:** [docs/tasks/fix-fullscreen-toggle.md](fix-fullscreen-toggle.md)
- **Summary:** Hardened full-screen toggling: CSS full-screen fallback now stays active when native Fullscreen API requests fail or are unavailable, native-fullscreen exit sync only clears after a real native entry, and vendor-prefixed request/exit paths are guarded. Added source regression check (634 checks green).


## document-model-parameter-count

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/document-model-parameter-count.md](document-model-parameter-count.md)
- **Summary:** Documented the canonical unified-network checkpoint's 214,932 trainable parameters (214,538 weights + 394 biases) with a full bank breakdown in the ML README and summaries in the overview/AI chapters; corrected skills phase-row dimensions to 88 active rows.


## altitude-atmosphere-and-air-texture

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/altitude-atmosphere-and-air-texture.md](altitude-atmosphere-and-air-texture.md)
- **Summary:** Added ISA standard-atmosphere pressure/density with altitude-dependent lift/drag and thrust lapse, altitude-aware instructor trim/level helpers, and logarithmic surface-layer wind/turbulence altitude profiles in the procedural air texture; updated C172 wind envelope to 20 kt, regenerated instructor ticks, added regression tests (637 green) and docs.


## terrain-shore-bog-and-smooth-biomes

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/terrain-shore-bog-and-smooth-biomes.md](terrain-shore-bog-and-smooth-biomes.md)
- **Summary:** Gated water shading to the flat water plane so shoreline walls render as terrain, widened and S-curve-smoothed land biome transitions to remove contour-like texture steps, and added a dark green/blue wet-bog palette around low shorelines and shallow water across the CPU and GPU renderers; 642 checks green.


## bog-smooth-shore-elevation

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/bog-smooth-shore-elevation.md](bog-smooth-shore-elevation.md)
- **Summary:** Fixed blocky bog patches by driving bog elevation/color from the smooth height channel (not the flat-water shelf mesh Z) and fading water weight smoothly before the shelf edge; added regression checks (643 green).


## bog-mud-bottom-underlay

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/bog-mud-bottom-underlay.md](bog-mud-bottom-underlay.md)
- **Summary:** Removed the floating bog top layer over water; bog and mud now form the shallow-water bottom underlay, with water transparent at the shore and progressively opaque with depth.


## bog-terrain-texture-and-curved-side-terrain

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/bog-terrain-texture-and-curved-side-terrain.md](bog-terrain-texture-and-curved-side-terrain.md)
- **Summary:** Made bog/mud real terrain biome textures (Biome.Bog, bog weight texture, <2 m shore bog-or-mud, inland bog patches, bog/mud bottom underlay) and fixed curved side viewports by exact ray-triangle terrain intersection; 643 checks green.


## bog-swallows-aircraft

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/bog-swallows-aircraft.md](bog-swallows-aircraft.md)
- **Summary:** Added bog weight to the collision world and a dense-mud bog contact solver: wheels/hull lose ground support on bog, the airframe sinks under viscous drag and mud buoyancy, and sinking in bog marks the aircraft SUNK; 646 checks green.


## water-texels-stay-water

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/water-texels-stay-water.md](water-texels-stay-water.md)
- **Summary:** Fixed water rendering broken by bog terrain weights leaking into river/shore water texels: Biome.Water texels now force water weight 1 and zero land/bog/mud weights, so bog only blends at actual land texels; added regression check.


## restore-water-depth-opacity

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/restore-water-depth-opacity.md](restore-water-depth-opacity.md)
- **Summary:** Restored the original water law: mud-only bottom underlay and depth opacity (opaque at >5 m bed depth, gradually transparent near shore), removed bog from the water bottom and removed the extra water material gate; bog remains a land terrain texture only. 648 checks green.


## bog-underwater-terrain-texture

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/bog-underwater-terrain-texture.md](bog-underwater-terrain-texture.md)
- **Summary:** Water bottom underlay is now a procedural mix of the mud and bog terrain textures through the depth opacity law; water remains opaque at >5 m bed depth and gradually transparent near shore.


## restore-old-water

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/restore-old-water.md](restore-old-water.md)
- **Summary:** Reverted water rendering to the original path: removed z-gate/material gate and exact curved-pane ray-triangle water reconstruction, restored smoothGroundColour(vec2f) and projective/curved depth reconstruction; kept procedural underwater mud/bog bottom mix and depth opacity law. 648 checks green.


## continuous-terrain-waterline

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/continuous-terrain-waterline.md](continuous-terrain-waterline.md)
- **Summary:** Removed the hard water-weight height snap from CPU/GPU heightAt and extended the river valley carve smoothly past the river cutoff, so terrain height is continuous through the waterline (max adjacent shore step ~10 m vs ~114 m); eliminates the vertical shoreline cliff. 650 checks green.


## rivers-as-heightmap-subtraction

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/rivers-as-heightmap-subtraction.md](rivers-as-heightmap-subtraction.md)
- **Summary:** Unified water around signed terrain height: base terrain is continuous above/below sea level and rivers are a pure heightmap subtraction (channel + shoulder). Water exists wherever height <= 0, water depth/opacity comes from -height, and no separate river/water hacks force water; terrain mesh clamps at sea level. 651 checks green.


## firefox-fullscreen

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/firefox-fullscreen.md](firefox-fullscreen.md)
- **Summary:** Fixed Firefox fullscreen: request native fullscreen before toggling CSS fullscreen (which hides the clicked button), added mozRequestFullScreen/mozFullScreenElement/mozCancelFullScreen and mozfullscreenchange fallbacks, and simplified native exit.


## safari-fullscreen

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/safari-fullscreen.md](safari-fullscreen.md)
- **Summary:** Restored Safari fullscreen alongside Firefox: prefer WebKit-prefixed request/exit methods, recognise webkitCurrentFullScreenElement, remove the early exit guard so exit always calls an available exit method, keep request-before-CSS ordering for Firefox.


## free-flight-1500ft

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/free-flight-1500ft.md](free-flight-1500ft.md)
- **Summary:** Renamed Scenario 2 to Free Flight: Runway and added Scenario 3 Free Flight: 1500ft (airborne 1500 ft trimmed cruise start, same free-flight landing/failure state machine, restart preserves mission kind); scenario defaults/options/tests updated. 654 checks green.


## reference-texture-palettes

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/reference-texture-palettes.md](reference-texture-palettes.md)
- **Summary:** Sampled reference/textures/*.jpg dominant colours and frequencies into weighted 4-5 stop palettes (grass, gravel/rock, forest, bog, tarmac roads/runway, tree canopy) shared by CPU and GPU rendering. 655 checks green.


## darken-forest-10db

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/darken-forest-10db.md](darken-forest-10db.md)
- **Summary:** Darkened the sampled forest.jpg terrain palette by -10 dB (linear gain 0.31623) in CPU and GPU palettes, including checker extremes and forest mottle dark.


## denser-forest-3x

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/denser-forest-3x.md](denser-forest-3x.md)
- **Summary:** Forest cells now plant 3 deterministic tree candidates per 20 m cell (3 strips) instead of 1, raising average forest tree density from ~0.85 to ~2.5 per cell (3x), in both CPU Flora and GPU flora kernel.


## palette-forest-bog-grass-tune

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/palette-forest-bog-grass-tune.md](palette-forest-bog-grass-tune.md)
- **Summary:** Forest palette +3 dB brighter (net -7 dB), bog palette -6 dB darker, grass palette +3 dB chroma saturation around luma; CPU/GPU palettes, checker extremes and tests updated.


## fix-tree-flicker-buffer-cap

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/fix-tree-flicker-buffer-cap.md](fix-tree-flicker-buffer-cap.md)
- **Summary:** Fixed dense-forest tree flickering: the index map had a hardcoded TREE_MAX=8192 while the flora generator used 32768, so only a random atomicAdd-ordered subset of 8192 trees got visibility flags each frame. Shared TREE_MAX=65536 in tile-index/flora, raised TILE_CAP to 128; 657 checks green.


## saturate-gravel-bog-forest-3db

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/saturate-gravel-bog-forest-3db.md](saturate-gravel-bog-forest-3db.md)
- **Summary:** Boosted gravel/rock, bog and forest palette saturation by +3 dB around Rec.709 luma in CPU/GPU palettes, checker extremes and tests.


## distant-forest-canopy-blend

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/distant-forest-canopy-blend.md](distant-forest-canopy-blend.md)
- **Summary:** Forest terrain texture is a direct weighted palette mix of forest ground and tree canopy colours (0.35 tree coverage mix), no circle pattern; CPU/GPU mirrored.


## stitch-terrain-lod-seams

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/stitch-terrain-lod-seams.md](stitch-terrain-lod-seams.md)
- **Summary:** Aligned far-field 160 m grid to the near-field boundary (far origin = near origin - NEAR_HALF), updated farMeshHeightAt to the same anchor, removed the near-field 2 cm lip so near/far edge vertices/edges meet exactly. 659 checks green.


## overlap-terrain-lod-tiles

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/overlap-terrain-lod-tiles.md](overlap-terrain-lod-tiles.md)
- **Summary:** Near/far grids share a near-centred lattice with 192 m far cells (16x near 12 m, 5 per NEAR_HALF); near boundary vertices snap onto far edge segments, and a one-cell 12 m near seam ring overlaps the far field to hide curved side-pane projection chord mismatch. 659 checks green.



## sky-below-horizon-earth-backdrop

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/sky-below-horizon-earth-backdrop.md](sky-below-horizon-earth-backdrop.md)
- **Summary:** Below the horizon, the sky backdrop now blends to an earth colour mixed equally from the mud, forest (with tree mix) and grass palette midpoints, graded/ambient-tinted like terrain and blended from fog over 3.4 degrees; CPU cockpit path mirrors it, so any residual terrain LOD crack shows earth instead of sky. 660 checks green.



## safari-fullscreen-hang

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/safari-fullscreen-hang.md](safari-fullscreen-hang.md)
- **Summary:** Added shared-device WebGPU frame backpressure (all panes submit at most one frame, gated by queue.onSubmittedWorkDone) so Safari cannot accumulate queued GPU work and lose the device/freeze, and capped the CPU fallback world ray march at 400 px longest side so fullscreen device-loss fallback cannot hang the main thread. 661 checks green.



## fix-water-haze-and-backdrop-depth

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/fix-water-haze-and-backdrop-depth.md](fix-water-haze-and-backdrop-depth.md)
- **Summary:** Terrain haze now uses the mood fog over water as well as land (removed deep-blue waterFog override), and the below-horizon earth backdrop applies the same distance-based haze law as terrain so grazing directions melt into fog and the earth colour sits below the haze band; CPU mirror updated. 662 checks green.



## remove-checker-add-render-range

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/remove-checker-add-render-range.md](remove-checker-add-render-range.md)
- **Summary:** Removed the biome checkerboard completely (UI checkbox, RenderFeatures/RENDER_STATE/groundRender flags, CPU checker/mip-pyramid code, WGSL checker law and groundColour), and added a render-range slider (0.5x-1.5x) that scales terrain near/far cell sizes and extents, texture-detail/biome/water/road/runway fade distances, haze distance and tree/boulder detail distances through a shared frame uniform (extras.x) with CPU ground mirror. 662 checks green.



## fixed-haze-x4-range

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/fixed-haze-x4-range.md](fixed-haze-x4-range.md)
- **Summary:** Haze distance now stays at the x1 distance regardless of the render-range slider (terrain, flora, boulders, sky backdrop and CPU haze), while terrain/texture detail distances still scale; raised slider maximum to x4. 662 checks green.



## scale-detail-distances-not-tiles

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/scale-detail-distances-not-tiles.md](scale-detail-distances-not-tiles.md)
- **Summary:** Reverted tile/cell geometry scaling so near/far grids and cells stay at fixed world metres; the range slider now scales only the continuous detail-distance attenuation thresholds (terrain high-frequency palette noise and far-colour blend, water detail/ripple bands, land mottle, road/runway paint fades and tree palette variation). Haze remains fixed at x1; slider stays up to x4. 662 checks green.



## grid-resolution-follows-range

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/grid-resolution-follows-range.md](grid-resolution-follows-range.md)
- **Summary:** Kept near 12 m and far 192 m tile cell sizes fixed; the near grid now grows/shrinks its active resolution/coverage with the range slider (quantized to 192 m far-cell steps for a seam-free LOD, up to 642x642 slots at x4) while texture-detail distances continue to scale and haze stays fixed at x1. 662 checks green.



## haze-reference-x2-4

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/haze-reference-x2-4.md](haze-reference-x2-4.md)
- **Summary:** Haze distance now equals the original x1 haze at slider 2.40 and scales proportionally with the slider (closer at x1, farther at x4) across terrain, flora, boulders, sky backdrop and CPU haze; the far grid also grows when needed (fixed 192 m cells) so x4 haze still melts before the far edge. 663 checks green.



## defaults-1500-noon-range-2-4

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/defaults-1500-noon-range-2-4.md](defaults-1500-noon-range-2-4.md)
- **Summary:** Set default render range to 2.40 (slider, render state, ground render, GPU renderer), default scenario to Free Flight: 1500ft, and Free Flight: 1500ft defaults to Noon + MichaelNerd flare (via per-scenario flare override); updated tests. 663 checks green.



## scenario-switch-rendering-overlay

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/scenario-switch-rendering-overlay.md](scenario-switch-rendering-overlay.md)
- **Summary:** Scenario switches (and manual time-of-day changes) now show the Rendering overlay before applying the switch, painting it over the synchronous switch and the next frame's GPU shadow-field regeneration, then releasing it after the first rendered frame. 663 checks green.



## delayed-rendering-overlay

- **Who:** Nexus Auto
- **Started:** 2026-12-27
- **Status:** Done
- **Completed:** 2026-12-27
- **Details:** [docs/tasks/delayed-rendering-overlay.md](delayed-rendering-overlay.md)
- **Summary:** Scenario/time switches now reveal the Rendering overlay only after a 150 ms delay; if the next frame renders sooner the timer is cancelled and the overlay never flashes. 663 checks green.


## fps-cap-frame-pacing

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/fps-cap-frame-pacing.md](fps-cap-frame-pacing.md)
- **Summary:** Added toolbar + fullscreen FPS cap control with exactly Off/10/15/20/25/30/40/50/60/100/120 (default Off), pure frame-pacing helper (due gate, real wall time with catch-up cap, fixed-step accumulator), paced main frame loop keeping the existing fixed 100 Hz physics real-time at low FPS, and timing resets on visibility/blur/cap change. Added frame-pacing tests + DOM/wiring checks; 673 checks green.



## document-simulation-tensor-timing

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/document-simulation-tensor-timing.md](document-simulation-tensor-timing.md)
- **Summary:** Documented the 100 Hz physics clock, FPS-cap render pacing and tensor/recorder cadences (5 Hz decisions/learning/AstraMonitor updates, 2.5 Hz sensor pulses, 100 Hz prediction/sampling/recording, async GPU tensor queue) in docs/documentation/02-flight-physics-of-skynerd.md. Docs-check green.



## default-fps-cap-30

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/default-fps-cap-30.md](default-fps-cap-30.md)
- **Summary:** Defaulted the FPS cap control and render state to 30 FPS (index.html selected option, RENDER_STATE.fpsCap, tests/docs). 673 checks green.



## toolbar-control-order

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/toolbar-control-order.md](toolbar-control-order.md)
- **Summary:** Reordered toolbar controls into the requested three rows (scenario/aircraft/PIC/Second Seat/Time/Brightness/Fullscreen; map controls/FPS/Projection/FOV/Speed/Pause/Next/Restart/Train/Download; Flare/Glare/Range/Haze/Relief/Shadows) and fixed the duplicated Noon time option. 673 checks green.


## corrections-csv-row-major-recorder

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/corrections-csv-row-major-recorder.md](corrections-csv-row-major-recorder.md)
- **Summary:** Correction download is CSV-only (`skynerd-corrections-<timestamp>.csv`): all runs flattened with run metadata + fixed row columns and first-row `studentSnapshots`/`aiSnapshot`/`pretraining` JSON columns (RFC-4180 escaped, download does not clear). CorrectionRecorder now stores fixed-size 71-cell Float64Array rows in per-run rings with O(1) active metadata (`activeRunMetadata` used by the 100 Hz hot path) and materializes rows only on export/tests. 684 checks green.



## taxiways-aprons-airport-lights

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/taxiways-aprons-airport-lights.md](taxiways-aprons-airport-lights.md)
- **Summary:** Added shared TAXIWAYS/APRONS geometry and isOnTaxiway/isOnApron/isOnPaved helpers, Flora/paved exclusions, CPU+GPU tarmac/markings (yellow centrelines/edges, hold-short bars, apron stand markings), deterministic airport lights (blue taxi edges, green centrelines, runway lights, apron floodlight poles/pools) visible night/dusk/dawn and off at noon, and aircraft H headlights with RigidBody/Aircraft/DroneView state, cockpit beam + LIGHTS ON indicator, main key handling and player help text. 695 checks green.


## fix-taxiway-wgsl-reserved-keyword

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/fix-taxiway-wgsl-reserved-keyword.md](fix-taxiway-wgsl-reserved-keyword.md)
- **Summary:** Renamed the WGSL local `patch` (reserved keyword) to `paving` in the taxiway/apron shaders, fixing the invalid terrain pipeline that blanked the WebGPU world while 2D HUD/clouds/lights remained visible. 695 checks green.



## fix-headlight-h-visibility

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/fix-headlight-h-visibility.md](fix-headlight-h-visibility.md)
- **Summary:** Made H headlights visibly toggle in the default Noon mission: aircraft headlights now keep a subtle noon level, beam/pool/lamp alpha boosted, LIGHTS ON indicator moved above the controls strip, and H toggle falls back to the school's flying entry if scene selection is empty. 695 checks green.



## headlight-ground-spot

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/headlight-ground-spot.md](headlight-ground-spot.md)
- **Summary:** Headlights now cast a downward spot-light cone with a terrain-intersection helper (`headlightSpot`) and render a projected concentric-ring ground spot (plus soft cone/nose glow) instead of a fixed pool; tests cover spot projection/range. 695 checks green.



## c172-headlight-mounting

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/c172-headlight-mounting.md](c172-headlight-mounting.md)
- **Summary:** Mounted the dual headlights per C172S POH Section 7 in the left wing leading edge (WS 100–118; landing inboard, taxi outboard) using aircraft body axes in DroneView; each lamp has its own down-tilt/range/spot radius (landing farther/narrower, taxi shorter/wider). 697 checks green.



## dynamic-headlight-texel-lighting

- **Who:** Nexus Auto
- **Started:** 2026-12-28
- **Status:** Done
- **Completed:** 2026-12-28
- **Details:** [docs/tasks/dynamic-headlight-texel-lighting.md](dynamic-headlight-texel-lighting.md)
- **Summary:** Removed the fake 2D headlight circles/cone overlay and implemented real dynamic spot lighting in the terrain fragment shader: two C172 POH left-wing leading-edge spot lights (landing inboard, taxi outboard) passed via Frame uniform rows, evaluated per terrain texel with cone/range/falloff and added to texel colour (CPU ground path mirrors). 698 checks green.


## mid-air-outcome-accounting

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29
- **Details:** [docs/tasks/mid-air-outcome-accounting.md](mid-air-outcome-accounting.md)
- **Summary:** Removed the scripted `STALLED` outcome/timer (`classifyOutcome` now ends only on physics crashed/sunk or bounds), preserved `SUNK` in Drone Attack chain-phase outcomes, made `OUT_OF_BOUNDS` a bounded non-dead mission end with `OUT OF AREA` panel text/no red crash X, and added deterministic mid-air/OOB/sunk regression tests. 703 checks green.


## scenery-lights-occlusion

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29
- **Details:** [docs/tasks/scenery-lights-occlusion.md](scenery-lights-occlusion.md)
- **Summary:** Added depth-tested GPU structure clump (tower boxes/glazing, house walls + ridge roofs, lit floodlight poles/lamp heads), removed GPU-path 2D solid/shadows painter draws, added CPU fallback terrain-ray face/object/shadow occlusion, matched WGSL flora exclusion to CPU airfield ellipse + paved surfaces + roads with deterministic parity tests, and feathered airport light glows/pools through terrain + object collider masks (19 new scenery/occlusion checks green).


## controls-focus-trim-pic-invariant

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29
- **Details:** [docs/tasks/controls-focus-trim-pic-invariant.md](controls-focus-trim-pic-invariant.md)
- **Summary:** Added text-entry-only keyboard focus policy (`keyboard-focus.ts`) with select blur on change so dropdowns no longer trap flight keys; `PlayerPilot.reseat()` recovers trim from current elevator bias and the cockpit trim gauge shows physical trim-tab radians; wired per-drone sticky PIC/Second Seat through Drone Attack (`WavesShow.setSeating`, `MissionFlight` secondSeatKind/PlayerOverlay/auxiliary/handInputs/control trace) with no double-apply and selected-drone dropdown sync; `SoloFlight` brain resets use base PIC controls; removed active `both-*` overlay/controller paths while keeping compatibility facades; added keyboard/trim/Free Flight/Drone Attack PIC × Second Seat regression tests.


## c172-physics-hacks-cleanup

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29
- **Details:** [docs/tasks/c172-physics-hacks-cleanup.md](c172-physics-hacks-cleanup.md)
- **Summary:** Removed the rate-scaled aileron-to-wing incidence injection and global p/r separated-damping scale; aileron deflection now acts through its deflected panel plus a thin-airfoil wing-section lift scale, rudder is a hinged flap on the fin, and separated-flow rate damping is applied per surface from local stall state. Trim maps the tab through calibrated effective elevator authority (`0.25`) with inverse reseat and trim-speed coverage. Contact/damage/water/bog closure constants and submergence thresholds are documented and tested (tree damage floor removed). Drone Attack climb/level/attack altitudes are terrain-relative AGL. Regenerated `reference/c172-physics-frozen.json` and `weights/instructor-phase-ticks.json`. 747 checks green.


## black-world-shader-fix

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29
- **Details:** [docs/tasks/black-world-shader-fix.md](black-world-shader-fix.md)
- **Summary:** Added the missing `@fragment` stage attribute to `solidFs`, added a WGSL pipeline entry-point stage audit test, wrapped `GpuWorldRenderer.create` pipeline construction in a WebGPU validation error scope with clear console logging and CPU fallback, pinned `imperfect-graphics` at commit `5091a7f`, rebuilt node/web/dist/wasmer, and verified the built app in the embedded browser with no WebGPU validation errors (terrain, tower/structures, airport glows/lights, flare and centre/side panes rendered at noon, night, dusk and sunset).


## lesson-switch-rendering-overlay

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/lesson-switch-rendering-overlay.md](lesson-switch-rendering-overlay.md)
- **Summary:** Made scenario switching async/awaited with a 1 s delayed `Rendering…` overlay that is skipped when the switch and first frame finish sooner, and stays up until the first frame when needed; gated splash fade on successful instructor/network preloads with explicit boot failure text; removed `goalSpec()` from wiki/reportRows and early-returned badge without golden scores; added non-blocking browser `FlightSchool` fallback for missing instructor metadata so SoloFlight/ExamFlight never dry-run synchronously; added 17 regression checks and verified in the embedded browser that quick switches skip the overlay while a >1 s switch reveals `Rendering…` and hides after the first frame (no console errors).


## lesson-waypoints-goals-timeouts

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/lesson-waypoints-goals-timeouts.md](lesson-waypoints-goals-timeouts.md)
- **Summary:** Rewrote the 21 lesson waypoint chains/goals (3 s sustained level hold, accurate labels, every waypoint graded, 3-waypoint turns, wait/break stall waypoint, head_to turn/capture/level-off, 39-waypoint comprehensive), added per-waypoint timeout metadata/timers/reset/failure reporting with recommended 10 s default + physical budgets for long waypoints, fixed SoloFlight double-stepping the instructor twin, regenerated `weights/instructor-phase-ticks.json`, and added T26 regression tests. 788 checks green.


## terrain-palette-attenuation-blend

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/terrain-palette-attenuation-blend.md](terrain-palette-attenuation-blend.md)
- **Summary:** Implemented T30 terrain palette attenuation in CPU/GPU twins: all biomes use base rangeDist 200 → 2000 m (world 480 → 4800 m at 2.4×) with the fast 3-segment curve 1.0 → 0.335 → 0.090 → 0.0, blending each palette's frequency-weighted mean toward the noise-picked colour; forest applies the same 35% tree-canopy mix to picked and mean colours; updated pipeline parity/curve tests and verified Free Flight 1500 / noon in the embedded browser with no console errors.


## performance-plot

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/performance-plot.md](performance-plot.md)
- **Summary:** Added a Performance section at the top of the plots panel with a Frame Render Time (ms) plot showing per-frame render time (bright line) and sleep/wait time (dark line) on one auto-scaled face; added FrameTimingTrace rolling history, main-loop render/sleep timing capture, and chart geometry/wiring tests (21 checks in brain-control-chart.test).


## physics-step-cap-100

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/physics-step-cap-100.md](physics-step-cap-100.md)
- **Summary:** Lowered `MAX_PHYSICS_STEPS_PER_FRAME` from 200 to 100 (one simulated second at fixed 0.01 s DT); excess catch-up backlog is dropped; added explicit constant/cap assertions in frame-pacing tests.


## interval-frame-pacing

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/interval-frame-pacing.md](interval-frame-pacing.md)
- **Summary:** Capped FPS now uses `setInterval(() => prepareNextFrame(renderFrame), 1000 / fps)`; `prepareNextFrame` runs fixed-step `doPhysics()` (100 Hz `PHYSICS_DT = 0.01`, wall-time accumulator, 100-step cap/backlog drop) then requests one rAF render; Off has no interval and re-arms `prepareNextFrame` after each render; intervals clear and pending rAF callbacks are generation-guarded on cap/visibility/blur changes; renderFrame holds only drawing/UI and Performance plot timing; updated frame-pacing and performance-plot tests.


## physics-thread-ring

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/physics-thread-ring.md](physics-thread-ring.md)
- **Summary:** Moved live physics + AI onto a dedicated 100 Hz Physics Thread Web Worker with lock-free SharedArrayBuffer snapshot and 600-frame control-trace rings, 16 ms lag-window newest-eligible snapshot consumption, fixed-layout typed snapshots, main→worker input/command wiring, cross-origin-isolation boot check, and snapshot-backed render facades; restored all render-thread panels/plots (Performance timing, 600-frame control trace, surface AoA, tensor plots with class/value series, snapshot-backed HUD delta/monitor/model getters and worker-side Astra monitor/state log with trace reset on new attempts); added T35 ring/snapshot/trace/wiring tests and verified FPS 10/30/60/Off real-time physics, scenarios, seating, pause/speed/restart/corrections and plots in the embedded browser with no console errors.


## map-trail-reset

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/map-trail-reset.md](map-trail-reset.md)
- **Summary:** Added a snapshot `trailEpoch` incremented on scenario/restart/next and new-attempt discontinuities in the Physics Thread, and cleared render-side per-label trail buffers whenever the epoch changes so the map trail resets cleanly after restart or new lesson selection.


## tensor-plot-worker-weights

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/tensor-plot-worker-weights.md](tensor-plot-worker-weights.md)
- **Summary:** Passed the loaded brain snapshot into `FlightSchoolShow`/`WavesShow` tensor monitors so the Physics Thread worker has real unified-network weights for Interoceptive, Manoeuvre, Intuition, Skills and Executive tensor plots; added a regression test that clears the global weights store to mimic worker conditions and verified live values/plots in the embedded browser.


## tensor-plots-always-visible

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/tensor-plots-always-visible.md](tensor-plots-always-visible.md)
- **Summary:** Kept the fixed tensor plot layout in `drawControlCharts` even when the control trace is briefly empty after restart (including paused), preventing the tensor section from disappearing/collapsing the panel and losing scroll position; added a regression check and verified live values return on resume.


## restart-clear-rings

- **Who:** Nexus Auto
- **Started:** 2026-12-30
- **Status:** Done
- **Completed:** 2026-12-30
- **Details:** [docs/tasks/restart-clear-rings.md](restart-clear-rings.md)
- **Summary:** On RESTART, clear every SharedArrayBuffer ring slot value and slot seq and reset snapshot writeSeq=0/readSeq=1 and trace writeSeq=0; reset worker Astra monitor and chart urgency latch so URGENCY returns to 0 after restart; scenario/next only reset trace/trail state. Verified tests and embedded browser.


## loop-bounds

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/loop-bounds.md](loop-bounds.md)
- **Summary:** Added `src/core/loop-limits.ts` with all 24 named bounds; replaced unbounded physics/AI/collision/world/pretraining loops with explicit header guards; documented every constant (value, loop use, rationale) in `docs/documentation/02-flight-physics-of-skynerd.md` with cross-links from AI and brain architecture docs; added `test/loop-bounds.test.ts` source/documentation checks. Docs check, builds, and relevant tests pass.


## default-fps-cap-100

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/default-fps-cap-100.md](default-fps-cap-100.md)
- **Summary:** Changed the default FPS cap from 30 to 100 in `RENDER_STATE`, the toolbar select, frame-pacing tests, and timing documentation.


## zen-fullscreen-cockpit-title

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/zen-fullscreen-cockpit-title.md](zen-fullscreen-cockpit-title.md)
- **Summary:** Added Zen mode (toolbar order unchanged with `#zen` left of `#fullscreen` in first row; later `.bar-row` rows hidden via `#app.zen #bar .bar-row:not(:first-child)`, Escape exits Zen, `#app.zen` CSS hides panels/grips/cockpit text while preserving hidden-panel state and sizing the cockpit full), fixed fullscreen grid specificity for map/plots hidden combinations with hidden overlay suppression and RAF/ResizeObserver/native-change relayouts, removed the cockpit title markup/references/draw write, updated restart-check, and added T37 regression checks.


## cockpit-trim-rpm-controls

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/cockpit-trim-rpm-controls.md](cockpit-trim-rpm-controls.md)
- **Summary:** Reworked `drawControlsView` in `src/app/cockpit.ts`: trim is now a vertical track + horizontal marker with D trimming nose-up and moving the slider down / E trimming nose-down and moving the slider up (trim physics sign aligned so positive trim pushes nose down), preserving range and numeric readout; removed `LEFT RUDDER`, `RIGHT RUDDER`, `YOKE`, `TRIM`, and `FLAPS` labels and reclaimed the bottom band; kept the flap selector underneath the AERT direction grid as before; the multi-bar indicator now shows `RPM <n>` / `RPM 0 · ENGINE OFF` over the bars (no `THR %`) with a horizontal throttle auto-slider underneath tracking throttle right-to-left with the RPM scale; warning lights, ticks, engine-off and dead/sunk overlays preserved. Added `test/cockpit-controls.test.ts` (registered in `test/run.ts`).


## topographic-hypsometric-map

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/topographic-hypsometric-map.md](topographic-hypsometric-map.md)
- **Summary:** Added the map top bar with `+`/`−`/`reset` and Grid/Topographic/Hypsometric modes, pure terrain-map sampling/contour/peak helpers with cached raster rendering, peak triangle markers, and map DOM/wiring tests; preserved T39 airport/indicator overlays; 881 checks green, builds/docs:check/Wasmer build pass.


## airport-map-indicators

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/airport-map-indicators.md](airport-map-indicators.md)
- **Summary:** Added `src/app/map-indicators.ts` with ray-to-edge diamond geometry, airfield visibility/ellipse intersection, airport footprint drawing (airfield ellipse, aprons/taxiways, runway strip, centreline, thresholds) and independent amber AP / cyan AC edge diamonds; wired airport before trails and indicators after trails in `drawSky()` for all map modes and both scenarios; added 25 map-indicator regression checks.


## plots-section-menu-errors

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/plots-section-menu-errors.md](plots-section-menu-errors.md)
- **Summary:** Added the plots triangle menu (`#plotsMenuButton`/`#plotsMenu`) with checkboxes for Performance, Control Trace, Surface AoA and all 9 unified tensor groups, plus a top tri-state `Select All` checkbox that toggles all/none and overrides partial selections; `plotChartLayout` hides unchecked sections with zero reserved space and `drawControlCharts` draws only visible sections; added the red Performance Errors face (`errorChartFace`) with flat-zero baseline and latest count; `advancePhysics` now reports `overrun`/`droppedSteps`, the physics worker tracks monotonic `physicsErrorCount` (overrun/pump errors) through the snapshot ring and client getter into per-frame `FrameTimingTrace` samples; added T40 checks. Full suite green.


## mfd-map-zen-fullscreen

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31
- **Details:** [docs/tasks/mfd-map-zen-fullscreen.md](mfd-map-zen-fullscreen.md)
- **Summary:** Added `#mfd`/`#mfdCanvas` visible only in Zen/Fullscreen; all three viewports keep full height (no black bar above cockpit), and the whole cockpit overlay keeps original width and rounded dashboard shoulders on top of the views; Zen/Fullscreen cockpit layout has 4+4 MFD bezel buttons (left zoom out/zoom in/none/none; right none/Grid/Topographic/Hypsometric; vector icons only, clickable), flaps/trim/rudder-yoke left, RPM/throttle + AERT right around the centered live MFD, while normal mode cockpit drawing stays unchanged; shared `drawMapCanvas()` feeds both map panel and live MFD; added T42 checks.


## hexagonal-terrain

- **Who:** Nexus Auto
- **Started:** 2027-01-01
- **Status:** Done
- **Completed:** 2027-01-01
- **Details:** [docs/tasks/hexagonal-terrain.md](hexagonal-terrain.md)
- **Summary:** Added deterministic 60°/120° rotated near-field terrain maps generated from the continuous field, CPU/GPU near-field blending with 960–1280 m crossfade, rotated texture uploads/bindings, normalised weights and consistency across colour/depth/height, plus docs and `hex-terrain.test.ts`; verified in embedded browser with no WebGPU errors.


## water-relief

- **Who:** Nexus Auto
- **Started:** 2027-01-01
- **Status:** Done
- **Completed:** 2027-01-01
- **Details:** [docs/tasks/water-relief.md](water-relief.md)
- **Summary:** Restored the previous procedural water normal/colour parameters and foam formula, added animated long-swell water mesh height displacement, and combined the old procedural normal map with the animated mesh wave slope for effective normals on GPU and CPU; verified tests, builds and browser rendering with no WebGPU errors.



## secondary-heightmap

- **Who:** Nexus Auto
- **Started:** 2027-01-01
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/secondary-heightmap.md](secondary-heightmap.md)
- **Summary:** Added deterministic 128×128 world-space secondary vector heightmap (unit vectors mostly south/-X with east/west deviations) and erosion sampling at `(x - k*vx, y - k*vy)` with `k = 3` for both single-map and hex near-field sampling without modifying baked height maps; added 15 regression checks. 949 checks green.


## erosion-checkbox-and-road-rock-smoothing

- **Who:** Nexus Auto
- **Started:** 2027-01-01
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/secondary-heightmap.md](secondary-heightmap.md)
- **Summary:** Added `erosion` checkbox between `hex` and `peaks` without changing toolbar layout, wiring CPU (`setErosionEnabled`/`groundRender.erosion`) and GPU (`RenderFeatures.erosion`, frame flag plus 128×128 storage-buffer vector field) runtime toggle; smoothed rocky height jitter and rock weights along road corridors so roads are driveable.


## erosion-resolution-steepness

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/erosion-resolution-steepness.md](erosion-resolution-steepness.md)
- **Summary:** Increased the secondary erosion vector field from 128×128 to 256×256 (32 m texels) on CPU and GPU, and scaled erosion displacement by a smoothstep of base-heightmap slope (`0.15`–`0.55`) so steep walls erode fully while gentle slopes erode next to none; added regression checks. 951 checks green.


## erosion-quad-scale

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/erosion-quad-scale.md](erosion-quad-scale.md)
- **Summary:** Set erosion displacement scale `k = 24 m` (two 12 m near-field terrain quads) on CPU and GPU so a unit vector's maximum displacement spans two mesh quads; updated regression checks. 952 checks green.


## erosion-push-lift

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/erosion-push-lift.md](erosion-push-lift.md)
- **Summary:** Added quadratic strong-push elevation lift (`EROSION_LIFT_M = 2.0 m * weight²`) after the heightmap blend on CPU and GPU, leaving gentle slopes and the flat airfield unchanged; added regression checks. 953 checks green.

## lsystem-near-field-flora

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/lsystem-near-field-flora.md](lsystem-near-field-flora.md)
- **Summary:** Added deterministic near-field L-system trees, grass blade tufts and dented boulder hierarchies with seeded terrain-texture inputs, exponential distance LOD, existing cone/low-poly fallbacks, tile-index culling, CPU parity mirrors and regression checks; follow-up made branches substantial eight-sided flared geometry with forest-textured trunks, added randomly mapped tree-textured ball foliage on terminal branches at every LOD level with per-level ball growth compensating branch reduction, and doubled all near-field falloff distances (trees 640 m, grass 112 m, boulders 240 m, child rocks 80 m), made the last tree LOD level a trunk-plus-cone canopy, added per-tree detail caching, wired object/flora placement to the final terrain height after erosion and hex near-field transforms, added an L-systems toolbar checkbox before Water to toggle the near-field detail back to the old cone/boulder rendering, and moved the CPU L-system synthesis into a dedicated L-Systems Worker with an 11-seed-bucket x 7-level nested tree template cache with bounded branching and per-level falloff/growth scaling.


## water-cfd-tile-simulation

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/water-cfd-tile-simulation.md](water-cfd-tile-simulation.md)
- **Summary:** Added a deterministic visual-only water tile simulation: immutable per-tile static interaction fields (push-away, contact reflection, depth damping/shoaling, procedural seeds/impulses), lazy 192 m water-tile state with near-field + 192 m neighbour-ring seeding, retention, discard and re-seeding, fixed-step fake-CFD wave updates with superposition/reflection, GPU storage-buffer packing and WGSL close-range height/slope sampling fading to the existing analytic water; physics/collision untouched. 988 checks green.


## water-cfd-animation

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/water-cfd-animation.md](water-cfd-animation.md)
- **Summary:** Added precomputed wave amplitude/phase vector field with time-varying forcing so water waves keep animating, then moved the whole simulation to a dedicated 10 fps Water CFD Thread worker publishing a separate 4-slot heightmap ring buffer; main thread picks the next map sequentially at ~10 fps and uploads it to the GPU storage buffer (`array<f32>`) while rendering everything else at full fps; the existing procedural water path stays and the CFD heightmap is added on top at 3x amplitude (`WATER_SEED_AMP_M = 4.95`) with much stronger shore shoaling/contact/reflection; the Water CFD Worker seeds its initial state from the original procedural field (all four long-swell frequencies), discards the procedural forcing, and simulates forward with low damping/shore interactions, outputting its full simulated height + normal map; the render side supplies the mid/high-frequency procedural normal (0.5–7 m) and combines it with the CFD normal map, with no procedural low-frequency mixing in the active region. Physics/collision untouched. 1003 checks green.


## waves-worker-toggle

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/waves-worker-toggle.md](waves-worker-toggle.md)
- **Summary:** Added a `waves` checkbox between `erosion` and `peaks` without changing the rest of the toolbar layout; toggling it starts/stops/terminates the Water CFD Worker, resets its ring, and clears/restores the GPU CFD water map so unchecked rendering falls back to the procedural water only. Physics Thread untouched. Water/secondary tests, builds and browser toggle check passed.


## worker-performance-plots

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/worker-performance-plots.md](worker-performance-plots.md)
- **Summary:** Added Physics Render Time, Water Render Time and L-systems Render Time per-pump performance charts under Frame Render Time, measuring physics pump duration in the Physics Worker snapshot ring, Water CFD pump duration in the water ring header, and L-Systems generate duration in its detail message; updated frame timing trace, chart layout/drawing and tests. Browser verified live values with no console errors.


## flare-renderer-worker

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/flare-renderer-worker.md](flare-renderer-worker.md)
- **Summary:** Implemented hybrid CPU+GPU flare rendering: the 50 Hz Flare Renderer Worker ray-traces terrain for sun occlusion and computes component positions/strength, streaming half-float component records (discs, hollow discs, rings, streaks) through its own ring; the main thread uploads the half-float vertex buffer, applies the DeltaX/DeltaY sun-alignment offset from worker sun metadata to current target sun, and GPU renders instanced additive component quads in panel/pane coordinates, with the 2D canvas flare retained as fallback. Added the Lens Render Time performance chart. Builds and browser load passed.

## nonblocking-worker-rings

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/nonblocking-worker-rings.md](nonblocking-worker-rings.md)
- **Summary:** Made all main-thread worker data reads non-blocking with explicit last-data reuse: water and flare clients cache their last payloads and expose `fresh`, lsystems retains its latest detail buffers, physics retains its last snapshot, main only uploads fresh payloads, enlarged ring capacities (physics 256, water 8, flare 16) with overwrite-never-wait producers, and regression checks assert no `Atomics.wait`/`waitAsync` in the ring paths.

## water-procedural-poke

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/water-procedural-poke.md](water-procedural-poke.md)
- **Summary:** Kept the procedural four-wave phase field as a continuous moving forcing in the Water CFD Worker so the simulated surface keeps being poked and does not calm, and extended the active simulation radius from `nearHalf + 192 m` to `nearHalf + 576 m`. Builds passed.

## worker-rate-min-100

- **Who:** Nexus Auto
- **Started:** 2027-01-02
- **Status:** Done
- **Completed:** 2027-01-02
- **Details:** [docs/tasks/worker-rate-min-100.md](worker-rate-min-100.md)
- **Summary:** Set Lens Flare Renderer Worker and Water CFD Worker default rates to `max(100 Hz, selected FPS cap)` with dynamic rate updates from the FPS selector, self-timed flare publishing, and water fixed-step dt matching the configured rate. Builds passed; browser verified rates at selected FPS 100, 120, and 60.
