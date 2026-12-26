# whole-model-pic-student-and-freeflight

## Goal

Execute the revised correctness pass:

- **COPY WHOLE MODEL (T0c):** the AI brain is the whole loaded
  `UnifiedNetworkSnapshot` from `weights/unified-tensor-network.csv`; every
  Student brain is an independent whole-model clone, fine-tuned through
  `UnifiedManoeuvreBrain` / `UnifiedTensorNetwork`, with whole-model GA
  crossover/mutation and no fingerprint-seeded `ServoPolicy` baseline.
- **PIC always in command (T0b):** PIC alone selects the mode and flying
  brain (`Player`, `Instructor`, `AI`, `Student i`); Student is a separate
  learning-only whole-model brain that never takes the levers; no `both-*`
  modes are produced by `(PIC, Student)`.
- **PIC vs Student plots (T0d):** `ControlTrace` / `control-chart` use
  `pic` and nullable `student` series (blue PIC, orange Student; Student
  None hides the orange line/band); `AstraMonitor` reads the active
  whole-model snapshot; status labels name PIC and Student.
- **Drone Attack (T0):** first 3 pairs use stored original model snapshots
  (Instructor + AI, Student 1 + 2, Student 3 + 4); pair 4+ receives fresh
  `cloneUnifiedSnapshot()` copies; per-drone working copies are independent;
  stored models/source models are not mutated by drone brain changes.
- **Free Flight bounds (T4):** Free Flight uses a 9000 m mission area so the
  normal climb past 800 m does not fail mid-air; out-of-bounds ends with
  `entry.dead = false` and clear narration; the `runwayM + 0.5` ground
  tolerance is removed so flying near 100 ft above the runway is not treated
  as landing.

## Files

- `src/brain/learning/unified-network.ts` — full deep-copy clone + whole-model
  GA crossover/mutation.
- `src/app/weights-store.ts` — `getAiBaselineSnapshot()` whole-model clone;
  removed fingerprint/`installPriors` baseline.
- `src/app/unified-brain.ts` — brain-from-snapshot/network helpers +
  `learningEnabled`.
- `src/app/pretrain-session.ts`, `pretrain-worker.ts`, `pretrain-orchestrator.ts`
  — whole-model snapshots, fine-tuning via `ShadowFlight` pattern brain, GA.
- `src/app/seating.ts` — PIC-only mode/brain mapping + separate Student brain.
- `src/app/school-show.ts`, `src/learning/school.ts` — canonical whole-model
  instances, PIC/Student live swap, learning-only brain, persistent weights,
  Free Flight 9000 m school and ground tolerance.
- `src/app/control-trace.ts`, `control-chart.ts`, `main.ts`, `astra-monitor.ts`
  — PIC/Student trace/chart/labels and active-model monitor snapshot.
- `src/app/waves-show.ts`, `src/learning/mission.ts` — whole-model snapshots,
  first-3-pairs originals vs copies, per-drone extract/inherit contract.
- `test/pretrain-orchestrator.test.ts`, `test/nexus-medium.test.ts`,
  `test/genetic-classroom.test.ts`, `test/player-pilot.test.ts`.

## Verification

- Node and web TypeScript builds clean.
- Full suite passes all checks through `nexus-medium.test` (376 checks total
  there + prior suites), stopping only on the documented pre-existing
  `brain-control-chart.test` takeoff-tracking failure.
