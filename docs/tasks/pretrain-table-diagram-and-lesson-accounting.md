# pretrain-table-diagram-and-lesson-accounting

## Goal

Fix three pre-training boot-table defects without disturbing the completed
`nexus-medium-pretraining-plan` work (atomic lessons, per-student iteration
accounting, independent student brains, PIC/Student dropdowns, Drone Attack
seating, Free Flight):

1. **D1 — Tensor rows must match the 3D architecture diagram.** Replace the
   legacy `ServoPolicy` 8-tensor rows (`Navigation (location)`,
   `Interoceptive (energy)`, `Inertial (flight)`, `Controls`, `Goal
   (intention)`, `Perception panel (left skills)`, `Execution panel (right
   skills)`, `Servo (the hand)`) with the 9 tensor nodes from the diagram
   (`UNIFIED_TENSOR_SPECS` / `ARCHITECTURE_NODES` / `ASTRA_CUBE_SPOTS`):
   Inertial Tensor, Navigation Tensor, Interoceptive Tensor, Controls Tensor,
   Temporal Tensor, Manoeuvre Tensor, Intuition Tensor, Skills Tensor,
   Executive Tensor. Remove the legacy `tensorFireCounts` / `tensorFires`
   plumbing rather than remapping old counts.
2. **D2 — Per-lesson accuracy.** Each lesson row must show its own accuracy
   derived from its students' normalized `goalScore` grades, not the shared
   `progress.fraction`.
3. **D3 — Per-lesson sample/iteration consistency.** Completed lessons must not
   drop to `0/N`; each lesson's sample counter must stay consistent with its
   own completed-iteration count (`0/N → N/N → 0/N`, never `completed > 0` with
   `0/N`).

## Current broken behaviour

- `src/app/main.ts` `TENSOR_ROW_NAMES` uses the old 8-node `ServoPolicy` list;
  tensor rows are fed by `WorkerProgress.tensorFires` / `PretrainProgress
  .tensorFires` (`tensorFireCounts()`).
- `pretrainBootRows()` sets `accuracy: progress.fraction` on every tensor and
  lesson row, so all rows show the same accuracy.
- `PretrainOrchestrator.snapshot()` computes lesson `sample` only from live
  students; after a lesson completes and `absorbClassDone()` clears live
  students, `sample` becomes `0` even when `completed > 0`.

## Expected result

- Tensor rows exactly mirror the 3D diagram tensor nodes and humanized labels
  (including Temporal/Manoeuvre/Intuition), with diagram activity in the row
  detail and `–` accuracy (no fake output accuracy).
- Lesson rows show per-lesson accuracy = mean of per-student normalized
  `goalScore / QUALITY_CAP` grades; live grades update during a generation and
  generation-end `result.best` is retained as authoritative.
- Lesson rows show their own cumulative completed iterations and current
  iteration sample progress: no live student on that lesson holds `N/N` when
  `completed > 0`, otherwise `0/N`; live students report their clamped
  `lessonSamples`; `completed > 0` never displays `0/N`; `samples === N`.
- `progress.iterations` stays total student-lesson completions;
  `progress.fraction` stays the generation fill fraction (bar/cube activity),
  not an accuracy.

## Constraints

- Keep all completed `nexus-medium-pretraining-plan` functionality intact.
- Do not edit or retrain `weights/unified-tensor-network.csv`.
- No legacy left/right-skill count remapping onto unified tensors.
- Keep the four-column boot table, group headers, fill bar, 3D cube activity,
  `SHOW DETAILS`, and `DONE`.

## Files

- `src/app/pretrain-boot-rows.ts` (new pure row-building/aggregation module)
- `src/app/main.ts` (use module; remove `TENSOR_ROW_NAMES`, legacy row code)
- `src/app/boot-brain.ts` (export `humanizeLabel`)
- `src/app/pretrain-session.ts` (per-lesson accuracy in `lessonsSnapshot`)
- `src/app/pretrain-worker.ts` (remove `tensorFires`)
- `src/app/pretrain-orchestrator.ts` (remove `tensorFires`; per-lesson
  accuracy aggregation; sample hold/wrap rules)
- `src/learning/servo-tensor.ts` (remove `tensorFireCounts`)
- `src/app/unified-boot-pretrainer.ts` (nullable tensor-row sample display)
- `test/pretrain-orchestrator.test.ts`, `test/nexus-medium.test.ts`,
  `test/run.ts`

## Acceptance

1. Diagram alignment test: boot table tensor labels equal diagram tensor nodes
   in order, include Temporal/Manoeuvre/Intuition, no legacy left/right-skill
   names.
2. Per-lesson accuracy test: distinct grades produce distinct row accuracies
   equal to mean normalized grades; no lesson row uses `progress.fraction`.
3. Sample/iteration consistency test across two generations: invariants hold,
   completed lessons hold `N/N`, active lesson wraps, 10 students = 10
   completions.
4. No regressions in existing pre-training, PIC/Student, Drone Attack, Free
   Flight tests.

## Implementation notes

- `src/app/pretrain-boot-rows.ts` builds the table rows from the exact 3D
  diagram tensor list (`ASTRA_CUBE_SPOTS.filter(kind === "tensor")`) using
  `humanizeLabel`; tensor rows show diagram activity in the detail, `–` for
  accuracy and `–` for sample/samples, with generation count in the iteration
  column.
- `BootPretrainRow.sample/samples` accept `null` so diagram tensor rows do not
  display fabricated counts.
- `LessonProgress.accuracy` streams `best / QUALITY_CAP` per student/lesson;
  `PretrainOrchestrator` keeps live non-null grades, retains generation-end
  `result.best` as authoritative, and exposes the mean per lesson as
  `PretrainProgress.lessons[].accuracy`.
- Per-lesson `sample` uses live students' max `lessonSamples` when the lesson
  is active; when no live student is on it, `completed > 0` holds `N` and a
  future lesson shows `0`. If a completed lesson starts its next iteration with
  live sample `0`, the row clamps to `1/N` so the invariant
  `completed > 0 ⇒ sample >= 1` always holds.
- Removed `ServoPolicy.tensorFireCounts()`, `PulseNeuron.fires`,
  `StudentSession.firesAtClassStart`, `WorkerProgress.tensorFires`,
  `PretrainProgress.tensorFires`, and `TENSOR_ROW_NAMES`.

## Added requirements (T0 / T4)

### Brain model inventory — N = 4, N + 1 = 5 models
- `PRETRAIN_STUDENTS = 4`, `PRETRAIN_ELITES = 2` (50% elite fraction),
  `PRETRAIN_WORKERS = 4` (one student per worker).
- Copy 0 = `AI` from the loaded trained-weights baseline (`state.brain`);
  copies 1..4 = `Student 1..4`, independent deep copies at pre-training start.
- Boot log text derives from the constants; PIC/Student dropdowns list
  `Student 1..4` (6 options each).
- Drone Attack: pair 0 = Instructor (left) + AI (right); later pairs repeat
  `(Student 1, Student 2)`, `(Student 3, Student 4)` forever. `WavesShow`
  deep-copies every model snapshot on input and every spawned drone inherits
  another deep copy, so a drone's learning never touches the source model,
  the `WavesShow` model copy, or another drone.

### Free Flight mission state machine
- Explicit states in `SoloFlight`: `runway-roll` → `rotate` →
  `climb-to-1000` → `air-time` → `land-on-runway` → `stopped`, plus `failed`
  (`time-cap`, `out-of-bounds`, `crashed`).
- The 30-minute clock starts at the first runway tick (`FREE_FLIGHT_TIME_CAP_S
  = 1800`).
- Takeoff/roll states are never treated as landed; the 1000 ft checkpoint is
  `SYLLABUS.climbToM` while airborne; only runway touchdown (`isOnRunway`)
  after the checkpoint can enter `land-on-runway`; full stop (`≤ 0.5 m/s` for
  50 ticks) zeroes velocity and ends safely (`entry.dead = false`).
- Crash/off-runway/out-of-bounds/time-cap end in `failed` with
  `entry.dead = true` and explicit narration (`Free Flight — 30 min time cap`,
  `Free Flight — left mission area`, `Free Flight — crashed`); no auto-advance;
  restart resets the state and timer and respawns on the runway.
- Runway geometry moved to `src/core/world.ts` (`RUNWAY`, `isOnRunway`) and
  re-exported from `src/app/land.ts` for compatibility.
