# nexus-medium-pretraining-plan

## Goal

Execute the user's requested changes to pre-training, in-flight pilot selection,
Drone Attack seating, and Free Flight:

1. **Pre-training view** — restore the two-group table (`TENSORS POST-TRAINED`,
   `GROUPED FLIGHT LESSONS`), no student rows.
2. **Atomic lessons** — each student trains a whole lesson for a fixed sample
   count (default 60,000) before moving on. Samples run `0/N → N/N → 0/N`
   across iterations. Early flight termination restarts the same lesson; it
   never advances the student.
3. **Per-student iteration accounting** — one completed student-lesson is one
   iteration. If 10 students finish the same lesson, that lesson row shows 10
   completions, not 1. The generation barrier waits for every student to finish
   the whole curriculum `1..K` before any GA.
4. **Persistent students** — students `1..N` keep stable ids and independent
   deep-copied brains, all seeded from the AI baseline derived from the trained
   weights file (`weights/unified-tensor-network.csv`). GA happens only in
   pre-training, after a whole generation, and replaces weights only.
5. **Done** — freezes all `N` student brains in stable id order (not just the
   top-5) for in-flight selection; `state.brain` remains the AI baseline.
6. **In-flight selection** — replace the single Controls dropdown with two
   independent dropdowns:
   - **PIC**: `Player`, `Instructor`, `AI`, `Student 1..N` (default `Player`)
   - **Student**: `None`, `AI`, `Student 1..N`
   `AI` means the trained-weights AI brain from file; `Student i` means that
   student's individual brain. Player/Instructor behaviour and `?no_ai=1`
   remain intact.
7. **Drone Attack seating** — pair 0 = Instructor (left) + AI (right); later
   pairs seat `(Student 1, Student 2)`, `(Student 3, Student 4)`, … wrapping
   forever. Every AI/Student drone gets its own deep copy of its seated model's
   brain at spawn. The scene label names the seated pilot.
8. **Free Flight** — `Scenario 2: Free Flight` after `Scenario 1: Drone Attack`;
   starts on the runway at rest with PIC `Player`; touchdown does not end the
   flight; the flight ends only after ground contact + full stop hold; no
   auto-advance; `restart()` respawns on the runway.

## Constraints

- Do not retrain or edit `weights/unified-tensor-network.csv`.
- Keep offline backprop training untouched.
- Preserve unrelated work and `docs/tasks/tame-light-flight-feel.md` chapter.
- Keep Node-testable logic out of `main.ts` where practical.

## Files

- `src/app/pretrain-orchestrator.ts`, `src/app/pretrain-worker.ts`
- `src/app/main.ts`, `src/app/school-show.ts`, `src/app/waves-show.ts`
- `src/app/seating.ts` (new pure PIC/Student option + mapping module)
- `src/app/ai-baseline.ts` (new trained-weights baseline snapshot helper)
- `src/learning/school.ts` (`FreeFlightElement`, free-flight end condition)
- `index.html`, `web/style.css`
- `test/pretrain-orchestrator.test.ts`, `test/genetic-classroom.test.ts`,
  new/extended tests for seating/Drone Attack/Free Flight
- `tools/mission-probe.mjs` / browser probe updates where they assert old UI

## Verification

- `npm run build:node`, `npm run build:web`, `npm test`
- `npm run build`, `npm run build:wasmer` if approved/available
- Report the documented pre-existing `brain-control-chart.test` failure honestly.

## Implementation decisions (resolved ambiguities)

- **Baseline weights from file:** `weights/unified-tensor-network.csv` is loaded
  via `getUnifiedNetwork()`; because the unified network and `ServoPolicy`
  have different memory layouts, `getAiBaselinePolicy()` derives a deterministic
  `ServoPolicy` baseline from the file's `trainingSeed` plus a fingerprint of
  sampled trained weights and seeds `installPriors`. Every student gets an
  independent deep copy of that baseline; `state.brain` is the same baseline
  so in-flight `AI` is distinct from `Student i`. The CSV is not modified.
- **Lesson sample count:** fixed `PRETRAIN_LESSON_SAMPLES = 60_000` per student
  per lesson; injectable via `PretrainOrchestratorOptions.lessonSamples` for
  tests. Early flight termination restarts the same lesson.
- **Table counters:** per-lesson `iteration` = cumulative whole-lesson
  completions across all students; `sample / samples` = furthest active
  student's current lesson sample `0/N..N/N` (wraps to `0/N` when the lesson
  advances); `progress.iterations` = total student-lesson completions.
- **Done:** returns all `N` student policies in stable Student 1..N order.
- **PIC × Student mapping:** `Player + None = player`; `Player + Student/AI =
  both-player`; `Instructor + None = instructor`; `Instructor + Student/AI =
  both-suggest`; `AI + None = ai`; `AI + Student/AI = both-guarded`;
  `Student i` as PIC flies Student i's brain solo (`ai`). Both dropdown values
  stay independent; the legacy `mode#i` API remains a facade.
- **Drone Attack:** pair 0 left = Instructor (`instructor` mode), right = AI
  (`ai` mode); later pairs seat students in `(1,2),(3,4),…` pairs with `ai`
  mode and wrap forever (odd N wraps the last seat to Student 1). Each
  AI/Student drone inherits an independent deep copy of its seated model's
  snapshot. Scene labels name the seated pilot.
- **Free Flight:** synthetic `free_flight` lesson with a pinned, never-finishing
  `FreeFlightElement`; starts on the runway at rest; touchdown does not end;
  ends after on-ground (terrain + 2 m, covering the 100 ft runway datum) and
  horizontal speed ≤ 0.5 m/s for 50 ticks; no auto-advance; restart respawns.
