# Genetic student pre-training: one pool of students, no per-lesson brains

- **Who:** ASI:One (ASI:Work)
- **Started:** 2026-12-25
- **Status:** Done

## Problem

The boot pre-trainer builds a separate pattern brain per lesson
(`makeUnifiedLessonPatternBrain(name)`), and the classroom AI then flies on
per-lesson deterministic plan brains while the tensor student only grades.
The user wants ONE model per student: a pool of students pre-trained by an
evolutionary genetic algorithm, with the survivors selectable in flight.

## Design (confirmed with the user)

- **Pool:** N = 10 students (ServoPolicy each, distinct deterministic seeds).
- **Generations:** every student flies the curriculum headlessly (the school's
  own demo + exam pipeline, `SchoolSession` with the auto exam cap).
- **Fitness:** sum over lessons of the student's best report-card score
  (0–6) in the generation.
- **Selection:** keep the k = 5 best unchanged; replace the N − k worst with
  children bred by **uniform crossover** (`AiPilot.weaveWith` — each memory
  cell from either parent, dice-decided) plus a **small mutation** (new:
  multiplicative Gaussian jitter on a fraction of learned weights, clamped to
  the neuron weight range).
- **Done button:** freezes the pool, ranks it, and hands the top-k to the
  live classroom.
- **In flight:** the controls dropdown gains per-student entries —
  `Solo: Student i`, `Pair: Student i`, `Pair: Player & Student i`,
  `Pair: Instructor & Student i` — encoded `mode#i`. Selecting a student
  swaps that student's memory into the flying brain (saved back on switch);
  students keep Hebbian learning while flying.
- **One model:** when a student is selected, the per-lesson pattern brain is
  NOT used to fly — the student's own tensor brain flies, exactly like the
  classroom's exam flights. The legacy `Solo: AI` (pattern-plan flying)
  stays available for comparison.
- **Persistence:** in-memory only; each reload re-runs the GA.

## Files

- `src/learning/genetic-classroom.ts` — pool, chunked generations, breeding.
- `src/learning/ai-pilot.ts` — mutation helper next to `weaveWith`.
- `src/app/main.ts` — boot dialog drives the GA; Done wires the top-k.
- `src/app/school-show.ts` — student pool, selection, live memory swap.
- `index.html` / dropdown population — per-student entries.
- `test/genetic-classroom.test.ts` — determinism, breeding, switching.

## Constraints

- Deterministic: same seed, same students, same ranking (fixture-friendly).
- All existing suites stay green; the boot dialog keeps its visuals.
