# Genetic algorithm

> **Abstract:** Students and instances, elites, whole-model crossover and mutation, generation barrier, persistence and Drone Attack pair rules.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers.
>
> **Related:** [Documentation index](README.md) · [Artificial intelligence](04-artificial-intelligence.md) · [Machine learning](08-machine-learning/README.md)

## Purpose and scope

This chapter documents the whole-model genetic algorithm used by pre-training and Drone Attack. Constants and orchestration live in `src/app/pretrain-orchestrator.ts`; operators live in `src/brain/learning/unified-network.ts`.

## Pool inventory

- `PRETRAIN_STUDENTS = 4` (`N = 4`).
- `PRETRAIN_ELITES = 2` (`k = 2`).
- `PRETRAIN_WORKERS = 4`.
- Total brain models: `N + 1 = 5` — pristine `AI` instance zero plus `Student 1..4`.
- Each student starts as an independent deep clone of the loaded CSV baseline (`getAiBaselineSnapshot`, `cloneUnifiedSnapshot`).

## Generation loop and barrier

`PretrainOrchestrator` runs generations where every student flies the whole curriculum `1..K` with fixed per-student per-lesson sample target `PRETRAIN_LESSON_SAMPLES = 60,000` by default. `StudentSession` advances only after completing the fixed sample target; early flight termination restarts the same lesson. The generation barrier prevents breeding until every student reports class completion. Fitness is the sum of each student's best per-lesson scores for the generation.

## Whole-model crossover and mutation

- **Crossover:** `weaveUnifiedSnapshots(parentA, parentB, rng)` deep-copies parent A and mixes every numeric bank entry-wise from the two parents using the seeded RNG stream.
- **Mutation:** `mutateUnifiedSnapshot(snapshot, rng, rate = 0.05, jitter = 0.10)` deep-copies and applies bounded multiplicative jitter to a random fraction of every learned bank (`[-100, 100]` clamp).
- **Elites:** the `PRETRAIN_ELITES = 2` survivors are preserved unchanged; the remaining `4 - 2 = 2` students are bred from the best parents, crossed over and mutated.
- **Weights only:** identity, RNG state, per-lesson counters and lesson progress persist across generations; `restoreWeights` replaces only the whole-model snapshot.

```text
children = elites (unchanged)
for each non-elite slot:
  child = mutate(weave(parentA, parentB, rng), rng)
```

Caption: whole-model generation breeding rule. Learned banks evolve; deterministic logic and safety guards never change.

## Persistence and AI-pristine invariant

- Instance zero (`AI`) is never trained or mutated in pre-training, GA or live flight.
- Student persistence keeps each student's cumulative per-lesson totals, completed lessons and RNG stream across generations.
- `Second Seat = Student i` updates student instance `i` online without taking controls; `Second Seat = AI` is comparison-only.
- `weights/unified-tensor-network.csv` stays canonical and is not rewritten by in-repo training; only in-memory copies fine-tune.

## Drone Attack originals and copies

`src/app/waves-show.ts` snapshots the five canonical instances at construction. Pair 0 seats Instructor (left) and AI (right); later pairs seat Student pairs `(1,2)`, `(3,4)` wrapping. The first three pairs use stored original snapshots; pair 4 onward receives fresh `cloneUnifiedSnapshot` copies. Each spawned drone gets its own working copy with isolated `extract()`/`inherit()`, so mutating a drone brain cannot alias the source model or another drone.

## Implementation mapping

- `src/app/pretrain-orchestrator.ts` — pool, generation barrier, selection, GA application.
- `src/app/pretrain-session.ts` — `StudentSession`, `restoreWeights`, lesson accounting.
- `src/app/pretrain-worker.ts` — worker loop and GPU schedule.
- `src/brain/learning/unified-network.ts` — `cloneUnifiedSnapshot`, `weaveUnifiedSnapshots`, `mutateUnifiedSnapshot`.
- `src/app/waves-show.ts` — Drone Attack seating and copy-of-copy isolation.

## Limitations and risks

- GA search is stochastic and seeded; results are reproducible only with the same seeds and profile.
- Whole-model crossover mixes every bank without structural innovation; topology changes require new checkpoint versions.
- Fitness is defined by simulated lesson scoring, not real-world flight performance.

## References

- [ADR-009 deltifying tensor architecture](../adr/ADR-009-deltifying-tensor-architecture.md)
- [Unified tensor architecture paper](../papers/unified-tensor-architecture.md)
- [Pre-training task](../tasks/nexus-medium-pretraining-plan.md)
- [Whole-model task](../tasks/whole-model-pic-student-and-freeflight.md)

## Related pages

- [Machine learning](08-machine-learning/README.md)
- [AI overview](04-artificial-intelligence.md)
- [Hebbian learning](10-hebbian-learning.md)
