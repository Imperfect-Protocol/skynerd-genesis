# Machine learning: SkillsTensor

> **Abstract:** How SkillsTensor weights are trained, evolved or fixed. GA-evolved skill weight tables with deterministic lookup.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/skills-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `SkillsTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `21×21`.
- **TRAINING row:** Learned/evolved weights + deterministic lookup — stored skillsElements/skillsExpectedAnomaly/skillsEmergency tables are GA-evolved; (manoeuvreIndex, phaseIndex) table selection is deterministic.
- **Summary:** Per-manoeuvre/phase lookup table of normal element weights (21×1), expected-anomaly flag (1×1) and emergency element weights (21×1). Table selection by indices is deterministic; the stored weight tables are GA-evolved.

## How the weights change

The skills tensor stores `skillsElements` (21 manoeuvres × up to 9 phases × 21 elements; 88 active phase rows = 1,848 weights), `skillsExpectedAnomaly` (88 phase rows = 88 weights) and `skillsEmergency` (21×21 = 441 weights). In current code these tables are evolved by the genetic algorithm. Selection by `(manoeuvreIndex, phaseIndex)` is a deterministic lookup; absent phase rows return zero weights. The expected-anomaly flag is clamped to `[0, 1]`.

## T10 taxonomy reference

- **PARAMETERS:** (manoeuvreIndex, phaseIndex) lookup selection (1×1 indices; up to 9 phases per manoeuvre)
- **STORES:** normal element weights (21×1), expected-anomaly flag (1×1), emergency element weights (21×1) per selected manoeuvre/phase; stored tables skillsElements (88 phase rows × 21 elements = 1,848), skillsExpectedAnomaly (88), skillsEmergency (21×21 = 441)
- **TRAINING:** Learned/evolved weights + deterministic lookup — stored skillsElements/skillsExpectedAnomaly/skillsEmergency tables are GA-evolved; (manoeuvreIndex, phaseIndex) table selection is deterministic.

## Pipeline context

`PretrainOrchestrator` starts each student from a deep copy of the loaded CSV baseline and runs `StudentSession` through `ShadowFlight`. `StudentSession` builds a `UnifiedManoeuvreBrain` backed by `UnifiedTensorNetwork`. After every student finishes the whole curriculum, the generation barrier applies whole-model GA crossover and mutation to non-elite students; identity, RNG state and per-lesson counters persist. The pristine `AI` instance zero is never trained.

## Reproducibility and limits

- Canonical checkpoint: `weights/unified-tensor-network.csv`, loaded by `src/app/weights-store.ts` (`parseUnifiedNetworkCsv`).
- Profile version keys physical constants: `DEFAULT_PROFILE_VERSION = "battle-c172-synthetic-v1"`.
- All training uses deterministic seeded RNG streams (`NumpyPcg64`, `RNG0_STATE`, `RNG0_INC`).
- The synthetic battle-C172 model is not a real-aircraft POH and learned behaviour is not certified for real flight.

## References

- [ADR-008 hybrid control/perception pretraining](../../adr/ADR-008-hybrid-control-perception-pretraining.md)
- [ADR-006 eligibility semantics](../../adr/ADR-006-eligibility-semantics.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)
- [Genetic algorithm chapter](../09-genetic-algorithm.md)

## Related pages

- [ML index](README.md)
- [Component page](../07-tensors-and-fuzzy-components/skills-tensor.md)
- [Pretraining pipeline](#pipeline-context)
