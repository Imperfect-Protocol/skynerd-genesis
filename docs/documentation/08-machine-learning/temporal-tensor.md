# Machine learning: TemporalTensor

> **Abstract:** How TemporalTensor weights are trained, evolved or fixed. Deterministic derived feature vector.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/temporal-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `TemporalTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `480×1`.
- **TRAINING row:** Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.
- **Summary:** Derived 480×1 feature vector built by FuzzyFeatureBuilder.encode(); it has no learned weights. Deterministic fixed assembly preserves causality, reproducibility and a stable feature basis.

## How the weights change

This tensor has no weights. `FuzzyFeatureBuilder.encode` assembles a fixed `480×1` vector from current perception classes, temporal deltas, goal deltas and context features. It is deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.

## T10 taxonomy reference

- **PARAMETERS:** ElementPattern goals (goal-delta classes 87×1) + context inputs (109×1)
- **STORES:** 480×1 derived feature vector: current classes 142×1, temporal deltas 142×1, goal deltas 87×1, context 109×1
- **TRAINING:** Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.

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
- [Component page](../07-tensors-and-fuzzy-components/temporal-tensor.md)
- [Pretraining pipeline](#pipeline-context)
