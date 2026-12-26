# Machine learning: NavigationTensor

> **Abstract:** How NavigationTensor weights are trained, evolved or fixed. Deterministic navigation fuzzy relay.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/navigation-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `NavigationTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `32×1`.
- **TRAINING row:** Deterministic — direct fixed fuzzy membership encoding of altitude and heading using AircraftProfile centres/sectors; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.
- **Summary:** Stores the 32×1 fuzzy classes for altitude and absolute heading; PlanExecutor monitors it for waypoint and heading triggers. Deterministic because it is a fixed AircraftProfile membership relay with no weights.

## How the weights change

This tensor has no weights. `FuzzyNavigationTensor.encode` applies fixed altitude centres and 24 cyclic heading sectors through `reluFuzzy` and `reluFuzzyCyclic`. It is deterministic so identical readings always produce identical classes for `PlanExecutor` triggers and `IntuitionTensor` navigation checks.

## T10 taxonomy reference

- **STORES:** ReLU fuzzy classes: ALT, HEAD (32×1)
- **TRAINING:** Deterministic — direct fixed fuzzy membership encoding of altitude and heading using AircraftProfile centres/sectors; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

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
- [Component page](../07-tensors-and-fuzzy-components/navigation-tensor.md)
- [Pretraining pipeline](#pipeline-context)
