# Machine learning: InertialTensor

> **Abstract:** How InertialTensor weights are trained, evolved or fixed. Deterministic inertial fuzzy relay.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/inertial-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `InertialTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `63×1`.
- **TRAINING row:** Deterministic — direct fixed fuzzy membership encoding of raw instrument readings using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.
- **Summary:** Stores the 63×1 ReLU fuzzy class vector for ASI, VSI, pitch, bank and turn coordinator. Deterministic because it is a fixed AircraftProfile membership relay with no weights to learn.

## How the weights change

This tensor has no weights. `FuzzyInertialTensor.encode` applies fixed `AircraftProfile` class centres through `reluFuzzy`. It is deterministic because identical instrument readings must always produce identical, interpretable classes; there is nothing to learn in a fixed membership relay. Learning happens only in downstream weight banks.

## T10 taxonomy reference

- **STORES:** ReLU fuzzy classes: ASI, VSI, PITCH, BANK, TURNCOORDINATOR (63×1)
- **TRAINING:** Deterministic — direct fixed fuzzy membership encoding of raw instrument readings using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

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
- [Component page](../07-tensors-and-fuzzy-components/inertial-tensor.md)
- [Pretraining pipeline](#pipeline-context)
