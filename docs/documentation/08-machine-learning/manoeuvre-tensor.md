# Machine learning: ManoeuvreTensor

> **Abstract:** How ManoeuvreTensor weights are trained, evolved or fixed. GA-evolved manoeuvre bank with deterministic plan table.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/manoeuvre-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `ManoeuvreTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `21×67`.
- **TRAINING row:** Learned/evolved weights + deterministic lookup — stored manoeuvreWeights bank (21×21) is GA-evolved; PlanExecutor selection and fuzzy parameter layout are deterministic so manoeuvre/safety logic is verifiable and cannot be trained away.
- **Summary:** PlanExecutor lookup table (21×67): one-hot active manoeuvre selector 21×1 plus its 66×1 fuzzy parameter classes. Selection and parameter layout are deterministic; only the stored manoeuvreWeights bank (21×21) is GA-evolved.

## How the weights change

The `ManoeuvreTensor` diagram table is deterministic `PlanExecutor` output of shape `21×67` (one-hot selector `21×1` plus `66×1` fuzzy parameter classes). The snapshot also stores a GA-evolved `manoeuvreWeights` bank of shape `21×21`. Only that stored bank is evolved by the genetic algorithm; `PlanExecutor` selection and the fuzzy parameter layout are fixed deterministic logic so manoeuvre and safety behaviour cannot be trained away.

## T10 taxonomy reference

- **PARAMETERS:** deterministic mission legs + ManoeuvreParameterSpace (66×1 parameter classes)
- **STORES:** PlanExecutor table (21×67): one-hot manoeuvre selector 21×1 + 66×1 fuzzy parameter classes; stored manoeuvreWeights bank (21×21)
- **TRAINING:** Learned/evolved weights + deterministic lookup — stored manoeuvreWeights bank (21×21) is GA-evolved; PlanExecutor selection and fuzzy parameter layout are deterministic so manoeuvre/safety logic is verifiable and cannot be trained away.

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
- [Component page](../07-tensors-and-fuzzy-components/manoeuvre-tensor.md)
- [Pretraining pipeline](#pipeline-context)
