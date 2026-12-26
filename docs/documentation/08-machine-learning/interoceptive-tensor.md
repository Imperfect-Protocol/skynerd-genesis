# Machine learning: InteroceptiveTensor

> **Abstract:** How InteroceptiveTensor weights are trained, evolved or fixed. GA-evolved interoceptive classifier.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/interoceptive-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `InteroceptiveTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `596×1 -> 5×1`.
- **TRAINING row:** Learned/evolved weights — interoceptiveWeights (5×596) + biases (5×1) are evolved by GA only in current code; no online SGD.
- **Summary:** Learned five-class interoceptive tensor mapping a 596×1 fuzzy instrument feature vector to 5×1 classes; its 5×596 weights and 5×1 biases evolve through GA.

## How the weights change

The interoceptive tensor stores a `5×596` weight matrix and `5×1` bias vector in `UnifiedNetworkSnapshot`. In current code these banks are evolved by the genetic algorithm between generations through whole-model crossover and mutation; there is no online SGD update in `UnifiedTensorNetwork`. The forward map clamps each class to `[0, 1]`. The initial checkpoint is loaded from `weights/unified-tensor-network.csv`.

## T10 taxonomy reference

- **READINGS:** airspeed, vertical speed, bank, turn coordinator, sideslip (596×1 fuzzy instrument feature vector)
- **PARAMETERS:** AircraftProfile centres (fixed) + learned interoceptive weights (5×596) + biases (5×1)
- **OUTPUTS:** CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT (5×1)
- **TRAINING:** Learned/evolved weights — interoceptiveWeights (5×596) + biases (5×1) are evolved by GA only in current code; no online SGD.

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
- [Component page](../07-tensors-and-fuzzy-components/interoceptive-tensor.md)
- [Pretraining pipeline](#pipeline-context)
