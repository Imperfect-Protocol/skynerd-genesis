# Machine learning: ExecutiveTensor

> **Abstract:** How ExecutiveTensor weights are trained, evolved or fixed. Online SGD plus GA executive controller.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/executive-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `ExecutiveTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `546×1 -> 4×1`.
- **TRAINING row:** Online-trained weights (SGD) + GA — executiveWeights (4×546 per manoeuvre/element) + biases (4×1) update via learnExecutive()/learnFromInstructor() and GA; servo limits and gentle guard remain fixed deterministic safety limits.
- **Summary:** Learned executive controller mapping the 546×1 Temporal+Manoeuvre input to 4×1 normalized lever demands. Weights train online via SGD and GA; servo limits and gentle guard are fixed deterministic safety guards.

## How the weights change

The executive controller has sparse per-manoeuvre and per-element banks of shape `4×546` weights plus `4×1` biases. During live flight and pre-training, `UnifiedTensorNetwork.learnExecutive` performs one online least-squares stochastic gradient update at a time. `UnifiedManoeuvreBrain.learnFromInstructor` normalizes instructor lever targets with `unifiedExecutiveTarget` and calls `learnExecutive` at a default learning rate of `0.02` (clamped to `[0, 0.5]`). Between pre-training generations, `weaveUnifiedSnapshots` and `mutateUnifiedSnapshot` mix and jitter the same banks. Outputs are normalized to `[-1, 1]` and then constrained by fixed gentle-guard and impulse-servo limits, which are not trainable.

## T10 taxonomy reference

- **PARAMETERS:** Skills blended element weights (21×1) selecting executive banks (4×546 weights + 4×1 biases per manoeuvre/element)
- **INPUTS:** TemporalTensor (480×1), ManoeuvreTensor parameters (66×1) = 546×1
- **OUTPUTS:** control demands X roll, Y pitch, R rudder, T throttle (4×1 normalized)
- **TRAINING:** Online-trained weights (SGD) + GA — executiveWeights (4×546 per manoeuvre/element) + biases (4×1) update via learnExecutive()/learnFromInstructor() and GA; servo limits and gentle guard remain fixed deterministic safety limits.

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
- [Component page](../07-tensors-and-fuzzy-components/executive-tensor.md)
- [Pretraining pipeline](#pipeline-context)
