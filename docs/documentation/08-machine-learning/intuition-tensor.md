# Machine learning: IntuitionTensor

> **Abstract:** How IntuitionTensor weights are trained, evolved or fixed. GA-evolved urgency bank with deterministic safety gate.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [ML index](README.md) · [Component page](../07-tensors-and-fuzzy-components/intuition-tensor.md) · [Brain architecture](../06-skynerd-brain-architecture.md)

## Purpose and scope

This page explains the learning status of `IntuitionTensor`, the banks or deterministic logic involved, and what is and is not updated online.

## Stored shape and training status

- **Stored dimensionality:** `21×372 -> 21×1`.
- **TRAINING row:** Learned/evolved weights + deterministic safety gate — intuitionWeights bank (21×372) + biases (21×1) are GA-evolved; hazardGate thresholds (incipient 0.5×1, developed 0.9×1) and the emergency latch are fixed deterministic safety invariants that learned urgency cannot override.
- **Summary:** Stored tensor is the per-manoeuvre weight bank 21×372 plus biases 21×1; per selected manoeuvre the active row maps 372×1 -> 1×1 urgency. intuitionGate() also routes resolution metadata (parameters 66×1, manoeuvreIndex 1×1, phaseIndex 1×1 or null, headTo 1×1) unchanged. Weights are GA-evolved; hazard gate and emergency latch are deterministic safety guards.

## How the weights change

The intuition tensor stores `21×372` weights and `21×1` biases, one row per manoeuvre. In current code these banks are evolved by the genetic algorithm; the online path does not update them. Deterministic logic sits alongside the learned bank: `hazardGate` compares interoceptive channels against fixed incipient and developed thresholds (`0.5` and `0.9` by default), and `EmergencyLatch` holds urgency at `1.0` until level flight is restored for 10 simulated seconds. These guards override the learned scalar and cannot be trained away.

## T10 taxonomy reference

- **PARAMETERS:** hazard-gate thresholds (incipient 0.5×1, developed 0.9×1) and emergency latch (fixed safety invariants)
- **INPUTS:** InertialTensor (63×1), NavigationTensor (32×1), InteroceptiveTensor (5×1), ControlsTensor (42×1) — current + delta (284×1 = 142 current + 142 delta: 63+32+5+42 ×2); SkillsTensor (22×1 = 21 element weights + 1 expected anomaly); ManoeuvreTensor (66×1 parameters) = 372×1
- **OUTPUTS:** urgency gate 0..1 (1×1 scalar per selected manoeuvre)
- **PASS-THROUGH:** resolved manoeuvre parameters (66×1), manoeuvreIndex (1×1 scalar), phaseIndex (1×1 scalar or null), headTo (1×1 boolean) — routed to Skills/Executive/plan resolution, not produced by learned weights
- **TRAINING:** Learned/evolved weights + deterministic safety gate — intuitionWeights bank (21×372) + biases (21×1) are GA-evolved; hazardGate thresholds (incipient 0.5×1, developed 0.9×1) and the emergency latch are fixed deterministic safety invariants that learned urgency cannot override.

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
- [Component page](../07-tensors-and-fuzzy-components/intuition-tensor.md)
- [Pretraining pipeline](#pipeline-context)
