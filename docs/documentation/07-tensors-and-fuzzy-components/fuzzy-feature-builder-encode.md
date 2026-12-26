# FuzzyFeatureBuilder.encode()

> **Abstract:** Assembles the 480×1 derived `TemporalTensor` from current classes, deltas, goal deltas and context. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Assembles the 480×1 derived `TemporalTensor` from current classes, deltas, goal deltas and context. The node is a `fuzzy` component at architecture layer 4 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **PARAMETERS:** ElementPattern goals (goal-delta classes 87×1) + context inputs (109×1)
- **INPUTS:** InertialTensor (63×1), NavigationTensor (32×1), InteroceptiveTensor (5×1), ControlsTensor (42×1) — current 142×1 + temporal delta 142×1
- **OUTPUTS:** TemporalTensor: current classes (142×1), temporal delta (142×1), goal delta (87×1), context (109×1) = 480×1
- **TRAINING:** Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Kept deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.

## Deterministic or learned status

Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Kept deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.

Assembles the 480×1 TemporalTensor: 142×1 current perception classes, 142×1 temporal deltas, 87×1 goal deltas and 109×1 context features. Deterministic fixed assembly preserves causality and reproducibility; no weights.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`FuzzyFeatureBuilder.encode`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

First-frame deltas compare against zero; profile sizes determine the 142/142/87/109 split; no trainable parameters.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
