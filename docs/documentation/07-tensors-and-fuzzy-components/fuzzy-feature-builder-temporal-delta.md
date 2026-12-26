# FuzzyFeatureBuilder.temporalDelta

> **Abstract:** Computes the 142×1 class-wise current minus previous-frame block. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Computes the 142×1 class-wise current minus previous-frame block. The node is a `fuzzy` component at architecture layer 4 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **INPUTS:** InertialTensor (63×1), NavigationTensor (32×1), InteroceptiveTensor (5×1), ControlsTensor (42×1) current and previous-frame classes (142×1 each)
- **OUTPUTS:** temporal delta block (142×1)
- **TRAINING:** Deterministic — fixed class-wise current minus previous-frame subtraction; no weights.

## Deterministic or learned status

Deterministic — fixed class-wise current minus previous-frame subtraction; no weights.

Computes the 142×1 class-wise current minus previous-frame differences; the first frame compares against zero. Deterministic fixed subtraction with no weights.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`FuzzyFeatureBuilder.temporalDelta`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

First frame uses a zero previous vector; missing readings propagate as zeros.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
