# FuzzyFeatureBuilder.intuitionBase()

> **Abstract:** Slices the 284×1 current and delta perception classes for `IntuitionTensor`. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Slices the 284×1 current and delta perception classes for `IntuitionTensor`. The node is a `fuzzy` component at architecture layer 4 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **INPUTS:** InertialTensor (63×1), NavigationTensor (32×1), InteroceptiveTensor (5×1), ControlsTensor (42×1) current + delta classes (284×1)
- **OUTPUTS:** compact IntuitionTensor perception base (284×1)
- **TRAINING:** Deterministic — fixed slice of current and delta perception classes; no weights.

## Deterministic or learned status

Deterministic — fixed slice of current and delta perception classes; no weights.

Slices the 284×1 current and delta perception classes into the compact feature base consumed by IntuitionTensor. Deterministic fixed slice with no weights.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`FuzzyFeatureBuilder.intuitionBase`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Only slices existing features; no weights; shape follows profile widths.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
