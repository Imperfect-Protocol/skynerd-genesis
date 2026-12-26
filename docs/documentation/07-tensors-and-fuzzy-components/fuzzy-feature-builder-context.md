# FuzzyFeatureBuilder.context

> **Abstract:** Encodes the 109×1 context block of rates, errors, integral, turn progress and capture latch. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Encodes the 109×1 context block of rates, errors, integral, turn progress and capture latch. The node is a `fuzzy` component at architecture layer 4 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **PARAMETERS:** ElementPattern rates, errors, integral, latches (109×1 context features)
- **OUTPUTS:** context fuzzy classes (109×1)
- **TRAINING:** Deterministic — fixed encoding of rates, errors, integral, turn progress and capture latch; no weights.

## Deterministic or learned status

Deterministic — fixed encoding of rates, errors, integral, turn progress and capture latch; no weights.

Encodes the 109×1 context block: rates, attitude/heading errors, speed/VSI errors, pitch integral, turn progress and capture latch. Deterministic fixed encoding with no weights.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`FuzzyFeatureBuilder.context`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Context is fixed deterministic encoding; profile thresholds determine class widths.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
