# FuzzyNavigationTensor.encode()

> **Abstract:** Encodes altitude and absolute heading into 32×1 ReLU fuzzy classes. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Encodes altitude and absolute heading into 32×1 ReLU fuzzy classes. The node is a `fuzzy` component at architecture layer 2 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **READINGS:** altitude (1×1), heading (1×1) — 2 raw SensorFrame scalars
- **PARAMETERS:** AircraftProfile centres + SensorFrame (altitude 8×1 centres, heading 24×1 cyclic sectors)
- **OUTPUTS:** ReLU fuzzy classes: ALT, HEAD (32×1 = 8 altitude + 24 heading)
- **TRAINING:** Deterministic — fixed AircraftProfile centres/sectors + reluFuzzyCyclic membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.

## Deterministic or learned status

Deterministic — fixed AircraftProfile centres/sectors + reluFuzzyCyclic membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.

Deterministic fuzzy relay encoding altitude and absolute heading into 32×1 classes; heading is cyclic over 24 sectors. Deterministic for explainable, reproducible perception; learning happens only in downstream weight banks.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`FuzzyNavigationTensor.encode`, `reluFuzzyCyclic`, `NAVIGATION_CHANNELS`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Altitude is converted to feet. Heading wraps modulo 2π over 24 sectors. Invalid readings yield zero classes.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
