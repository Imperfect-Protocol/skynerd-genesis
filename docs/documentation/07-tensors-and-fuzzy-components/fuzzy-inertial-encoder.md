# FuzzyInertialTensor.encode()

> **Abstract:** Encodes five raw inertial readings into 63×1 ReLU fuzzy classes. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Encodes five raw inertial readings into 63×1 ReLU fuzzy classes. The node is a `fuzzy` component at architecture layer 2 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **READINGS:** airspeed (1×1), vertical speed (1×1), pitch (1×1), bank (1×1), turn coordinator (1×1) — 5 raw SensorFrame scalars
- **PARAMETERS:** AircraftProfile centres (63×1 total: speed 11×1, vertical speed 13×1, pitch 13×1, bank 17×1, turn 9×1)
- **OUTPUTS:** ReLU fuzzy classes: ASI, VSI, PITCH, BANK, TURNCOORDINATOR (63×1)
- **TRAINING:** Deterministic — fixed AircraftProfile centres + reluFuzzy membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.

## Deterministic or learned status

Deterministic — fixed AircraftProfile centres + reluFuzzy membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.

Deterministic fuzzy relay encoding 5 raw inertial readings into 63×1 ReLU classes using fixed AircraftProfile centres. Deterministic for explainable, reproducible perception; learning happens only in downstream weight banks.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`FuzzyInertialTensor.encode`, `reluFuzzy`, `INERTIAL_CHANNELS`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Invalid readings yield zero classes. Profile centre changes alter dimensions. Deterministic membership has no trainable parameters.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
