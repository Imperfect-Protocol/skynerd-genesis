# ManoeuvreParameterSpace

> **Abstract:** Defines the fuzzy class layout of every manoeuvre parameter kind used by `ManoeuvreTensor` and `PlanExecutor`. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Defines the fuzzy class layout of every manoeuvre parameter kind used by `ManoeuvreTensor` and `PlanExecutor`. The node is a `spec` component at architecture layer 1 with role `spec provider`.

## Definition and dimensions

**Diagram dimensionality marker:** `layout`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** manoeuvre parameter kinds and class widths (66×1 parameter classes across 21 manoeuvres) (layout)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

## Deterministic or learned status

Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

Fixed AircraftProfile specification provider for manoeuvre parameter kinds and class widths (66×1 parameter classes across 21 manoeuvres) (layout). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

## Implementation mapping

- `src/brain/tensors/manoeuvre.ts` (`ManoeuvreParameterSpace`, `parameterKindsForManoeuvre`, `widthOfKind`), `src/app/architecture-graph.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Widths depend on the active `AircraftProfile`. Nine parameter kinds exist: heading delta, waypoint bearing, altitude target, bank target, speed target, throttle target, vertical speed target, pitch target and expected interoceptive. Unsupported manoeuvre names fall back to the default kind list.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
