# NavigationTensor

> **Abstract:** Stores the current fuzzy perception of altitude and absolute heading; `PlanExecutor` decodes it for waypoint and heading triggers. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Stores the current fuzzy perception of altitude and absolute heading; `PlanExecutor` decodes it for waypoint and heading triggers. The node is a `tensor` component at architecture layer 3 with role `input`.

## Definition and dimensions

**Stored dimensionality:** `32×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **STORES:** ReLU fuzzy classes: ALT, HEAD (32×1)
- **TRAINING:** Deterministic — direct fixed fuzzy membership encoding of altitude and heading using AircraftProfile centres/sectors; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

## Deterministic or learned status

Deterministic — direct fixed fuzzy membership encoding of altitude and heading using AircraftProfile centres/sectors; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

Stores the 32×1 fuzzy classes for altitude and absolute heading; PlanExecutor monitors it for waypoint and heading triggers. Deterministic because it is a fixed AircraftProfile membership relay with no weights.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`FuzzyNavigationTensor.encode`, `reluFuzzyCyclic`, `NAVIGATION_CHANNELS`), `src/brain/learning/plan-executor.ts` (`decodeNavigation`), `src/brain/config/profile.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Altitude is converted from metres to feet with `altitude * 3.28084` before membership. Heading is cyclic over 24 equal sectors and wraps modulo 2π. Missing readings produce zero classes. Decoded confidence is the clipped activation sum, not a calibrated probability.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
