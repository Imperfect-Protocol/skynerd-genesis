# ControlsTensor

> **Abstract:** Stores the current fuzzy perception of measured actuator positions: aileron, elevator, rudder and throttle. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Stores the current fuzzy perception of measured actuator positions: aileron, elevator, rudder and throttle. The node is a `tensor` component at architecture layer 3 with role `input`.

## Definition and dimensions

**Stored dimensionality:** `42×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **STORES:** ReLU fuzzy classes: STEER X, STEER Y, RUDDER, THROTTLE (42×1)
- **TRAINING:** Deterministic — direct fixed fuzzy membership encoding of measured actuator positions using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

## Deterministic or learned status

Deterministic — direct fixed fuzzy membership encoding of measured actuator positions using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

Stores the 42×1 fuzzy class vector for aileron, elevator, rudder and throttle positions. Deterministic because it is a fixed AircraftProfile membership relay with no weights to learn.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`FuzzyControlsTensor.encode`, `CONTROL_CHANNELS`, `CONTROL_FUZZY_CENTRES`), `src/brain/adapters/sensor-frame.ts`, `src/app/unified-tensor-view.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Absent actuator readings default to zero. Fixed centres clamp out-of-range positions to edge classes. The simulator has no force sensors; tactile forces are synthetic diagnostics only and are not fabricated into live classes.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
