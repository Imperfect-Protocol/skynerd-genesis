# InertialTensor

> **Abstract:** Stores the current fuzzy perception of the five inertial flight instruments: airspeed, vertical speed, pitch, bank and turn coordinator. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Stores the current fuzzy perception of the five inertial flight instruments: airspeed, vertical speed, pitch, bank and turn coordinator. The node is a `tensor` component at architecture layer 3 with role `input`.

## Definition and dimensions

**Stored dimensionality:** `63×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **STORES:** ReLU fuzzy classes: ASI, VSI, PITCH, BANK, TURNCOORDINATOR (63×1)
- **TRAINING:** Deterministic — direct fixed fuzzy membership encoding of raw instrument readings using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

## Deterministic or learned status

Deterministic — direct fixed fuzzy membership encoding of raw instrument readings using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.

Stores the 63×1 ReLU fuzzy class vector for ASI, VSI, pitch, bank and turn coordinator. Deterministic because it is a fixed AircraftProfile membership relay with no weights to learn.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`FuzzyInertialTensor.encode`, `reluFuzzy`, `INERTIAL_CHANNELS`), `src/brain/config/profile.ts` (`AircraftProfile`, `DEFAULT_PROFILE`), `src/app/unified-tensor-view.ts` (`UNIFIED_TENSOR_SPECS`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Missing or invalid `SensorFrame` readings produce zero classes for that channel. The turn-coordinator reading is normalised by `turn * 3.0` before fuzzy membership. Fixed class centres saturate to the edge class outside their range. Dimensions change if the profile centre tables change.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
