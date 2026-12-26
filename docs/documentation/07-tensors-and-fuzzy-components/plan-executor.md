# PlanExecutor

> **Abstract:** Deterministic mission plan runner consuming decoded `NavigationTensor` and `IntuitionTensor` urgency. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Deterministic mission plan runner consuming decoded `NavigationTensor` and `IntuitionTensor` urgency. The node is a `plan` component at architecture layer 3 with role `plan executor`.

## Definition and dimensions

**Diagram dimensionality marker:** `plan`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **PARAMETERS:** deterministic mission legs + ManoeuvreParameterSpace (66×1 parameter classes across 21 manoeuvres)
- **INPUTS:** NavigationTensor (32×1), IntuitionTensor urgency (1×1)
- **OUTPUTS:** ManoeuvreTensor selection (21×1 one-hot) + waypoint/emergency parameters (66×1)
- **TRAINING:** Deterministic — explicit mission state machine and fuzzy parameter layout; no weights. Kept deterministic so manoeuvre selection and safety/phase logic are verifiable and cannot be trained away.

## Deterministic or learned status

Deterministic — explicit mission state machine and fuzzy parameter layout; no weights. Kept deterministic so manoeuvre selection and safety/phase logic are verifiable and cannot be trained away.

Deterministic mission plan runner with no weights. It monitors NavigationTensor (32×1) triggers, accepts IntuitionTensor urgency (1×1) for emergency replanning, and emits ManoeuvreTensor selection (21×1) plus parameters (66×1).

## Implementation mapping

- `src/brain/learning/plan-executor.ts` (`PlanExecutor`, `decodeNavigation`, `PlanLeg`, `PlanTrigger`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Requires at least one leg; unknown manoeuvre names fail validation; triggers use deterministic tolerances; emergency threshold defaults to `0.5`.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
