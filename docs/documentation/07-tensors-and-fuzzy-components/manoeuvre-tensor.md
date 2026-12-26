# ManoeuvreTensor

> **Abstract:** Stores the deterministic `PlanExecutor` lookup table: one-hot manoeuvre selector plus fuzzy parameter classes for the active manoeuvre. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Stores the deterministic `PlanExecutor` lookup table: one-hot manoeuvre selector plus fuzzy parameter classes for the active manoeuvre. The node is a `tensor` component at architecture layer 5 with role `manoeuvre`.

## Definition and dimensions

**Stored dimensionality:** `21×67`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **PARAMETERS:** deterministic mission legs + ManoeuvreParameterSpace (66×1 parameter classes)
- **STORES:** PlanExecutor table (21×67): one-hot manoeuvre selector 21×1 + 66×1 fuzzy parameter classes; stored manoeuvreWeights bank (21×21)
- **TRAINING:** Learned/evolved weights + deterministic lookup — stored manoeuvreWeights bank (21×21) is GA-evolved; PlanExecutor selection and fuzzy parameter layout are deterministic so manoeuvre/safety logic is verifiable and cannot be trained away.

## Deterministic or learned status

Learned/evolved weights + deterministic lookup — stored manoeuvreWeights bank (21×21) is GA-evolved; PlanExecutor selection and fuzzy parameter layout are deterministic so manoeuvre/safety logic is verifiable and cannot be trained away.

PlanExecutor lookup table (21×67): one-hot active manoeuvre selector 21×1 plus its 66×1 fuzzy parameter classes. Selection and parameter layout are deterministic; only the stored manoeuvreWeights bank (21×21) is GA-evolved.

## Implementation mapping

- `src/brain/tensors/manoeuvre.ts` (`ManoeuvreTensor`, `ManoeuvreParameterSpace`, `parameterKindsForManoeuvre`), `src/brain/learning/plan-executor.ts` (`PlanExecutor.step`)
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Only known manoeuvre names receive their specific parameter kinds; other names use the default kind list. Unpopulated parameter classes remain zero. Table width depends on the profile and can change between versions.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
