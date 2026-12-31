# SkillsTensor

> **Abstract:** Per-manoeuvre and per-phase lookup of normal element weights, expected-anomaly flag and emergency element weights. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Per-manoeuvre and per-phase lookup of normal element weights, expected-anomaly flag and emergency element weights. The node is a `tensor` component at architecture layer 6 with role `skills`.

## Definition and dimensions

**Stored dimensionality:** `21×21`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **PARAMETERS:** (manoeuvreIndex, phaseIndex) lookup selection (1×1 indices; up to 9 phases per manoeuvre)
- **STORES:** normal element weights (21×1), expected-anomaly flag (1×1), emergency element weights (21×1) per selected manoeuvre/phase; stored tables skillsElements (88 phase rows × 21 elements = 1,848), skillsExpectedAnomaly (88), skillsEmergency (21×21 = 441)
- **TRAINING:** Learned/evolved weights + deterministic lookup — stored skillsElements/skillsExpectedAnomaly/skillsEmergency tables are GA-evolved; (manoeuvreIndex, phaseIndex) table selection is deterministic.

## Deterministic or learned status

Learned/evolved weights + deterministic lookup — stored skillsElements/skillsExpectedAnomaly/skillsEmergency tables are GA-evolved; (manoeuvreIndex, phaseIndex) table selection is deterministic.

Per-manoeuvre/phase lookup table of normal element weights (21×1), expected-anomaly flag (1×1) and emergency element weights (21×1). Table selection by indices is deterministic; the stored weight tables are GA-evolved.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`UnifiedTensorNetwork.skills`, `UnifiedNetworkSnapshot.skillsElements`, `skillsExpectedAnomaly`, `skillsEmergency`), `src/app/unified-brain.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Missing phase rows return zero element weights. Expected anomaly is clamped to `[0, 1]`. Emergency weights are indexed by manoeuvre, not phase. Table selection by `(manoeuvreIndex, phaseIndex)` is deterministic.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
