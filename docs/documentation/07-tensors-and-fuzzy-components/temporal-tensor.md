# TemporalTensor

> **Abstract:** Stores the 480×1 derived feature vector assembled by `FuzzyFeatureBuilder.encode`: current classes, temporal deltas, goal deltas and context features. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Stores the 480×1 derived feature vector assembled by `FuzzyFeatureBuilder.encode`: current classes, temporal deltas, goal deltas and context features. The node is a `tensor` component at architecture layer 5 with role `temporal`.

## Definition and dimensions

**Stored dimensionality:** `480×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **PARAMETERS:** ElementPattern goals (goal-delta classes 87×1) + context inputs (109×1)
- **STORES:** 480×1 derived feature vector: current classes 142×1, temporal deltas 142×1, goal deltas 87×1, context 109×1
- **TRAINING:** Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.

## Deterministic or learned status

Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.

Derived 480×1 feature vector built by FuzzyFeatureBuilder.encode(); it has no learned weights. Deterministic fixed assembly preserves causality, reproducibility and a stable feature basis.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`FuzzyFeatureBuilder`, `UnifiedTensorNetwork.executiveInput`), `src/app/unified-tensor-view.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

The first frame compares against a zero previous-frame vector. Missing readings propagate as zeros. The 480 dimension is tied to the active profile centre counts; changing the profile changes the shape and invalidates checkpoint compatibility.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
