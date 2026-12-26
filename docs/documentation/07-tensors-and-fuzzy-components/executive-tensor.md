# ExecutiveTensor

> **Abstract:** Learned executive controller mapping the 546×1 Temporal plus Manoeuvre input to four normalised lever demands. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Learned executive controller mapping the 546×1 Temporal plus Manoeuvre input to four normalised lever demands. The node is a `tensor` component at architecture layer 7 with role `executive`.

## Definition and dimensions

**Stored dimensionality:** `546×1 -> 4×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **PARAMETERS:** Skills blended element weights (21×1) selecting executive banks (4×546 weights + 4×1 biases per manoeuvre/element)
- **INPUTS:** TemporalTensor (480×1), ManoeuvreTensor parameters (66×1) = 546×1
- **OUTPUTS:** control demands X roll, Y pitch, R rudder, T throttle (4×1 normalized)
- **TRAINING:** Online-trained weights (SGD) + GA — executiveWeights (4×546 per manoeuvre/element) + biases (4×1) update via learnExecutive()/learnFromInstructor() and GA; servo limits and gentle guard remain fixed deterministic safety limits.

## Deterministic or learned status

Online-trained weights (SGD) + GA — executiveWeights (4×546 per manoeuvre/element) + biases (4×1) update via learnExecutive()/learnFromInstructor() and GA; servo limits and gentle guard remain fixed deterministic safety limits.

Learned executive controller mapping the 546×1 Temporal+Manoeuvre input to 4×1 normalized lever demands. Weights train online via SGD and GA; servo limits and gentle guard are fixed deterministic safety guards.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`executiveInput`, `executive`, `learnExecutive`), `src/app/unified-brain.ts` (`UnifiedManoeuvreBrain.predict`, `learnFromInstructor`), `src/brain/learning/unified-training-rules.ts`, `src/brain/learning/gentle-guard.ts`, `src/brain/learning/impulse-servo.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Sparse manoeuvre/element banks can be null and are skipped. Output is clipped and then shaped by the fixed gentle guard and impulse servo; those limits cannot be trained away. Online SGD uses a clamped learning rate (default `0.02`, maximum `0.5`) and bounded weights.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
