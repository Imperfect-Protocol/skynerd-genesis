# InteroceptiveTensor

> **Abstract:** Maps a 596×1 fuzzy instrument and interaction feature vector to five learned interoceptive classes: climb, descend, stall, spin-left and spin-right. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Maps a 596×1 fuzzy instrument and interaction feature vector to five learned interoceptive classes: climb, descend, stall, spin-left and spin-right. The node is a `tensor` component at architecture layer 3 with role `input`.

## Definition and dimensions

**Stored dimensionality:** `596×1 -> 5×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **READINGS:** airspeed, vertical speed, bank, turn coordinator, sideslip (596×1 fuzzy instrument feature vector)
- **PARAMETERS:** AircraftProfile centres (fixed) + learned interoceptive weights (5×596) + biases (5×1)
- **OUTPUTS:** CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT (5×1)
- **TRAINING:** Learned/evolved weights — interoceptiveWeights (5×596) + biases (5×1) are evolved by GA only in current code; no online SGD.

## Deterministic or learned status

Learned/evolved weights — interoceptiveWeights (5×596) + biases (5×1) are evolved by GA only in current code; no online SGD.

Learned five-class interoceptive tensor mapping a 596×1 fuzzy instrument feature vector to 5×1 classes; its 5×596 weights and 5×1 biases evolve through GA.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`interoceptiveInputFeatures`, `FuzzyInteroceptiveTensor.encode`, `INTEROCEPTIVE_CHANNELS`), `src/brain/learning/unified-network.ts` (`UnifiedTensorNetwork`, `UnifiedNetworkSnapshot.interoceptiveWeights`), `src/brain/learning/interoceptive-training.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

The linear map is clamped to `[0, 1]`. Missing checkpoint weights leave all classes at zero. Feature dimensions are profile-dependent. The synthetic battle-C172 model is not an aircraft POH; interoceptive classes are model labels, not certified stall warnings.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
