# FuzzyInteroceptiveTensor.encode()

> **Abstract:** Runs the learned linear map over 596×1 fuzzy instrument features to produce 5×1 interoceptive classes. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Runs the learned linear map over 596×1 fuzzy instrument features to produce 5×1 interoceptive classes. The node is a `fuzzy` component at architecture layer 2 with role `fuzzy logic`.

## Definition and dimensions

**Diagram dimensionality marker:** `fuzzy`. This component is a deterministic or learned functional block rather than a standalone stored matrix; its item counts are listed in the taxonomy below.

## T10 taxonomy

- **READINGS:** airspeed, vertical speed, bank, turn coordinator, sideslip (596×1 fuzzy instrument feature vector)
- **PARAMETERS:** AircraftProfile centres (fixed) + learned interoceptive weights (5×596) + biases (5×1)
- **OUTPUTS:** InteroceptiveTensor classes: CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT (5×1)
- **TRAINING:** Learned/evolved weights — interoceptiveWeights (5×596) + biases (5×1) are evolved by GA only in current code; no online SGD.

## Deterministic or learned status

Learned/evolved weights — interoceptiveWeights (5×596) + biases (5×1) are evolved by GA only in current code; no online SGD.

Learned five-output interoceptive linear map over a 596×1 fuzzy instrument feature vector producing 5×1 classes; weights and biases evolve through GA.

## Implementation mapping

- `src/brain/tensors/fuzzy.ts` (`interoceptiveInputFeatures`, `FuzzyInteroceptiveTensor.encode`), `src/brain/learning/unified-network.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Outputs are clamped to `[0, 1]`; absent weights produce zeros; profile changes alter the feature dimension.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
