# IntuitionTensor

> **Abstract:** Learned circuit-breaker urgency gate stored as a per-manoeuvre weight bank; its `intuitionGate()` result also routes resolution metadata unchanged. This page documents the node's exact T10 taxonomy, dimensions, deterministic or learned status, implementation references and limits.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) · [Glossary](../glossary.md)

## Purpose and scope

Learned circuit-breaker urgency gate stored as a per-manoeuvre weight bank; its `intuitionGate()` result also routes resolution metadata unchanged. The node is a `tensor` component at architecture layer 6 with role `intuition`.

## Definition and dimensions

**Stored dimensionality:** `21×372 -> 21×1`. Notation uses `×` between axes, rank-1 vectors as `A×1`, and `input shape -> output shape` only for genuine vector mappings; relay vectors display their stored shape only. Dimensions are derived from audited axes in `src/app/unified-tensor-view.ts`.

## T10 taxonomy

- **PARAMETERS:** hazard-gate thresholds (incipient 0.5×1, developed 0.9×1) and emergency latch (fixed safety invariants)
- **INPUTS:** InertialTensor (63×1), NavigationTensor (32×1), InteroceptiveTensor (5×1), ControlsTensor (42×1) — current + delta (284×1 = 142 current + 142 delta: 63+32+5+42 ×2); SkillsTensor (22×1 = 21 element weights + 1 expected anomaly); ManoeuvreTensor (66×1 parameters) = 372×1
- **OUTPUTS:** urgency gate 0..1 (1×1 scalar per selected manoeuvre)
- **PASS-THROUGH:** resolved manoeuvre parameters (66×1), manoeuvreIndex (1×1 scalar), phaseIndex (1×1 scalar or null), headTo (1×1 boolean) — routed to Skills/Executive/plan resolution, not produced by learned weights
- **TRAINING:** Learned/evolved weights + deterministic safety gate — intuitionWeights bank (21×372) + biases (21×1) are GA-evolved; hazardGate thresholds (incipient 0.5×1, developed 0.9×1) and the emergency latch are fixed deterministic safety invariants that learned urgency cannot override.

## Deterministic or learned status

Learned/evolved weights + deterministic safety gate — intuitionWeights bank (21×372) + biases (21×1) are GA-evolved; hazardGate thresholds (incipient 0.5×1, developed 0.9×1) and the emergency latch are fixed deterministic safety invariants that learned urgency cannot override.

Stored tensor is the per-manoeuvre weight bank 21×372 plus biases 21×1; per selected manoeuvre the active row maps 372×1 -> 1×1 urgency. intuitionGate() also routes resolution metadata (parameters 66×1, manoeuvreIndex 1×1, phaseIndex 1×1 or null, headTo 1×1) unchanged. Weights are GA-evolved; hazard gate and emergency latch are deterministic safety guards.

## Implementation mapping

- `src/brain/learning/unified-network.ts` (`intuitionFeatures`, `intuition`, `hazardGate`, `resolveManoeuvre`, `intuitionGate`), `src/brain/learning/emergency-latch.ts` (`EmergencyLatch`), `src/app/unified-brain.ts`
- Diagram metadata: `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`, `src/app/architecture-fields.ts`.
- Pretraining diagram link mapping: `src/app/documentation.ts`.

## Failure modes and limits

Learned urgency is clipped to `[0, 1]`. `hazardGate` overrides urgency to `1.0` for developed stall/spin and can suppress expected incipient hazards to `0.0`; those thresholds are fixed safety invariants. `EmergencyLatch` holds emergency until level flight is restored for 10 simulated seconds. Missing bank rows fall back to manoeuvre row zero.

## References

- [ADR-004 configuration](../../adr/ADR-004-configuration.md)
- [ADR-011 configurable tensor map](../../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning](../08-machine-learning/README.md)
