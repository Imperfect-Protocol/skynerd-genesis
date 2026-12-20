# ADR-009: Deltifying tensor architecture

## Status

Accepted for the Stage A lesson policy and dynamics models, and available
as a reusable brain tensor (`DeltaRuleTensor`).

## Context

The Stage A pattern policy and dynamics regressor were still trained on
absolute instrument readings (ALT, HEAD, ASI, VSI, PITCH, BANK, RPM) and
absolute control positions. The requested brain behaviour is relational:

```text
when A - B > C then output K
```

where `A - B` may be a difference between two readings, tactile feedback,
two time moments of the same reading, or two time moments of two different
readings. A brain that acts on differences is invariant to constant offsets
and learns thresholds/relationships rather than memorising operating points.

## Decision

Add `src/brain/tensors/delta.ts` as the deltifying layer:

- `DeltaTermSpec` defines `left(t) - right(t - lagTicks)` and carries an
  optional `group` (`"goal"` for actual-minus-desired terms, internal
  otherwise). Goal deltas drive the "what next" decision; internal
  system deltas drive the "how" execution.
- Helpers construct same-time cross-channel terms (`A(t)-B(t)`),
  temporal same-channel terms (`A(t)-A(t-lag)`), cross-time different-reading
  terms (`A(t)-B(t-lag)`), and explicit pair lists.
- `Deltifier` keeps a short per-channel history and evaluates the terms;
  missing/gapped evidence yields an explicit `null` delta, never a zero.
- `DeltaRuleSpec` / `DeltaObservation` evaluate `A - B > C -> K`.
- `DeltaRuleTensor` turns a rule bank into a normal named-axis
  `TensorFrame` (multi-label `DeltaRules` axis plus confidence).

Lesson training (`src/app/lesson-samples.ts`, `src/app/boot-curriculum.ts`)
now feeds only deltas to both learned models:

- **Pattern policy:** same-time cross-channel deltas among the ten
  perception channels, temporal deltas of perception and control channels,
  curated cross-time different-reading pairs, plus relational reference
  errors (`target - reading`), accumulated error/heading deltas, body-rate
  derivatives and `alpha - pitch`. No absolute reading or constant flag is
  an input.
- **Dynamics:** cross-channel deltas among perception + controls, temporal
  deltas of every channel, and cross-time `perception(t) - control(t-1)`
  deltas. The target remains the perception delta `next - current` through
  the residual skip connection.
- Delta features are scaled by 1/2 (deltas of normalized channels lie in
  `[-2,2]`), keeping learned inputs in the same `[-1,1]` range as before.
- The secondary perception gradient is propagated through the delta terms
  back to the four predicted control channels by the same chain rule
  (`dynamicsControlGradient`).

## Consequences

- The comprehensive-flight acceptance gate still passes at the real boot
  defaults: controls ≥ 99% (99.72/99.70/99.81/99.38) and instruments ≥ 95%
  (99.26–99.81).
- Simulator physics remains the golden-frozen 50 Hz (20 ms) clock; the
  architecture supports finer sampling (e.g. 2 ms) but a true 2 ms cadence
  requires changing and re-freezing the physics clock contract.
- The ten live Astra perception tensors keep their existing named absolute
  classification axes; their Stage A lesson training path is delta-based,
  and `DeltaRuleTensor` is available for wiring further tensors to deltas.
