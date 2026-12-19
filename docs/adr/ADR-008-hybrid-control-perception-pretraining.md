# ADR-008: Hybrid control/perception pretraining

## Status

Accepted for the Stage A lesson regressors.

## Context

The original boot lesson head classified discrete servo stops. That hides
continuous instructor-versus-AI lever error and does not model what a
control does to the next instrument frame. The requested objective has a
primary four-channel control error and a secondary flight-instrument
constraint. The project plan also requires an explicit combined rule before
backpropagation and Hebbian plasticity may update the same weight bank.

## Decision

Use two continuous `HybridMlpRegressor` networks per lesson:

1. **Policy:** trusted tensor probabilities, all perception axes, previous
   lever positions and observable element/phase context produce normalized
   Steering X, Steering Y, Rudder and Throttle. Its primary target is the
   instructor's continuous four-lever command. A zero-initialized residual
   correction is added to the previous lever positions.
2. **Dynamics:** normalized perception plus those four controls predicts
   the next 20 ms perception frame: ASI, VSI, ALT, HEAD, PITCH, BANK, RPM,
   and tactile Steering X/Y/Rudder. A zero-initialized residual correction
   is added to the current perception. It is fitted to the instructor's
   actual control-to-next-perception transitions.

The policy's secondary loss is the mean squared error on the first seven
instrument outputs only. Its gradient is propagated through the dynamics
network to the four predicted controls and added to the primary control
gradient with strong weights: `controlWeight` 4.0 for the primary term and
`secondaryWeight` 2.0 for the instrument term. The three tactile outputs
remain dynamics targets, not extra policy-loss terms. Batch Adam is used
for the full-flight fit; the online worker path uses the same local rule.

Each regressor uses backpropagation plus a local gradient-modulated
Hebbian term. For an output connection with pre-synaptic activity `x`,
post-synaptic activity `y`, and backprop output gradient `g`:

```text
descent = -g
weight_delta = learning_rate * descent * x
             + hebbian_rate * descent * x * y
```

The hidden-layer rule is analogous, using the hidden pre-activation error
and its input/hidden activities. Weights are bounded. This is an explicit
combined rule, not unmodulated co-activation and not a claim that temporal
association proves physical causation.

The four perception tensor classifiers remain the existing frozen-checkpoint
Stage A models. The hybrid rule applies to the lesson policy/dynamics
regressors only; Stage B reward-modulated Hebbian/STDP remains a separate
online phase and never updates frozen Stage A checkpoints.

## Comprehensive-flight acceptance

The boot trainer's default is the COMPLETE instructor flight: `lessonTicks`
is uncapped unless a test explicitly supplies a shorter cap. `test/
brain-comprehensive-e2e.test.ts` therefore runs the real boot defaults over
the complete 24,031-tick comprehensive instructor trajectory, not a
test-only model. For each control, full-range normalized
error must have mean accuracy at least 99% and at least 99% of frames must
satisfy `|AI - instructor| <= 0.01`. For each instrument, the corresponding
targets are 95% and `0.05`. Heading and bank use circular error. The report
also retains each channel's maximum error for diagnostics.

## Tactile data boundary

The simulator has no force sensors. Offline lesson fixtures attach clearly
labelled synthetic tactile forces from measured actuator deflection and
dynamic pressure. Live `ControlsTensor` behavior is unchanged: absent force
sensors remain unknown rather than being silently fabricated.
