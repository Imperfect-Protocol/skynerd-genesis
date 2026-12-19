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

1. **Pattern policy:** a mission-conditioned `PatternPolicy` per lesson,
   gated by maneuver element. Its input is the relational pattern vector:
   ALT/HEAD readings, ASI/VSI/PITCH/BANK/RPM, current yoke/rudder, and
   instructor-reference errors (bank, pitch, speed, vertical speed,
   heading/turn progress, rates, integral state). It predicts the four
   continuous controls directly; there is no sample index, no previous-
   lever residual, and no trajectory playback. Each element bank is a
   linear proportional-control pattern trained by backprop plus
   gradient-modulated Hebbian updates.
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
Stage A models, trained independently on their labelled classification
tasks; the pattern policy reads the measured pattern inputs directly so
moving classifier representations cannot destabilize the relational
control laws. The hybrid rule applies to the lesson pattern/dynamics
regressors only; Stage B reward-modulated Hebbian/STDP remains a separate
online phase and never updates frozen Stage A checkpoints.

## Comprehensive-flight acceptance

The boot trainer's default is the COMPLETE instructor flight: `lessonTicks`
is uncapped unless a test explicitly supplies a shorter cap. `test/
brain-comprehensive-e2e.test.ts` therefore runs the real boot defaults over
the complete 24,031-tick comprehensive instructor trajectory, not a
test-only model. For each control, full-range normalized mean absolute
error must give at least 99% accuracy; for each instrument the target is
95%. The report also retains the absolute tolerance (`0.01` controls,
`0.05` instruments), within-tolerance fraction, and worst-case error for
diagnostics. Heading and bank use circular error.

## Tactile data boundary

The simulator has no force sensors. Offline lesson fixtures attach clearly
labelled synthetic tactile forces from measured actuator deflection and
dynamic pressure. Live `ControlsTensor` behavior is unchanged: absent force
sensors remain unknown rather than being silently fabricated.
