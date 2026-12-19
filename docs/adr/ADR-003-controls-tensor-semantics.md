# ADR-003: ControlsTensor semantics — measured forces, synthetic fixture only

**Status:** Accepted  
**Context:** The plan requires ControlsTensor to classify measured control
*forces* (push/pull/left/right, force rate, vibration), explicitly not
inferred from position. The simulator has no force sensor model; the frozen
`ControlsTensor` reads lever positions.

**Decision:** The new `src/brain/tensors/controls.ts` classifies control
forces from explicit force-sensor channels in the SensorFrame. Because the
simulator exposes no forces, those channels are absent/invalid by default
and the tensor outputs unknown/abstained classes. A clearly-labelled
synthetic force generator (`syntheticForceSample`) exists for unit tests
only; it is never wired into the live adapter by default.

**Consequence:** No fabricated force readings. Force polarity/sign tests
exercise the encoder on labelled synthetic fixtures; real force input
remains a documented gap.
