# Known limitations

- The simulator is an in-process synthetic "battle-C172" (1111 kg) — not a
  validated C172 and not a certified flight model. README notes dynamics are
  off, especially spin recovery. No simulator result is evidence of
  real-aircraft safety.
- No sensor-error model exists (no noise, latency, dropout, bias or validity
  flags in the simulator's own instruments). Faults are injected only by the
  explicit fault-injection layer for tests/campaigns.
- No force-feedback/control-force sensor exists; ControlsTensor force inputs
  are absent by default and only exercised via labelled synthetic fixtures.
- AoA, sideslip and load factor are simulator-internal truth (`AeroDiag`), not
  sensor channels; the adapter exposes AoA only through a clearly-labelled
  synthetic sensor option.
- No wind/turbulence model (`World` has constant rho, gravity only), so
  heading and ground track coincide.
- No validated stall/spin truth labels; departure/stall labels are synthetic
  model-based or explicit `unknown`.
- The frozen Python-parity learning stack (`src/learning/**`) is preserved
  untouched and is not the plan's tensor architecture; the Astra prototype is
  additive in `src/brain/**`.
- WebGPU is used for rendering only; tensor compute stays CPU (ADR-007:
  deterministic reference; GPU tensor service deferred pending a profiling
  case and CPU/GPU parity harness).
- Learned weights (H1/H2/H3) are wired into the guarded `LearnedServoMap`
  in `sim_experiment` mode only (bounded power-demand bias, still clamped
  and rate-limited). Results are reported honestly; H1 differs from B1 on
  some metrics and parity/negative results are retained in the reports.
- Simulator does not support mass/CG/environment variations; held-out
  mass/CG generalisation is untested.
- Out-of-distribution detection is a simple envelope/missing-core check, not
  a calibrated OOD model.
- Stage A backprop pretraining in the endless boot dialog covers four
  perception tasks (Flight PitchClass/BankClass, Location AltitudeBand,
  Energy StallMargin); all ten tensor rows and the full lesson set are
  shown, but Controls force, Maneuver sequence, Intuition and Mission
  remain deterministic/rule-based encoders in v0.1. Lesson supervision
  uses continuous instructor-versus-AI control error plus a secondary
  seven-instrument constraint through the learned dynamics model; tactile
  outputs use the explicitly labelled offline synthetic force fixture.
  Graded flight performance is still not itself a differentiable target.
  The boot bar averages every scenario row and counts uncomputed
  accuracies as 0; the seven rule-based tensor rows without Stage A
  classifiers therefore keep the bar below 100% until they are trained.
  The seven group workers race on the shared weight buffer without
  synchronisation, so browser checkpoints are nondeterministic; only the
  headless harness is deterministic for tests. The dialog never ends on
  its own; `?pretrain_iterations=N` auto-presses DONE after N chunks for
  tests.
- Wall-clock profiling is reported separately and never enters neural
  simulation time or deterministic hashes.
- GPU tensor inference is opt-in/async (`src/brain/gpu/`, ADR-010);
  synchronous tensor APIs and frozen goldens remain on the CPU. WGSL
  kernels use f32; browser parity should use f32 tolerance. f16, ELL/block
  sparse layouts and GPU training are not implemented.
- Stage A lesson policy/dynamics inputs are deltified (ADR-009), but the
  ten live Astra perception tensors still expose absolute classification
  axes (PitchClass, AltitudeBand, etc.). Simulator physics is the
  golden-frozen 50 Hz (20 ms) clock, so delta sampling is 20 ms; a true
  2 ms cadence requires changing and re-freezing the physics clock.
