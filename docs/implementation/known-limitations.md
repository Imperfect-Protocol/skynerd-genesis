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
- WebGPU is used for rendering only; `GpuTensorService` remains unbuilt — all
  tensor compute is CPU (deterministic reference implementation).
- Learned weights (H1/H2/H3) are computed and logged/checkpointed but are not
  yet consumed by ServoTensor, so their control metrics match B1 in v0.1 —
  retained as a negative result.
- Simulator does not support mass/CG/environment variations; held-out
  mass/CG generalisation is untested.
- Out-of-distribution detection is a simple envelope/missing-core check, not
  a calibrated OOD model.
