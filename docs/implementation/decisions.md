# Implementation decisions

- [ADR-001](../adr/ADR-001-scheduler-identity.md) — ISRLU stun sweep is the
  `legacy_tensor_scheduler` baseline (no log-sigmoid exists in this repo).
- [ADR-002](../adr/ADR-002-module-home.md) — new `src/brain/**` beside the
  golden-frozen `src/learning/**`.
- [ADR-003](../adr/ADR-003-controls-tensor-semantics.md) — ControlsTensor is
  force-based; synthetic fixture only, no fabricated force readings.
- [ADR-004](../adr/ADR-004-configuration.md) — profile objects defaulting to
  frozen synthetic constants, fail-closed loading, versioned.
- [ADR-005](../adr/ADR-005-energy-tensor-boundary.md) — AoA-aware EnergyTensor
  with honest `unknown`; frozen classifier untouched.
- [ADR-006](../adr/ADR-006-eligibility-semantics.md) — sim-time exponential
  eligibility traces in a new module; legacy path preserved.
- [ADR-007](../adr/ADR-007-cpu-tensor-compute.md) — CPU-first tensor compute
- [ADR-008](../adr/ADR-008-hybrid-control-perception-pretraining.md) — continuous
  control/perception lesson errors with an explicit backprop +
  gradient-modulated Hebbian rule for the Stage A lesson regressors
  as the deterministic reference; WebGPU tensor service deferred until a
  profiling case and CPU/GPU parity harness exist.
