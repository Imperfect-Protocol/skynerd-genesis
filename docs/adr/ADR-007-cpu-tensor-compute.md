# ADR-007: CPU-first tensor compute (WebGPU tensor service deferred)

**Status:** Accepted (gap-closure pass); opt-in inference path added by ADR-010 (CPU remains the deterministic reference/fallback)  
**Context:** Appendices A/B say "Use WebGPU for batched numeric work where
profiling supports it" and describe SoA GPU buffers/compute stages. The
repository's WebGPU pipeline (`src/pipeline/**`) is rendering-only;
`WEBGPU-PLAN.md` §0 notes "the servo tensor is tiny gather/scatter loops —
GPU win there is batching (waves), not single decisions", and Node (the
test/determinism runtime) has no `navigator.gpu`.

**Decision:** Keep the CPU implementation as the deterministic reference
for v0.1 tensor compute (contracts, encoders, temporal populations, STDP,
weight store, servo map). Do not add an unverifiable WebGPU compute path
without a profiling case and a cross-device parity harness. The existing
`GpuDevice`/`KernelQueue` infrastructure stays available for a future
`GpuTensorService` batched implementation, to be introduced only with
CPU/GPU parity tests.

**Consequence:** All tensor timing remains deterministic and testable
headlessly; GPU tensor acceleration remains an explicitly documented
future optimisation, not a hidden gap.
