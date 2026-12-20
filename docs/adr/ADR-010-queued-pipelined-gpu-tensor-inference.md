# ADR-010: Queued, pipelined GPU tensor inference

## Status

Accepted. Partially supersedes ADR-007's deferral for opt-in inference;
CPU remains the deterministic reference and fallback.

## Context

ADR-007 kept tensor compute on the CPU and deferred a `GpuTensorService`.
The renderer already owns one `GpuDevice` (`imperfect-graphics`), and
the brain needs an inference path that is safe on an Apple M2 Air and
portable to NVIDIA WebGPU implementations.

## Decision

Implement `src/brain/gpu/` as a queued GPU inference engine:

- **Queue + scheduler:** callers enqueue MLP, sparse CSR SpMV and
  delta-rule jobs; the engine groups compatible jobs into small batches
  and schedules them in flushes.
- **Fairness:** per-client queues with weighted fair allocation
  (`allocated / weight` ratio), rotating round-robin ties, and a
  starvation guard (`maxStarvationFlushes`, default 4); `fairness: "fifo"`
  remains available for comparison. Callers pass `{ client, weight }` per
  job so fast loops cannot starve slow ones.
- **Pipelining:** a ring of 2–3 pipeline slots overlaps upload/compute
  with asynchronous staging readback; backpressure waits for a free slot
  instead of growing GPU memory without bound.
- **Resident weights:** model matrices, CSR arrays and rule tables are
  uploaded once at registration and reused across flushes. Only packed
  inputs and small uniform params are written per flush.
- **M2/NVIDIA-friendly tiling:** `@workgroup_size(64)` (multiple of
  NVIDIA's 32 and Apple's 64 SIMD width), 64-sample MLP tiles, workgroup
  shared weight cache capped at 8 KiB, row-parallel CSR kernel, and
  per-flush batch caps.
- **Sparse representation:** CSR row-offset index map + column indices
  + values for sparse tensors; COO is accepted at construction and
  canonicalised to CSR.
- **Fallback:** no device or device/map failure runs the same queue on
  the deterministic CPU reference.
- **Integration:** `PretrainedBrain.attachGpu(engine)` uploads frozen
  models and exposes `probabilitiesAsync`; the browser app attaches the
  engine to the renderer's existing GPU device.

## Consequences

- Headless tests stay on the CPU path and deterministic goldens are
  unchanged.
- GPU inference is opt-in/async; synchronous tensor APIs remain CPU.
- WGSL kernels use `f32`; browser parity tests should use f32 tolerance,
  while CPU fallback matches `MlpClassifier` within `1e-6`.
- Further optimisations (f16, ELL/block-sparse layouts, fused pipelines)
  remain future work behind the same engine surface.
