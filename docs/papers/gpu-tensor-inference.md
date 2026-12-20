# Queued, Pipelined WebGPU Tensor Inference for SKYNERD Genesis

**White Paper — SKYNERD Genesis**  
**Date:** 20 December 2026

## Abstract

SKYNERD Genesis runs on the browser's WebGPU API and must behave well on
an Apple M2 Air (integrated GPU, unified memory, small power budget) while
remaining portable to NVIDIA and other WebGPU implementations. This paper
specifies a GPU tensor-inference engine that:

1. **queues** tensor inference requests instead of dispatching each one
   immediately;
2. **schedules** queued work into batches and tiles that fit M2-friendly
   workgroups;
3. **pipelines** upload, GPU compute and readback with a small ring of
   buffer slots;
4. **keeps weights resident** on the GPU and uploads only compact input
   payloads;
5. uses **CSR sparse representations** for sparse tensors and **packed
   index maps** instead of dense expansion;
6. **falls back to the deterministic CPU implementation** when WebGPU is
   unavailable or the device is lost.

The engine is implemented in `src/brain/gpu/` and is wired to the existing
`GpuDevice` in the browser. All headless tests stay on the CPU reference.

---

## 1. Constraints and Goals

### 1.1 Hardware and platform constraints

- Target browser: WebGPU (Chrome/Edge/Safari on macOS).
- Primary development machine: Apple M2 Air — integrated GPU with shared
  system memory, so GPU bandwidth and power are finite and VRAM pressure
  can hurt the whole machine.
- Portability target: NVIDIA and other WebGPU adapters. Kernels must not
  rely on CUDA-only concepts or vendor-specific limits.
- Headless test runtime (Node) has no `navigator.gpu`; tests and goldens
  must remain deterministic on the CPU.

### 1.2 WebGPU facts that drive the design

From the WebGPU specification and community guidance:

- Workgroup invocations default to at most 256 and workgroup storage to
  at most 16 KiB; Apple Metal exposes 32 KiB workgroup storage and up to
  1024 invocations, while the portable baseline is 256 invocations.
- Workgroup sizes of 64 (or 128/256) are multiples of the 32-thread
  warp/SIMD width on NVIDIA and Apple GPUs; 64 is a safe small tile.
- Default `maxStorageBufferBindingSize` is 128 MiB and default
  `maxBufferSize` is 256 MiB. Mac implementations report larger limits,
  but portable code must stay well below the default tier.
- `minStorageBufferOffsetAlignment` is typically 256 bytes; we avoid
  sub-buffer offsets entirely by keeping separate small buffers per model
  and slot.
- Pipelines, bind groups and buffers should be created once and reused;
  creating them per dispatch causes CPU stalls and validation overhead.
- Many tiny submits are expensive: record multiple dispatches into one
  command encoder and submit once per flush.
- `mapAsync` readback is a round trip: one measured example showed
  ~0.3 ms of GPU compute but ~3 ms from submit to mapped result. Keep data
  on the GPU where possible, read back only the requested outputs, and
  rotate 2–3 staging buffers so a readback does not stall the next
  dispatch.
- `device.queue.writeBuffer` is the preferred small-update path; avoid
  re-uploading large constant data every frame.
- Sparse GPU libraries generally build in COO and execute in CSR for
  SpMV/SpMM; CSR is the compact row-offset index map for row-wise sparse
  execution. ELL/block formats can help regular sparsity but pad ragged
  rows.

These facts lead directly to the architecture below.

---

## 2. Design Overview

```
caller (PretrainedBrain / tensor code / app)
        │  enqueue(job) -> Promise<result>
        ▼
┌──────────────────────────────┐
│  TensorJobQueue              │  coalesces requests by kind + model
└──────────────┬───────────────┘
               │ scheduler pump (async)
               ▼
┌──────────────────────────────┐
│  GpuTensorEngine             │  batching + tiling + pipeline slots
│  ┌────────────────────────┐  │
│  │ slot 0: in/out/staging │  │  ← in flight
│  │ slot 1: in/out/staging │  │  ← in flight / readback
│  │ slot 2 (optional)      │  │
│  └────────────────────────┘  │
└──────────────┬───────────────┘
               │ one command encoder per flush
               ▼
     WebGPU compute pipeline     or     deterministic CPU fallback
```

The engine supports three job families, chosen because they are the
actual inference shapes in the brain:

1. **Dense MLP inference** — `MlpClassifier` perception tensors
   (`pitch`, `bank`, `altitude`, `stall margin`), with tanh hidden layer
   and softmax output.
2. **Sparse CSR matrix-vector product** — sparse associative weight maps
   (`WeightStore`-style connections) and any sparse tensor activation.
3. **Delta-rule tensor inference** — `DeltaRuleTensor` rule banks
   (`A - B > C -> K`) evaluated with smooth threshold activations.

Every job returns a `Promise`; the caller may enqueue many tensors and
await all results. The scheduler picks them up in arrival order, groups
compatible jobs, and submits batches through the pipeline ring.

---

## 3. Tensor Representations

### 3.1 Dense MLP tensors

An MLP model is the tuple

$$
\mathcal{M} = (I, H, O, W^{(1)}, b^{(1)}, W^{(2)}, b^{(2)}),
$$

with $W^{(1)} \in \mathbb{R}^{H \times I}$,
$W^{(2)} \in \mathbb{R}^{O \times H}$,
$b^{(1)} \in \mathbb{R}^{H}$,
$b^{(2)} \in \mathbb{R}^{O}$.
All weights are uploaded once as `f32` storage buffers when the model is
registered and stay resident for the engine's lifetime.

A batch of $B$ input vectors $x^{(s)} \in \mathbb{R}^{I}$ is packed
**structure-of-arrays** (SoA):

$$
\text{input}[i \cdot B + s] = x^{(s)}_i,
\qquad 0 \le i < I,\ 0 \le s < B.
$$

SoA makes consecutive GPU invocations read consecutive addresses for a
fixed feature index. The output buffer is sample-major:

$$
\text{output}[s \cdot O + o] = p^{(s)}_o,
\qquad 0 \le s < B,\ 0 \le o < O.
$$

The inference equations are

$$
z^{(s)}_h = \tanh\!\left(
b^{(1)}_h + \sum_{i=0}^{I-1} W^{(1)}_{h,i}\,x^{(s)}_i
\right),
\qquad h = 0,\dots,H-1,
$$

$$
\ell^{(s)}_o = b^{(2)}_o + \sum_{h=0}^{H-1} W^{(2)}_{o,h}\,z^{(s)}_h,
\qquad o = 0,\dots,O-1,
$$

$$
p^{(s)}_o =
\frac{\exp(\ell^{(s)}_o - m^{(s)})}
{\sum_{j=0}^{O-1}\exp(\ell^{(s)}_j - m^{(s)})},
\qquad
m^{(s)} = \max_o \ell^{(s)}_o.
$$

### 3.2 Sparse CSR tensors

A sparse matrix $A \in \mathbb{R}^{R \times C}$ with $\mathrm{nnz}$
nonzeros is stored as

$$
\begin{aligned}
\text{rowPtr} &\in \mathbb{N}^{R+1}, \\
\text{colIdx} &\in \mathbb{N}^{\mathrm{nnz}}, \\
\text{values} &\in \mathbb{R}^{\mathrm{nnz}}.
\end{aligned}
$$

Row $r$ owns entries $k \in [\text{rowPtr}_r, \text{rowPtr}_{r+1})$.
The storage is

$$
\text{bytes}_{\mathrm{CSR}} = 4(R+1) + 4\,\mathrm{nnz} + 4\,\mathrm{nnz}
= 4(R+1) + 8\,\mathrm{nnz},
$$

versus $4RC$ bytes for the dense matrix. CSR is chosen when

$$
\frac{\mathrm{nnz}}{RC} \ll 1,
$$

and specifically for our associative maps the density is far below the
break-even point $1/2$ (the index map costs $8$ bytes per nonzero versus
$4$ bytes per dense entry).

A batch of $B$ vectors $x^{(s)} \in \mathbb{R}^{C}$ is packed SoA:

$$
X[c \cdot B + s] = x^{(s)}_c,
$$

and the SpMV kernel computes

$$
Y[r \cdot B + s]
= \sum_{k=\text{rowPtr}_r}^{\text{rowPtr}_{r+1}-1}
\text{values}[k]\,X[\text{colIdx}[k] \cdot B + s].
$$

This is a **packed index map**: the row offset array maps a logical row
index to its physical slice of nonzeros, without ever materialising the
dense $R \times C$ matrix. For future fixed-pattern sparsity (e.g. a
fixed wiring mask), an ELLPACK or block-sparse layout could be added
behind the same `SparseTensor` interface, but CSR is the general compact
baseline.

### 3.3 Delta-rule tensors

A delta-rule bank has $T$ delta terms and $R$ rules. Rule $r$ is

$$
(\tau_r, C_r, K_r, \sigma_r),
$$

where $\tau_r$ selects a delta term, $C_r$ is the threshold, $K_r$ is the
output label, and $\sigma_r$ is the softness. A batch of $B$ observations
is packed as $D[s \cdot T + j]$ with a known mask $M[s \cdot T + j] \in
\{0,1\}$. The GPU activation is

$$
a^{(s)}_r =
\begin{cases}
0, & M[s \cdot T + \tau_r] = 0, \\[4pt]
\dfrac{1}{1 + \exp\!\left(-\dfrac{D[s \cdot T + \tau_r] - C_r}{\sigma_r}\right)},
& M[s \cdot T + \tau_r] = 1.
\end{cases}
$$

This is exactly the smooth threshold rule of the deltifying tensor
architecture.

---

## 4. Kernel Tiling and Workgroups

### 4.1 MLP kernel: sample-tiled workgroups

The MLP kernel uses `@workgroup_size(64)`. Each workgroup processes a
tile of up to $64$ samples; each invocation computes one complete sample
(hidden activations and softmax) in registers. The dispatch is

$$
\text{groups}_x = \left\lceil \frac{B}{64} \right\rceil.
$$

For small models whose total weight count is at most $2048$ floats
($8$ KiB), the shader also declares workgroup shared arrays for the
weights:

```
var<workgroup> shW1: array<f32, I*H>;
var<workgroup> shW2: array<f32, O*H>;
```

and the 64 invocations cooperatively copy the resident weight buffers
into shared memory before a `workgroupBarrier()`. Every invocation then
reads weights from fast threadgroup storage instead of global storage.
This keeps the working set tiny and tile-local, which suits the M2's
small threadgroup memory and also maps cleanly to NVIDIA's 32-thread
warps (two warps per workgroup). If a future model exceeds the shared
budget, the generator emits a global-storage variant with the same
interface.

### 4.2 Sparse kernel: row-tiled 2D dispatch

The sparse kernel uses `@workgroup_size(64)` over the row dimension and
a second dispatch dimension over the batch:

$$
\text{groups}_x = \left\lceil \frac{R}{64} \right\rceil,
\qquad
\text{groups}_y = B.
$$

Invocation $(\text{row}, s)$ walks the row's CSR slice. No atomics are
needed and each output element is written exactly once.

### 4.3 Delta-rule kernel: flat output tiling

Each invocation computes one `(sample, rule)` activation:

$$
\text{groups}_x = \left\lceil \frac{B \cdot R}{64} \right\rceil.
$$

The threshold and softness arrays are resident; only the $B \cdot T$
delta values and their known mask are uploaded per flush.

### 4.4 Why small tiles

- 64 invocations is a multiple of both 32 (NVIDIA warp) and 64 (Apple
  SIMD group) and is far below the portable 256-invocation limit.
- A 64-sample tile means a single decision batch (a handful of drones or
  tensors) still fills one workgroup, and a large batch is split into
  predictable, small workgroups rather than one giant dispatch.
- Workgroup shared weight use is capped at 8 KiB, half of the portable
  16 KiB baseline.
- Per-flush batch caps (default 256 samples) keep input/output buffers in
  the kilobyte range for our models.

---

## 5. Queue, Scheduler and Pipelining

### 5.1 Job queue and batching

Callers enqueue typed jobs:

```ts
engine.inferMlp("PitchClass", [featuresA, featuresB]);
engine.inferSparse("assoc-weights", [activationA]);
engine.inferDeltaRules("delta-rules", [observationA]);
```

Each call returns a `Promise`. The scheduler's `pump` loop repeatedly:

1. checks that the queue is non-empty;
2. acquires a free pipeline slot (backpressure if all slots are in use);
3. groups compatible queued jobs by `(kind, modelId)` and packs their
   samples into one contiguous input buffer, up to `maxSamplesPerFlush`;
4. writes only the packed input bytes with `queue.writeBuffer`;
5. records all grouped dispatches in **one command encoder** (one compute
   pass, sequential `setPipeline`/`setBindGroup`/`dispatchWorkgroups`);
6. copies each output storage buffer into that slot's staging buffer(s)
   and calls `queue.submit([encoder.finish()])` once;
7. starts asynchronous readback (`mapAsync`) for the slot and immediately
   returns to step 1 so the next flush can run on the next slot.

Weights (MLP matrices, CSR arrays, rule tables) are uploaded once at
registration and never re-uploaded per flush.

### 5.2 Pipeline ring

Let the pipeline depth be $P$ (default $P=2$, configurable to $3$). The
engine owns $P$ independent **slots**. Slot $k$ holds reusable buffers:

- input buffer per registered model/kind (grown on demand);
- output buffer per registered model/kind;
- staging buffer per registered model/kind (`MAP_READ | COPY_DST`);
- bind groups referencing resident weights and the slot's buffers.

A slot is **busy** from `queue.submit` until its staging `mapAsync`
promises resolve and `unmap()` is called. At most $P$ flushes are in
flight. If all $P$ slots are busy, the pump waits on a slot-release
promise (backpressure) instead of allocating unbounded GPU memory.

Steady-state throughput is therefore bounded by the slowest stage:

$$
T_{\text{steady}} \approx \max\bigl(
T_{\text{upload+submit}},\,
T_{\text{gpu}},\,
T_{\text{readback}}
\bigr),
$$

rather than their sum. While the GPU executes slot $k$'s compute pass,
the CPU can prepare and submit slot $k+1$'s commands and resolve slot
$k-1$'s mapped results.

### 5.2a Fairness policy

A single FIFO queue lets a fast producer loop (for example, a high-rate
tensor emitter) run ahead of a slower one. The scheduler therefore uses
per-client queues with **weighted fair allocation**:

- Each job may carry `{ client, weight }`; jobs without a client share the
  `"default"` client, and weights are positive relative shares.
- For each flush, active clients are visited in a rotating round-robin
  order. Samples are allocated one at a time to the client with the
  smallest `allocated / weight` ratio, capped by its available queued
  samples; unused capacity is automatically redistributed to other
  clients.
- A starvation guard boosts any client whose oldest job has waited at
  least `maxStarvationFlushes` flushes (default 4) to at least one sample
  before weighted allocation.
- The rotating cursor guarantees that when the flush budget is smaller
  than the number of active clients, every client gets a turn on
  successive flushes.
- `fairness: "fifo"` retains the old global-arrival-order policy for
  comparison or callers that explicitly want it.

For equal weights, a fast and a slow client each receive a share of every
flush rather than the slow client waiting behind the fast client's whole
backlog. Grouping still merges chunks of the same `(kind, modelId)` into
one dispatch, so fairness does not sacrifice GPU batching.

### 5.3 Readback and backpressure

Only the requested output values are copied to staging buffers. The
staging buffer is mapped with `mapAsync(GPUMapMode.READ)`, sliced into a
typed array, then immediately `unmap()`ed so the slot can be reused.
Because the staging ring has $P$ slots, a readback in flight never blocks
the next submission. `drain()` waits for the queue to empty and all busy
slots to complete; browser callers can instead await individual job
promises.

### 5.4 CPU fallback

If no WebGPU device is available (Node tests, older browsers, device
loss), the same queue and job API run through deterministic CPU reference
implementations:

- MLP: the same double-precision tanh/softmax equations as
  `MlpClassifier`;
- sparse: direct CSR row-dot-product;
- delta rules: the same sigmoid threshold formula.

The fallback is selected automatically and is not a separate code path
for callers. A `device.lost` event marks the engine as CPU-only and
rejects/retries in-flight jobs through the CPU path.

---

## 6. Memory Budget

For the current perception MLP shapes (for example $I=8$, $H=10$,
$O=7$), one model's resident weights are

$$
4\,(IH + H + OH + O) = 4\,(80 + 10 + 70 + 7) = 668\ \text{bytes}.
$$

A batch of $B=256$ inputs is $4 \cdot 8 \cdot 256 = 8$ KiB, and the
output is $4 \cdot 7 \cdot 256 = 7$ KiB. Even with $P=3$ slots and four
models, the engine's buffers are well under 100 KiB — negligible even on
an M2 Air, and far below the 128 MiB portable storage-binding limit.

For a sparse matrix with $R$ rows and $\mathrm{nnz}$ nonzeros, the
resident bytes are $4(R+1) + 8\,\mathrm{nnz}$. A dense matrix of the same
shape would cost $4RC$; the CSR index map is strictly smaller when
$\mathrm{nnz} < RC/2$, and typically far smaller for associative maps.

We deliberately do **not** use textures, storage-buffer arrays of
unbounded size, or `f16` by default: storage buffers are portable across
vendors, our working sets are tiny, and `f32` keeps the CPU/GPU parity
simple. `shader-f16` can be an opt-in future optimisation once a parity
harness exists.

---

## 7. Implementation Surface and Verification

New modules live under `src/brain/gpu/`:

- `types.ts` — minimal structural WebGPU types and usage flags, avoiding
  collisions with the DOM lib and working in the Node build.
- `sparse.ts` — `SparseCsr` construction from dense data, CPU SpMV, and
  byte-size accounting.
- `wgsl.ts` — MLP (shared-weight and global-weight), CSR SpMV and
  delta-rule WGSL generators.
- `engine.ts` — job queue, scheduler, pipeline slots, batching, buffer
  reuse, readback ring, CPU fallback and stats.
- `index.ts` — public surface; `PretrainedBrain.attachGpu` /
  `probabilitiesAsync` register frozen `MlpClassifier` snapshots as
  resident GPU models and run asynchronous inference through the queue.

Headless tests cover:

- MLP CPU-fallback parity with `MlpClassifier` (same seeds/features);
- sparse CSR representation, SpMV parity against dense multiplication,
  and compression ratio;
- delta-rule activation parity with `DeltaRuleTensor`;
- queue coalescing and batching (one dispatch for multiple queued jobs of
  the same model);
- pipeline depth/backpressure (at most $P$ in-flight slots, slot reuse,
  readback ring rotation);
- one command encoder per flush and multiple dispatches per encoder;
- weight residency (weights uploaded once, not per flush);
- CPU fallback when no device is provided;
- WGSL generation assertions (workgroup size 64, shared weight tile,
  CSR row loop, delta sigmoid, batch bounds guards).

The real browser GPU path is attached to the existing `GpuDevice` created
by the renderer (`imperfect-graphics`), preserving the one-device
principle. Frozen goldens remain on the CPU; GPU results are compared
within `f32` tolerance in the browser, and no GPU result changes a
deterministic headless test.

---

## 8. References

- W3C WebGPU Specification: <https://www.w3.org/TR/webgpu/>
- MDN `GPUSupportedLimits`: <https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits>
- Chrome for Developers, “Running parallel computations on the GPU”:
  <https://developer.chrome.com/docs/modern-web-guidance/guides/performance/data-parallel-computation>
- Learn WebGPU, “Measuring and improving performance”:
  <https://learnwebgpu.dev/performance/>
- WebKit `HardwareCapabilities.mm` (Apple Metal WebGPU limits):
  <https://github.com/WebKit/WebKit/blob/main/Source/WebGPU/WebGPU/HardwareCapabilities.mm>
- luma.gl, “GPU sparse matrices” (COO construction, CSR execution):
  <https://luma.gl/docs/packages/graph/gpu-primitives/gpu-sparse-matrix>
- UniSparse, “An Intermediate Language for General Sparse Format
  Customization” (index maps): <https://dl.acm.org/doi/full/10.1145/3649816>
- ADR-007 (`docs/adr/ADR-007-cpu-tensor-compute.md`) — CPU-first tensor
  compute and parity law.
