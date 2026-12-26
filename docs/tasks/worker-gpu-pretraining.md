# worker-gpu-pretraining

## Goal

Pre-training must use the machine: a fixed pool of 4 Web Workers (the M2's
four performance cores), tensor operations queued into a single GPU
schedule, and the GA applied mix-and-match — after a randomly drawn amount
of samples, not at fixed intervals. The boot table shows tensors and
flight lessons with real numbers, never "Student 1" rows. Done keeps the
k-best students in flight, still learning (already built in
`genetic-student-pretraining`).

Hard constraint (user, 2026-12-25): OFFLINE weights training is NOT
touched — it stays classic backpropagation, weights as they are now.

## What landed

1. **`src/app/pretrain-worker.ts`** — the worker entry. Owns a headless
   `FlightSchool`, a slice of the student pool, and ONE
   `GpuTensorEngine` (its single queued tensor-op schedule). Flies its
   students on `ShadowFlight`s — the twin instructor beside, so every
   decision window runs the error wave (backprop) AND the per-observation
   Hebbian credit / anti-Hebbian cancel. Reports per-student per-lesson
   sample counts (total + current class), per-tensor fire counts, and
   its GPU schedule's stats. Messages: init / class / setStudents /
   requestSnapshots / stop.
2. **`src/app/pretrain-orchestrator.ts`** — the main-thread side: spawns
   the fixed 4-worker pool, splits the 10 students across it, dispatches
   classes with a FRESH RANDOM sample budget per class (2000–6000 ticks
   per student — the GA's mix-and-match trigger), breeds between classes
   (top-k elites survive; the N−k rest are rebred: uniform crossover of
   two elite parents + mutation, shipped back to the owning workers
   only), aggregates the table numbers, and freezes the k-best on Done.
   `workerFactory` injectable for Node tests.
3. **`src/app/main.ts`** — the boot dialog runs the orchestrator; the
   table has two groups: TENSORS (8 rows: memory updates (fires) through
   each tensor, per class and total) and FLIGHT LESSONS (per lesson:
   total samples, samples in the current class, iterations done). No
   student rows. After Done the workers are terminated and the k-best
   policies land in the classroom, still learning in flight.
4. **GPU kernel** — `src/brain/gpu`: new memory-gather job kind
   (`registerMemory` / `updateMemory` / `inferMemory`), `memoryWgsl`
   kernel (gather-sum over resident cell weights with a sentinel-padded
   fixed gather window), exact CPU-fallback reference, registered via
   the same queued single-schedule pipeline as MLP/sparse/delta jobs.
5. **`PulseNeuron.fires`** counter + `ServoPolicy.tensorFireCounts()` —
   the table's tensor rows show REAL memory updates.

## The honest GPU caveat

The students' 8 tensor memories are SPARSE maps whose key spaces reach
~10⁹ cells (the sensor keys carry raw gauge bins) — they cannot live as
dense resident GPU buffers, and their recall is a max over weighted
±1-neighbour exacts (not a plain sum), so the current gather-sum kernel
cannot serve their scoring yet. The kernel, the schedule and the worker
plumbing are in place and parity-tested at engine level; what remains is
a sparse-slot representation (key→slot map maintained CPU-side from the
PulseNeuron dirty sets) plus a max-variant kernel, and a score oracle
seam in `TensorNetwork`. Until then the workers' GPU schedules run the
deterministic CPU fallback (exact parity), and the boot label reports
the backends honestly.

## Verification

- `npm run build:node`, `npm run build:web` clean; the worker compiles
  to `build-web/src/app/pretrain-worker.js`.
- New `test/pretrain-orchestrator.test.ts` (13 checks): pool split,
  class dispatch + budget draw range, one class = one iteration,
  fitness bookkeeping (rebred half resets), GA rebreds exactly N−k,
  k-best ranking, per-lesson totals summed across the pool, tensor fire
  and GPU backend aggregation. Fully synchronous (no top-level await —
  a suspended TLA module starves behind the harness's process.exit).
- Full suite green except the documented pre-existing
  brain-control-chart takeoff-cap failure.
