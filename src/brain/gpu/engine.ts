/**
 * Queued, pipelined GPU tensor inference engine.
 *
 * Callers enqueue inference jobs (dense MLP, sparse CSR SpMV, delta-rule
 * bank). The scheduler groups compatible jobs into small batches, keeps
 * model weights resident on the GPU, records all dispatches of a flush in
 * ONE command encoder, and rotates a ring of pipeline slots so upload,
 * GPU compute and staging readback overlap. Per-client weighted fair
 * scheduling (plus a starvation guard) keeps fast producer loops from
 * monopolising the queue. When WebGPU is absent or the device is lost,
 * the same queue runs the deterministic CPU reference.
 */
import {
  BUF, MAP_READ, STAGE_COMPUTE,
  type WgpuBindGroupLayoutEntryLike, type WgpuBindGroupLayoutLike,
  type WgpuBindGroupLike, type WgpuBufferLike,
  type WgpuCommandBufferLike, type WgpuComputePipelineLike,
  type WgpuDeviceLike, type WgpuPipelineLayoutLike,
} from "./types.js";
import {
  sparseMatVecCpu, type SparseCsr,
} from "./sparse.js";
import {
  GPU_WORKGROUP_SIZE, MAX_SHARED_WEIGHT_FLOATS,
  deltaRuleWgsl, mlpWgsl, sparseWgsl, memoryWgsl,
} from "./wgsl.js";

import {
  MAX_GPU_BUDGET_ITERATIONS, MAX_GPU_DRAIN_WAIT_STEPS,
  MAX_GPU_PUMP_ITERATIONS, MAX_GPU_TAKE_ITERATIONS,
} from "../../core/loop-limits.js";

export interface GpuMlpModel {
  readonly id: string;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly w1: Float64Array;  // row-major [hidden][input]
  readonly b1: Float64Array;
  readonly w2: Float64Array;  // row-major [output][hidden]
  readonly b2: Float64Array;
}

export interface MlpSnapshotLike {
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly w1: readonly (readonly number[])[];
  readonly b1: readonly number[];
  readonly w2: readonly (readonly number[])[];
  readonly b2: readonly number[];
}

export function mlpModelFromSnapshot(id: string,
                                    snapshot: MlpSnapshotLike): GpuMlpModel {
  const w1 = new Float64Array(snapshot.inputSize * snapshot.hiddenSize);
  for (let h = 0; h < snapshot.hiddenSize; h++) {
    for (let i = 0; i < snapshot.inputSize; i++) {
      w1[h * snapshot.inputSize + i] = snapshot.w1[h][i] ?? 0.0;
    }
  }
  const w2 = new Float64Array(snapshot.outputSize * snapshot.hiddenSize);
  for (let o = 0; o < snapshot.outputSize; o++) {
    for (let h = 0; h < snapshot.hiddenSize; h++) {
      w2[o * snapshot.hiddenSize + h] = snapshot.w2[o][h] ?? 0.0;
    }
  }
  return {
    id,
    inputSize: snapshot.inputSize,
    hiddenSize: snapshot.hiddenSize,
    outputSize: snapshot.outputSize,
    w1, b1: Float64Array.from(snapshot.b1),
    w2, b2: Float64Array.from(snapshot.b2),
  };
}

export interface GpuDeltaRule {
  readonly termIndex: number;
  readonly threshold: number;
  readonly softness?: number;
}

export interface GpuDeltaRuleBank {
  readonly id: string;
  readonly terms: number;
  readonly rules: readonly GpuDeltaRule[];
}

export type GpuFairnessPolicy = "fifo" | "weighted-fair";

/** The largest gather (cell-index list) one memory sample may carry.
 *  Longer lists are rejected — the servo's option sweep (61 exact
 *  cells) plus the four sensors' fuzzy class sweeps (~24 classes x 3
 *  neighbour cells each) fit well inside this. */
export const MAX_MEMORY_GATHER = 512;

interface RegisteredMemory {
  /** The resident cell weights, plus ONE trailing sentinel zero cell
   *  (gathers pad to gatherCap with the sentinel's index). */
  values: Float32Array;
  weightBuffer: WgpuBufferLike | null;
}

export interface GpuTensorEngineOptions {
  readonly device?: WgpuDeviceLike | null;
  /** Number of pipeline slots (in-flight flushes). Default 2, max 3 useful. */
  readonly pipelineDepth?: number;
  /** Maximum samples packed into one flush. Default 256. */
  readonly maxSamplesPerFlush?: number;
  /** Queue scheduling policy. Default "weighted-fair": every active client
   *  gets a weighted share of each flush (and a starvation guard), so a
   *  fast producer loop cannot monopolise the queue. */
  readonly fairness?: GpuFairnessPolicy;
  /** A waiting client is boosted to at least one sample per flush after
   *  this many skipped flushes. Default 4. */
  readonly maxStarvationFlushes?: number;
}

export interface GpuJobOptions {
  /** Fair-queue client/source id. Default "default". */
  readonly client?: string;
  /** Positive relative weight for the client (default 1). */
  readonly weight?: number;
}

export interface GpuTensorStats {
  readonly jobsEnqueued: number;
  readonly jobsCompleted: number;
  readonly flushes: number;
  readonly dispatches: number;
  readonly samples: number;
  readonly bytesUploaded: number;
  readonly bytesReadback: number;
  readonly maxInFlight: number;
  readonly bufferAllocations: number;
  readonly bufferReuses: number;
  readonly fallbacks: number;
}

type JobKind = "mlp" | "sparse" | "deltaRules" | "memory";

interface Job {
  readonly kind: JobKind;
  readonly modelId: string;
  readonly client: string;
  readonly sequence: number;
  readonly enqueuedFlush: number;
  readonly totalSamples: number;
  readonly inputs?: readonly (readonly number[])[];
  readonly observations?: readonly (readonly (number | null)[])[];
  readonly results: (Float32Array | undefined)[];
  readonly resolve: (results: Float32Array[]) => void;
  readonly reject: (error: unknown) => void;
  cursor: number;
  completedSamples: number;
}

interface Chunk {
  readonly job: Job;
  readonly start: number;
  readonly count: number;
  readonly groupOffset: number;
}

interface BatchGroup {
  readonly kind: JobKind;
  readonly modelId: string;
  samples: number;
  readonly chunks: Chunk[];
}

interface RegisteredMlp {
  readonly model: GpuMlpModel;
  pipeline: WgpuComputePipelineLike | null;
  layout: WgpuBindGroupLayoutLike | null;
  weightBuffers: {
    w1: WgpuBufferLike; b1: WgpuBufferLike;
    w2: WgpuBufferLike; b2: WgpuBufferLike;
  } | null;
  readonly sharedWeights: boolean;
}

interface RegisteredSparse {
  readonly matrix: SparseCsr;
  weightBuffers: {
    rowPtrs: WgpuBufferLike; colIndices: WgpuBufferLike;
    values: WgpuBufferLike;
  } | null;
}

interface RegisteredDelta {
  readonly bank: GpuDeltaRuleBank;
  readonly thresholds: Float32Array;
  readonly softness: Float32Array;
  readonly ruleTerm: Uint32Array;
  weightBuffers: {
    ruleTerm: WgpuBufferLike; thresholds: WgpuBufferLike;
    softness: WgpuBufferLike;
  } | null;
}

interface SlotResource {
  readonly capacity: number;
  readonly input: WgpuBufferLike;
  readonly aux: WgpuBufferLike | null;
  readonly output: WgpuBufferLike;
  readonly staging: WgpuBufferLike;
  readonly params: WgpuBufferLike;
  readonly bindGroup: WgpuBindGroupLike;
}

interface PipelineSlot {
  readonly index: number;
  busy: boolean;
  readonly resources: Map<string, SlotResource>;
}

interface Readback {
  readonly group: BatchGroup;
  readonly resource: SlotResource;
  readonly outputFloats: number;
  readonly bytes: number;
}

function align16(bytes: number): number {
  return Math.max(16, Math.ceil(bytes / 16) * 16);
}

function sigmoid(value: number): number {
  if (value >= 0.0) {
    return 1.0 / (1.0 + Math.exp(-value));
  }
  const exp = Math.exp(value);
  return exp / (1.0 + exp);
}

function mlpCpu(model: GpuMlpModel, input: readonly number[]): Float32Array {
  const hidden = new Array<number>(model.hiddenSize);
  for (let h = 0; h < model.hiddenSize; h++) {
    let sum = model.b1[h];
    for (let i = 0; i < model.inputSize; i++) {
      sum += model.w1[h * model.inputSize + i] * input[i];
    }
    hidden[h] = Math.tanh(sum);
  }
  const logits = new Array<number>(model.outputSize);
  let maxLogit = -Infinity;
  for (let o = 0; o < model.outputSize; o++) {
    let sum = model.b2[o];
    for (let h = 0; h < model.hiddenSize; h++) {
      sum += model.w2[o * model.hiddenSize + h] * hidden[h];
    }
    logits[o] = sum;
    if (sum > maxLogit) {
      maxLogit = sum;
    }
  }
  let total = 0.0;
  const exps = new Array<number>(model.outputSize);
  for (let o = 0; o < model.outputSize; o++) {
    exps[o] = Math.exp(logits[o] - maxLogit);
    total += exps[o];
  }
  const output = new Float32Array(model.outputSize);
  for (let o = 0; o < model.outputSize; o++) {
    output[o] = exps[o] / total;
  }
  return output;
}

/** THE MEMORY GATHER'S CPU REFERENCE — exactly what the WGSL kernel
 *  computes: the sum of the resident cell weights at the gather's
 *  indices (the caller packs the fuzzy ±1-neighbour weighting into
 *  the index list itself, so the kernel stays a pure gather). */
function memoryCpu(values: Float32Array,
                   gather: readonly number[]): Float32Array {
  let sum = 0.0;
  for (const index of gather) {
    sum += values[index] ?? 0.0;
  }
  return Float32Array.of(sum);
}

function deltaRulesCpu(bank: GpuDeltaRuleBank,
                       observation: readonly (number | null)[]): Float32Array {
  const output = new Float32Array(bank.rules.length);
  for (let r = 0; r < bank.rules.length; r++) {
    const rule = bank.rules[r];
    const delta = observation[rule.termIndex];
    if (delta === null || delta === undefined || !Number.isFinite(delta)) {
      output[r] = 0.0;
      continue;
    }
    const softness = rule.softness ?? 0.05;
    output[r] = sigmoid((delta - rule.threshold) / softness);
  }
  return output;
}

function mlpLayoutEntries(): readonly WgpuBindGroupLayoutEntryLike[] {
  return [
    { binding: 0, visibility: STAGE_COMPUTE,
      buffer: { type: "uniform" } },
    { binding: 1, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 2, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 3, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 4, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 5, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 6, visibility: STAGE_COMPUTE,
      buffer: { type: "storage" } },
  ];
}

function sparseLayoutEntries(): readonly WgpuBindGroupLayoutEntryLike[] {
  return [
    { binding: 0, visibility: STAGE_COMPUTE,
      buffer: { type: "uniform" } },
    { binding: 1, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 2, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 3, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 4, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 5, visibility: STAGE_COMPUTE,
      buffer: { type: "storage" } },
  ];
}

function memoryLayoutEntries(): readonly WgpuBindGroupLayoutEntryLike[] {
  return [
    { binding: 0, visibility: STAGE_COMPUTE,
      buffer: { type: "uniform" } },
    { binding: 1, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 2, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 3, visibility: STAGE_COMPUTE,
      buffer: { type: "storage" } },
  ];
}

function deltaLayoutEntries(): readonly WgpuBindGroupLayoutEntryLike[] {
  return [
    { binding: 0, visibility: STAGE_COMPUTE,
      buffer: { type: "uniform" } },
    { binding: 1, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 2, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 3, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 4, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 5, visibility: STAGE_COMPUTE,
      buffer: { type: "read-only-storage" } },
    { binding: 6, visibility: STAGE_COMPUTE,
      buffer: { type: "storage" } },
  ];
}

export class GpuTensorEngine {
  private readonly device: WgpuDeviceLike | null;
  private gpuAvailable: boolean;
  private readonly pipelineDepth: number;
  private readonly maxSamplesPerFlush: number;
  private readonly fairness: GpuFairnessPolicy;
  private readonly maxStarvationFlushes: number;
  private readonly mlps = new Map<string, RegisteredMlp>();
  private readonly sparse = new Map<string, RegisteredSparse>();
  private readonly deltas = new Map<string, RegisteredDelta>();
  private readonly memories = new Map<string, RegisteredMemory>();
  private sparsePipeline: WgpuComputePipelineLike | null = null;
  private sparseLayout: WgpuBindGroupLayoutLike | null = null;
  private memoryPipeline: WgpuComputePipelineLike | null = null;
  private memoryLayout: WgpuBindGroupLayoutLike | null = null;  private deltaPipeline: WgpuComputePipelineLike | null = null;
  private deltaLayout: WgpuBindGroupLayoutLike | null = null;
  private readonly slots: PipelineSlot[] = [];
  private readonly clientQueues = new Map<string, Job[]>();
  private readonly clientOrder: string[] = [];
  private readonly clientWeights = new Map<string, number>();
  private readonly pumpWaiters: Array<() => void> = [];
  private readonly idleWaiters: Array<() => void> = [];
  private readonly slotWaiters: Array<(slot: PipelineSlot) => void> = [];
  private pumping = false;
  private pumpScheduled = false;
  private inFlight = 0;
  private queuedJobs = 0;
  private sequence = 0;
  private flushCounter = 0;
  private fairCursor = 0;
  private readonly counters = {
    jobsEnqueued: 0, jobsCompleted: 0, flushes: 0, dispatches: 0,
    samples: 0, bytesUploaded: 0, bytesReadback: 0, maxInFlight: 0,
    bufferAllocations: 0, bufferReuses: 0, fallbacks: 0,
  };

  constructor(options: GpuTensorEngineOptions = {}) {
    this.device = options.device ?? null;
    this.gpuAvailable = this.device !== null;
    this.pipelineDepth = Math.max(1, Math.min(4,
      Math.floor(options.pipelineDepth ?? 2)));
    this.maxSamplesPerFlush = Math.max(1,
      Math.floor(options.maxSamplesPerFlush ?? 256));
    this.fairness = options.fairness ?? "weighted-fair";
    this.maxStarvationFlushes = Math.max(0,
      Math.floor(options.maxStarvationFlushes ?? 4));
    if (this.device !== null) {
      for (let index = 0; index < this.pipelineDepth; index++) {
        this.slots.push({ index, busy: false, resources: new Map() });
      }
      void this.device.lost?.then(() => {
        this.gpuAvailable = false;
      });
    }
  }

  /** Active execution backend. */
  get backend(): "webgpu" | "cpu" {
    return this.device !== null && this.gpuAvailable ? "webgpu" : "cpu";
  }

  get stats(): GpuTensorStats {
    return { ...this.counters };
  }

  /** Force the CPU path (device-loss / explicit opt-out). */
  disableGpu(): void {
    this.gpuAvailable = false;
  }

  registerMlp(model: GpuMlpModel): void {
    const totalWeights = model.inputSize * model.hiddenSize
      + model.hiddenSize + model.outputSize * model.hiddenSize
      + model.outputSize;
    const sharedWeights = totalWeights <= MAX_SHARED_WEIGHT_FLOATS;
    const existing = this.mlps.get(model.id);
    if (existing !== undefined && existing.weightBuffers !== null) {
      existing.weightBuffers.w1.destroy();
      existing.weightBuffers.b1.destroy();
      existing.weightBuffers.w2.destroy();
      existing.weightBuffers.b2.destroy();
    }
    const registered: RegisteredMlp = {
      model, pipeline: null, layout: null, weightBuffers: null,
      sharedWeights,
    };
    if (this.device !== null && this.gpuAvailable) {
      const device = this.device;
      const module = device.createShaderModule({
        code: mlpWgsl(model.inputSize, model.hiddenSize,
          model.outputSize, sharedWeights),
      });
      const layout = device.createBindGroupLayout({
        entries: mlpLayoutEntries(),
      });
      const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [layout],
      });
      registered.pipeline = device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module, entryPoint: "main" },
      });
      registered.layout = layout;
      registered.weightBuffers = {
        w1: this.upload(Float32Array.from(model.w1), BUF.STORAGE | BUF.COPY_DST),
        b1: this.upload(Float32Array.from(model.b1), BUF.STORAGE | BUF.COPY_DST),
        w2: this.upload(Float32Array.from(model.w2), BUF.STORAGE | BUF.COPY_DST),
        b2: this.upload(Float32Array.from(model.b2), BUF.STORAGE | BUF.COPY_DST),
      };
    }
    this.mlps.set(model.id, registered);
    this.invalidateSlotKey("mlp", model.id);
  }

  registerSparse(id: string, matrix: SparseCsr): void {
    const existing = this.sparse.get(id);
    if (existing !== undefined && existing.weightBuffers !== null) {
      existing.weightBuffers.rowPtrs.destroy();
      existing.weightBuffers.colIndices.destroy();
      existing.weightBuffers.values.destroy();
    }
    const registered: RegisteredSparse = { matrix, weightBuffers: null };
    if (this.device !== null && this.gpuAvailable) {
      this.ensureSparsePipeline();
      registered.weightBuffers = {
        rowPtrs: this.upload(matrix.rowPtrs,
          BUF.STORAGE | BUF.COPY_DST),
        colIndices: this.upload(matrix.colIndices,
          BUF.STORAGE | BUF.COPY_DST),
        values: this.upload(matrix.values,
          BUF.STORAGE | BUF.COPY_DST),
      };
    }
    this.sparse.set(id, registered);
    this.invalidateSlotKey("sparse", id);
  }

  /** Register a MEMORY BANK — the students' sparse cell weights as one
   *  resident buffer. The registered copy gets one trailing sentinel
   *  zero cell: gathers pad to the gather capacity with its index, so
   *  the kernel reads a fixed window per sample. Re-registering
   *  replaces the bank (the learning loop calls `updateMemory`
   *  instead when only the weights moved). */
  registerMemory(id: string, values: Float32Array): void {
    this.replaceMemory(id, values);
  }

  /** Re-upload a memory bank's weights (after a learning burst) — the
   *  gather structure is unchanged, only the values move. */
  updateMemory(id: string, values: Float32Array): void {
    const registered = this.memories.get(id);
    if (registered === undefined) {
      throw new Error(`gpu-tensor: unknown memory ${id}`);
    }
    if (values.length + 1 !== registered.values.length) {
      // The cell count moved (new keys grew the memory): re-register.
      this.replaceMemory(id, values);
      return;
    }
    registered.values.set(values);
    if (registered.weightBuffer !== null && this.device !== null) {
      this.device.queue.writeBuffer(registered.weightBuffer, 0,
        registered.values);
      this.counters.bytesUploaded += registered.values.byteLength;
    }
  }

  /** Replace (or create) a memory bank's resident buffer. */
  private replaceMemory(id: string, values: Float32Array): void {
    const existing = this.memories.get(id);
    if (existing !== undefined && existing.weightBuffer !== null) {
      existing.weightBuffer.destroy();
    }
    const padded = new Float32Array(values.length + 1);
    padded.set(values);
    const registered: RegisteredMemory = { values: padded,
      weightBuffer: null };
    if (this.device !== null && this.gpuAvailable) {
      this.ensureMemoryPipeline();
      registered.weightBuffer = this.upload(padded,
        BUF.STORAGE | BUF.COPY_DST);
    }
    this.memories.set(id, registered);
    this.invalidateSlotKey("memory", id);
  }

  /** THE QUEUED GATHERS: each sample is one gather — a list of cell
   *  indices into the bank's weights — and its result is the summed
   *  weight at those cells (the caller packs any weighting INTO the
   *  indices by repeating them, and the fuzzy ±1 neighbours by
   *  listing them). Batched across samples, flushed through ONE
   *  command encoder like every other job kind. */
  inferMemory(id: string,
              gathers: readonly (readonly number[])[],
              options: GpuJobOptions = {}): Promise<Float32Array[]> {
    const registered = this.memories.get(id);
    if (registered === undefined) {
      return Promise.reject(new Error(`gpu-tensor: unknown memory ${id}`));
    }
    const limit = registered.values.length - 1;
    for (const gather of gathers) {
      if (gather.length > MAX_MEMORY_GATHER) {
        return Promise.reject(new Error(
          `gpu-tensor: memory ${id} gather of ${gather.length} indices `
          + `exceeds ${MAX_MEMORY_GATHER}`));
      }
      for (const index of gather) {
        if (!Number.isSafeInteger(index) || index < 0 || index >= limit) {
          return Promise.reject(new Error(
            `gpu-tensor: memory ${id} gather index ${index} out of range`));
        }
      }
    }
    return this.enqueue("memory", id, gathers, undefined, options);
  }

  registerDeltaRules(bank: GpuDeltaRuleBank): void {
    const thresholds = new Float32Array(bank.rules.length);
    const softness = new Float32Array(bank.rules.length);
    const ruleTerm = new Uint32Array(bank.rules.length);
    for (let index = 0; index < bank.rules.length; index++) {
      const rule = bank.rules[index];
      if (!Number.isSafeInteger(rule.termIndex)
          || rule.termIndex < 0 || rule.termIndex >= bank.terms) {
        throw new Error(`gpu-tensor: bad rule term index ${rule.termIndex}`);
      }
      thresholds[index] = rule.threshold;
      softness[index] = rule.softness ?? 0.05;
      ruleTerm[index] = rule.termIndex;
    }
    const existing = this.deltas.get(bank.id);
    if (existing !== undefined && existing.weightBuffers !== null) {
      existing.weightBuffers.ruleTerm.destroy();
      existing.weightBuffers.thresholds.destroy();
      existing.weightBuffers.softness.destroy();
    }
    const registered: RegisteredDelta = {
      bank, thresholds, softness, ruleTerm, weightBuffers: null,
    };
    if (this.device !== null && this.gpuAvailable) {
      this.ensureDeltaPipeline();
      registered.weightBuffers = {
        ruleTerm: this.upload(ruleTerm, BUF.STORAGE | BUF.COPY_DST),
        thresholds: this.upload(thresholds, BUF.STORAGE | BUF.COPY_DST),
        softness: this.upload(softness, BUF.STORAGE | BUF.COPY_DST),
      };
    }
    this.deltas.set(bank.id, registered);
    this.invalidateSlotKey("deltaRules", bank.id);
  }

  inferMlp(modelId: string,
           inputs: readonly (readonly number[])[],
           options: GpuJobOptions = {}): Promise<Float32Array[]> {
    const registered = this.mlps.get(modelId);
    if (registered === undefined) {
      return Promise.reject(new Error(`gpu-tensor: unknown MLP ${modelId}`));
    }
    for (const input of inputs) {
      if (input.length !== registered.model.inputSize) {
        return Promise.reject(new Error(
          `gpu-tensor: MLP ${modelId} expects ${registered.model.inputSize} `
          + `inputs, got ${input.length}`));
      }
    }
    return this.enqueue("mlp", modelId, inputs, undefined, options);
  }

  inferSparse(id: string,
              vectors: readonly (readonly number[])[],
              options: GpuJobOptions = {}): Promise<Float32Array[]> {
    const registered = this.sparse.get(id);
    if (registered === undefined) {
      return Promise.reject(new Error(`gpu-tensor: unknown sparse ${id}`));
    }
    for (const vector of vectors) {
      if (vector.length !== registered.matrix.cols) {
        return Promise.reject(new Error(
          `gpu-tensor: sparse ${id} expects ${registered.matrix.cols} `
          + `columns, got ${vector.length}`));
      }
    }
    return this.enqueue("sparse", id, vectors, undefined, options);
  }

  inferDeltaRules(id: string,
                  observations: readonly (readonly (number | null)[])[],
                  options: GpuJobOptions = {}):
    Promise<Float32Array[]> {
    const registered = this.deltas.get(id);
    if (registered === undefined) {
      return Promise.reject(new Error(`gpu-tensor: unknown delta bank ${id}`));
    }
    for (const observation of observations) {
      if (observation.length !== registered.bank.terms) {
        return Promise.reject(new Error(
          `gpu-tensor: delta bank ${id} expects ${registered.bank.terms} `
          + `terms, got ${observation.length}`));
      }
    }
    return this.enqueue("deltaRules", id, undefined, observations, options);
  }

  /** Wait until every queued job has been submitted and every in-flight
   *  flush has completed its readback. */
  async drain(): Promise<void> {
    this.schedulePump();
    for (let guard = 0;
         guard < MAX_GPU_DRAIN_WAIT_STEPS
           && (this.hasQueued() || this.pumping);
         guard++) {
      await new Promise<void>((resolve) => {
        this.pumpWaiters.push(resolve);
      });
    }
    for (let guard = 0;
         guard < MAX_GPU_DRAIN_WAIT_STEPS && this.inFlight > 0; guard++) {
      await new Promise<void>((resolve) => {
        this.idleWaiters.push(resolve);
      });
    }
  }

  private enqueue(kind: JobKind, modelId: string,
                  inputs: readonly (readonly number[])[] | undefined,
                  observations: readonly (readonly (number | null)[])[] | undefined,
                  options: GpuJobOptions = {}): Promise<Float32Array[]> {
    const total = inputs?.length ?? observations?.length ?? 0;
    return new Promise<Float32Array[]>((resolve, reject) => {
      if (total === 0) {
        resolve([]);
        return;
      }
      const client = options.client ?? "default";
      if (client.length === 0) {
        reject(new Error("gpu-tensor: client id must be non-empty"));
        return;
      }
      if (options.weight !== undefined
          && (!Number.isFinite(options.weight) || options.weight <= 0)) {
        reject(new Error("gpu-tensor: client weight must be positive"));
        return;
      }
      if (options.weight !== undefined) {
        this.clientWeights.set(client, options.weight);
      }
      let queue = this.clientQueues.get(client);
      if (queue === undefined) {
        queue = [];
        this.clientQueues.set(client, queue);
        this.clientOrder.push(client);
      }
      if (!this.clientWeights.has(client)) {
        this.clientWeights.set(client, 1.0);
      }
      const job: Job = {
        kind, modelId, client, sequence: this.sequence,
        enqueuedFlush: this.flushCounter,
        totalSamples: total, inputs, observations,
        results: new Array<Float32Array | undefined>(total),
        resolve, reject, cursor: 0, completedSamples: 0,
      };
      this.sequence += 1;
      queue.push(job);
      this.queuedJobs += 1;
      this.counters.jobsEnqueued += 1;
      this.schedulePump();
    });
  }

  private hasQueued(): boolean {
    return this.queuedJobs > 0;
  }

  private schedulePump(): void {
    if (this.pumping || this.pumpScheduled) {
      return;
    }
    this.pumpScheduled = true;
    Promise.resolve().then(() => {
      this.pumpScheduled = false;
      void this.pump();
    });
  }

  private async pump(): Promise<void> {
    if (this.pumping) {
      return;
    }
    this.pumping = true;
    try {
      for (let guard = 0;
           guard < MAX_GPU_PUMP_ITERATIONS && this.hasQueued(); guard++) {
        if (this.backend === "webgpu") {
          const slot = await this.acquireSlot();
          if (!this.hasQueued()) {
            this.releaseSlot(slot);
            break;
          }
          if (this.backend !== "webgpu") {
            this.releaseSlot(slot);
            const groups = this.takeBatch();
            if (groups.length > 0) {
              this.submitCpuBatch(groups);
            }
            continue;
          }
          const groups = this.takeBatch();
          if (groups.length === 0) {
            this.releaseSlot(slot);
            continue;
          }
          this.submitGpuBatch(slot, groups);
        } else {
          const groups = this.takeBatch();
          if (groups.length === 0) {
            break;
          }
          this.submitCpuBatch(groups);
        }
      }
    } catch (error) {
      for (const queue of this.clientQueues.values()) {
        for (const job of queue.splice(0)) {
          job.reject(error);
        }
      }
      this.queuedJobs = 0;
    } finally {
      this.pumping = false;
      const waiters = this.pumpWaiters.splice(0);
      for (const resolve of waiters) {
        resolve();
      }
      if (this.hasQueued()) {
        this.schedulePump();
      }
      if (!this.hasQueued() && this.inFlight === 0) {
        this.notifyIdle();
      }
    }
  }

  private takeBatch(): BatchGroup[] {
    if (this.fairness === "fifo") {
      return this.takeBatchFifo();
    }
    const groups = new Map<string, BatchGroup>();
    const active = this.rotatedActiveClients();
    if (active.length === 0) {
      this.flushCounter += 1;
      return [];
    }
    const available = new Map<string, number>();
    for (const client of active) {
      available.set(client, this.availableSamples(client));
    }
    const alloc = new Map<string, number>();
    for (const client of active) {
      alloc.set(client, 0);
    }
    let budget = this.maxSamplesPerFlush;

    // Starvation guard: a client whose oldest job has waited at least
    // maxStarvationFlushes flushes gets one sample before weighted shares.
    const starved = active.filter((client) => {
      const oldest = this.clientQueues.get(client)?.[0];
      return oldest !== undefined
        && this.flushCounter - oldest.enqueuedFlush
          >= this.maxStarvationFlushes;
    });
    for (const client of starved) {
      if (budget <= 0) {
        break;
      }
      if ((available.get(client) ?? 0) > 0) {
        alloc.set(client, 1);
        budget -= 1;
      }
    }

    // Weighted fair allocation: one sample at a time to the client with
    // the smallest allocated/weight ratio (tie-break rotated order).
    const orderIndex = new Map<string, number>();
    active.forEach((client, index) => orderIndex.set(client, index));
    for (let guard = 0;
         guard < MAX_GPU_BUDGET_ITERATIONS && budget > 0; guard++) {
      let best: string | null = null;
      let bestRatio = Infinity;
      let bestIndex = Infinity;
      for (const client of active) {
        const used = alloc.get(client) ?? 0;
        if (used >= (available.get(client) ?? 0)) {
          continue;
        }
        const weight = this.clientWeights.get(client) ?? 1.0;
        const ratio = used / weight;
        const index = orderIndex.get(client) ?? 0;
        if (ratio < bestRatio - 1e-12
            || (Math.abs(ratio - bestRatio) <= 1e-12
              && index < bestIndex)) {
          best = client;
          bestRatio = ratio;
          bestIndex = index;
        }
      }
      if (best === null) {
        break;
      }
      alloc.set(best, (alloc.get(best) ?? 0) + 1);
      budget -= 1;
    }

    for (const client of active) {
      const take = alloc.get(client) ?? 0;
      if (take > 0) {
        this.takeFromClient(client, take, groups);
      }
    }
    if (active.length > 0) {
      const firstIndex = this.clientOrder.indexOf(active[0]);
      if (firstIndex >= 0) {
        this.fairCursor = (firstIndex + 1)
          % Math.max(1, this.clientOrder.length);
      }
    }
    this.flushCounter += 1;
    return [...groups.values()];
  }

  private takeBatchFifo(): BatchGroup[] {
    const groups = new Map<string, BatchGroup>();
    const jobs: Job[] = [];
    for (const queue of this.clientQueues.values()) {
      for (const job of queue) {
        jobs.push(job);
      }
    }
    jobs.sort((a, b) => a.sequence - b.sequence);
    let budget = this.maxSamplesPerFlush;
    for (const job of jobs) {
      if (budget <= 0) {
        break;
      }
      const available = job.totalSamples - job.cursor;
      if (available <= 0) {
        continue;
      }
      const take = Math.min(available, budget);
      this.appendChunk(groups, job, job.cursor, take);
      budget -= take;
    }
    this.flushCounter += 1;
    return [...groups.values()];
  }

  private rotatedActiveClients(): string[] {
    if (this.clientOrder.length === 0) {
      return [];
    }
    const start = ((this.fairCursor % this.clientOrder.length)
      + this.clientOrder.length) % this.clientOrder.length;
    const rotated: string[] = [];
    for (let offset = 0; offset < this.clientOrder.length; offset++) {
      const client = this.clientOrder[
        (start + offset) % this.clientOrder.length];
      const queue = this.clientQueues.get(client);
      if (queue !== undefined && queue.length > 0) {
        rotated.push(client);
      }
    }
    return rotated;
  }

  private availableSamples(client: string): number {
    const queue = this.clientQueues.get(client);
    if (queue === undefined) {
      return 0;
    }
    let total = 0;
    for (const job of queue) {
      total += Math.max(0, job.totalSamples - job.cursor);
    }
    return total;
  }

  private appendChunk(groups: Map<string, BatchGroup>, job: Job,
                      start: number, count: number): void {
    const key = `${job.kind}:${job.modelId}`;
    let group = groups.get(key);
    if (group === undefined) {
      group = { kind: job.kind, modelId: job.modelId,
        samples: 0, chunks: [] };
      groups.set(key, group);
    }
    group.chunks.push({
      job, start, count, groupOffset: group.samples,
    });
    group.samples += count;
    job.cursor += count;
    if (job.cursor >= job.totalSamples) {
      const queue = this.clientQueues.get(job.client);
      if (queue !== undefined) {
        const index = queue.indexOf(job);
        if (index >= 0) {
          queue.splice(index, 1);
        }
      }
      this.queuedJobs -= 1;
    }
  }

  private takeFromClient(client: string, count: number,
                         groups: Map<string, BatchGroup>): void {
    const queue = this.clientQueues.get(client);
    if (queue === undefined) {
      return;
    }
    let remaining = count;
    for (let guard = 0;
         guard < MAX_GPU_TAKE_ITERATIONS
           && remaining > 0 && queue.length > 0;
         guard++) {
      const job = queue[0];
      const available = job.totalSamples - job.cursor;
      if (available <= 0) {
        queue.shift();
        this.queuedJobs -= 1;
        continue;
      }
      const take = Math.min(available, remaining);
      this.appendChunk(groups, job, job.cursor, take);
      remaining -= take;
    }
  }

  private submitCpuBatch(groups: readonly BatchGroup[]): void {
    this.counters.flushes += 1;
    this.counters.dispatches += groups.length;
    for (const group of groups) {
      this.counters.samples += group.samples;
      this.computeGroupCpu(group);
    }
  }

  private computeGroupCpu(group: BatchGroup): void {
    const results = new Array<Float32Array>(group.samples);
    for (const chunk of group.chunks) {
      const job = chunk.job;
      for (let offset = 0; offset < chunk.count; offset++) {
        const sample = chunk.start + offset;
        const groupIndex = chunk.groupOffset + offset;
        if (group.kind === "mlp") {
          const registered = this.mlps.get(group.modelId)!;
          results[groupIndex] = mlpCpu(registered.model,
            job.inputs![sample]);
        } else if (group.kind === "sparse") {
          const registered = this.sparse.get(group.modelId)!;
          results[groupIndex] = sparseMatVecCpu(registered.matrix,
            job.inputs![sample]);
        } else if (group.kind === "memory") {
          const registered = this.memories.get(group.modelId)!;
          results[groupIndex] = memoryCpu(registered.values,
            job.inputs![sample]);
        } else {
          const registered = this.deltas.get(group.modelId)!;
          results[groupIndex] = deltaRulesCpu(registered.bank,
            job.observations![sample]);
        }
      }
    }
    this.applyGroupResults(group, results);
  }

  private applyGroupResults(group: BatchGroup,
                            results: readonly Float32Array[]): void {
    for (const chunk of group.chunks) {
      const job = chunk.job;
      for (let offset = 0; offset < chunk.count; offset++) {
        job.results[chunk.start + offset] =
          results[chunk.groupOffset + offset];
        job.completedSamples += 1;
      }
      if (job.completedSamples === job.totalSamples) {
        this.counters.jobsCompleted += 1;
        job.resolve(job.results as Float32Array[]);
      }
    }
  }

  private async acquireSlot(): Promise<PipelineSlot> {
    const free = this.slots.find((slot) => !slot.busy);
    if (free !== undefined) {
      free.busy = true;
      this.inFlight += 1;
      if (this.inFlight > this.counters.maxInFlight) {
        this.counters.maxInFlight = this.inFlight;
      }
      return free;
    }
    return new Promise<PipelineSlot>((resolve) => {
      this.slotWaiters.push(resolve);
    });
  }

  private releaseSlot(slot: PipelineSlot): void {
    slot.busy = false;
    this.inFlight -= 1;
    const waiter = this.slotWaiters.shift();
    if (waiter !== undefined) {
      slot.busy = true;
      this.inFlight += 1;
      if (this.inFlight > this.counters.maxInFlight) {
        this.counters.maxInFlight = this.inFlight;
      }
      waiter(slot);
      return;
    }
    if (this.inFlight === 0 && !this.hasQueued()) {
      this.notifyIdle();
    }
  }

  private notifyIdle(): void {
    if (this.inFlight !== 0 || this.hasQueued()) {
      return;
    }
    const waiters = this.idleWaiters.splice(0);
    for (const resolve of waiters) {
      resolve();
    }
  }

  private upload(data: ArrayBufferView, usage: number): WgpuBufferLike {
    const device = this.device!;
    const buffer = device.createBuffer({
      size: align16(data.byteLength),
      usage,
    });
    if (data.byteLength > 0) {
      device.queue.writeBuffer(buffer, 0, data);
      this.counters.bytesUploaded += data.byteLength;
    }
    return buffer;
  }

  private createEmpty(bytes: number, usage: number): WgpuBufferLike {
    const device = this.device!;
    return device.createBuffer({ size: align16(bytes), usage });
  }

  /** THE MEMORY KERNEL'S PIPELINE — one shared pipeline; each bank's
   *  weights ride its own resident buffer in the slot's bind group. */
  private ensureMemoryPipeline(): void {
    if (this.memoryPipeline !== null || this.device === null) {
      return;
    }
    const device = this.device;
    const module = device.createShaderModule({
      code: memoryWgsl(MAX_MEMORY_GATHER),
    });
    const layout = device.createBindGroupLayout({
      entries: memoryLayoutEntries(),
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [layout],
    });
    this.memoryLayout = layout;
    this.memoryPipeline = device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module, entryPoint: "main" },
    });
  }

  private ensureSparsePipeline(): void {    if (this.sparsePipeline !== null || this.device === null) {
      return;
    }
    const device = this.device;
    const module = device.createShaderModule({ code: sparseWgsl() });
    const layout = device.createBindGroupLayout({
      entries: sparseLayoutEntries(),
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [layout],
    });
    this.sparseLayout = layout;
    this.sparsePipeline = device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module, entryPoint: "main" },
    });
  }

  private ensureDeltaPipeline(): void {
    if (this.deltaPipeline !== null || this.device === null) {
      return;
    }
    const device = this.device;
    const module = device.createShaderModule({ code: deltaRuleWgsl() });
    const layout = device.createBindGroupLayout({
      entries: deltaLayoutEntries(),
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [layout],
    });
    this.deltaLayout = layout;
    this.deltaPipeline = device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module, entryPoint: "main" },
    });
  }

  private invalidateSlotKey(kind: JobKind, modelId: string): void {
    const key = `${kind}:${modelId}`;
    for (const slot of this.slots) {
      const resource = slot.resources.get(key);
      if (resource === undefined) {
        continue;
      }
      resource.input.destroy();
      resource.aux?.destroy();
      resource.output.destroy();
      resource.staging.destroy();
      resource.params.destroy();
      slot.resources.delete(key);
    }
  }

  private slotResource(slot: PipelineSlot, group: BatchGroup):
    SlotResource {
    const key = `${group.kind}:${group.modelId}`;
    const existing = slot.resources.get(key);
    if (existing !== undefined && existing.capacity >= group.samples) {
      this.counters.bufferReuses += 1;
      return existing;
    }
    const device = this.device!;
    const capacity = Math.max(GPU_WORKGROUP_SIZE,
      Math.ceil(group.samples / GPU_WORKGROUP_SIZE) * GPU_WORKGROUP_SIZE);
    let inputFloats = 0;
    let auxFloats = 0;
    let outputFloats = 0;
    let bindGroup: WgpuBindGroupLike;
    if (group.kind === "mlp") {
      const registered = this.mlps.get(group.modelId)!;
      inputFloats = registered.model.inputSize * capacity;
      outputFloats = registered.model.outputSize * capacity;
    } else if (group.kind === "sparse") {
      const registered = this.sparse.get(group.modelId)!;
      inputFloats = registered.matrix.cols * capacity;
      outputFloats = registered.matrix.rows * capacity;
    } else if (group.kind === "memory") {
      inputFloats = MAX_MEMORY_GATHER * capacity;
      outputFloats = capacity;   // one summed weight per sample
    } else {
      const registered = this.deltas.get(group.modelId)!;
      inputFloats = registered.bank.terms * capacity;
      auxFloats = registered.bank.terms * capacity;
      outputFloats = registered.bank.rules.length * capacity;
    }
    if (existing !== undefined) {
      existing.input.destroy();
      existing.aux?.destroy();
      existing.output.destroy();
      existing.staging.destroy();
      existing.params.destroy();
      slot.resources.delete(key);
    }
    const input = this.createEmpty(inputFloats * 4,
      BUF.STORAGE | BUF.COPY_DST);
    const aux = auxFloats > 0 ? this.createEmpty(auxFloats * 4,
      BUF.STORAGE | BUF.COPY_DST) : null;
    const output = this.createEmpty(outputFloats * 4,
      BUF.STORAGE | BUF.COPY_SRC);
    const staging = this.createEmpty(outputFloats * 4,
      BUF.MAP_READ | BUF.COPY_DST);
    const params = this.createEmpty(16, BUF.UNIFORM | BUF.COPY_DST);
    this.counters.bufferAllocations += aux === null ? 4 : 5;
    if (group.kind === "mlp") {
      const registered = this.mlps.get(group.modelId)!;
      const weights = registered.weightBuffers!;
      bindGroup = device.createBindGroup({
        layout: registered.layout!,
        entries: [
          { binding: 0, resource: { buffer: params } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: weights.w1 } },
          { binding: 3, resource: { buffer: weights.b1 } },
          { binding: 4, resource: { buffer: weights.w2 } },
          { binding: 5, resource: { buffer: weights.b2 } },
          { binding: 6, resource: { buffer: output } },
        ],
      });
    } else if (group.kind === "sparse") {
      const registered = this.sparse.get(group.modelId)!;
      const weights = registered.weightBuffers!;
      bindGroup = device.createBindGroup({
        layout: this.sparseLayout!,
        entries: [
          { binding: 0, resource: { buffer: params } },
          { binding: 1, resource: { buffer: weights.rowPtrs } },
          { binding: 2, resource: { buffer: weights.colIndices } },
          { binding: 3, resource: { buffer: weights.values } },
          { binding: 4, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
    } else if (group.kind === "memory") {
      const registered = this.memories.get(group.modelId)!;
      bindGroup = device.createBindGroup({
        layout: this.memoryLayout!,
        entries: [
          { binding: 0, resource: { buffer: params } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: registered.weightBuffer! } },
          { binding: 3, resource: { buffer: output } },
        ],
      });
    } else {
      const registered = this.deltas.get(group.modelId)!;
      const weights = registered.weightBuffers!;
      bindGroup = device.createBindGroup({
        layout: this.deltaLayout!,
        entries: [
          { binding: 0, resource: { buffer: params } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: aux! } },
          { binding: 3, resource: { buffer: weights.ruleTerm } },
          { binding: 4, resource: { buffer: weights.thresholds } },
          { binding: 5, resource: { buffer: weights.softness } },
          { binding: 6, resource: { buffer: output } },
        ],
      });
    }
    const resource: SlotResource = {
      capacity, input, aux, output, staging, params, bindGroup,
    };
    slot.resources.set(key, resource);
    return resource;
  }

  private submitGpuBatch(slot: PipelineSlot,
                         groups: readonly BatchGroup[]): void {
    const device = this.device!;
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const readbacks: Readback[] = [];
    const copies: Array<{ resource: SlotResource; bytes: number }> = [];
    let flushSamples = 0;
    for (const group of groups) {
      const resource = this.slotResource(slot, group);
      const batch = group.samples;
      flushSamples += batch;
      if (group.kind === "mlp") {
        const registered = this.mlps.get(group.modelId)!;
        const { inputSize, outputSize } = registered.model;
        const packed = new Float32Array(inputSize * batch);
        for (const chunk of group.chunks) {
          for (let offset = 0; offset < chunk.count; offset++) {
            const vector = chunk.job.inputs![chunk.start + offset];
            const sample = chunk.groupOffset + offset;
            for (let i = 0; i < inputSize; i++) {
              packed[i * batch + sample] = vector[i];
            }
          }
        }
        device.queue.writeBuffer(resource.input, 0, packed);
        this.counters.bytesUploaded += packed.byteLength;
        const params = new Uint32Array([batch, 0, 0, 0]);
        device.queue.writeBuffer(resource.params, 0, params);
        this.counters.bytesUploaded += params.byteLength;
        pass.setPipeline(registered.pipeline!);
        pass.setBindGroup(0, resource.bindGroup);
        const groupsX = Math.ceil(batch / GPU_WORKGROUP_SIZE);
        pass.dispatchWorkgroups(groupsX, 1, 1);
        const outputFloats = outputSize * batch;
        const bytes = outputFloats * 4;
        copies.push({ resource, bytes });
        readbacks.push({ group, resource, outputFloats, bytes });
      } else if (group.kind === "sparse") {
        const registered = this.sparse.get(group.modelId)!;
        const { rows, cols } = registered.matrix;
        const packed = new Float32Array(cols * batch);
        for (const chunk of group.chunks) {
          for (let offset = 0; offset < chunk.count; offset++) {
            const vector = chunk.job.inputs![chunk.start + offset];
            const sample = chunk.groupOffset + offset;
            for (let c = 0; c < cols; c++) {
              packed[c * batch + sample] = vector[c];
            }
          }
        }
        device.queue.writeBuffer(resource.input, 0, packed);
        this.counters.bytesUploaded += packed.byteLength;
        const params = new Uint32Array([rows, cols,
          registered.matrix.nnz, batch]);
        device.queue.writeBuffer(resource.params, 0, params);
        this.counters.bytesUploaded += params.byteLength;
        pass.setPipeline(this.sparsePipeline!);
        pass.setBindGroup(0, resource.bindGroup);
        pass.dispatchWorkgroups(
          Math.ceil(rows / GPU_WORKGROUP_SIZE), batch, 1);
        const outputFloats = rows * batch;
        const bytes = outputFloats * 4;
        copies.push({ resource, bytes });
        readbacks.push({ group, resource, outputFloats, bytes });
      } else if (group.kind === "memory") {
        const registered = this.memories.get(group.modelId)!;
        const sentinel = registered.values.length - 1;   // the zero cell
        const packed = new Float32Array(MAX_MEMORY_GATHER * batch);
        packed.fill(sentinel);
        for (const chunk of group.chunks) {
          for (let offset = 0; offset < chunk.count; offset++) {
            const gather = chunk.job.inputs![chunk.start + offset];
            const sample = chunk.groupOffset + offset;
            const base = sample * MAX_MEMORY_GATHER;
            for (let k = 0; k < gather.length; k++) {
              packed[base + k] = gather[k];
            }
          }
        }
        device.queue.writeBuffer(resource.input, 0, packed);
        this.counters.bytesUploaded += packed.byteLength;
        const params = new Uint32Array([batch, MAX_MEMORY_GATHER, 0, 0]);
        device.queue.writeBuffer(resource.params, 0, params);
        this.counters.bytesUploaded += params.byteLength;
        pass.setPipeline(this.memoryPipeline!);
        pass.setBindGroup(0, resource.bindGroup);
        pass.dispatchWorkgroups(
          Math.ceil(batch / GPU_WORKGROUP_SIZE), 1, 1);
        const outputFloats = batch;
        const bytes = outputFloats * 4;
        copies.push({ resource, bytes });
        readbacks.push({ group, resource, outputFloats, bytes });
      } else {
        const registered = this.deltas.get(group.modelId)!;
        const terms = registered.bank.terms;
        const rules = registered.bank.rules.length;
        const deltas = new Float32Array(terms * batch);
        const known = new Float32Array(terms * batch);
        for (const chunk of group.chunks) {
          for (let offset = 0; offset < chunk.count; offset++) {
            const observation =
              chunk.job.observations![chunk.start + offset];
            const sample = chunk.groupOffset + offset;
            for (let j = 0; j < terms; j++) {
              const value = observation[j];
              const finite = value !== null && value !== undefined
                && Number.isFinite(value);
              deltas[j * batch + sample] = finite ? value : 0.0;
              known[j * batch + sample] = finite ? 1.0 : 0.0;
            }
          }
        }
        device.queue.writeBuffer(resource.input, 0, deltas);
        device.queue.writeBuffer(resource.aux!, 0, known);
        this.counters.bytesUploaded += deltas.byteLength + known.byteLength;
        const params = new Uint32Array([terms, rules, batch, 0]);
        device.queue.writeBuffer(resource.params, 0, params);
        this.counters.bytesUploaded += params.byteLength;
        pass.setPipeline(this.deltaPipeline!);
        pass.setBindGroup(0, resource.bindGroup);
        pass.dispatchWorkgroups(
          Math.ceil((batch * rules) / GPU_WORKGROUP_SIZE), 1, 1);
        const outputFloats = rules * batch;
        const bytes = outputFloats * 4;
        copies.push({ resource, bytes });
        readbacks.push({ group, resource, outputFloats, bytes });
      }
    }
    pass.end();
    for (const copy of copies) {
      encoder.copyBufferToBuffer(copy.resource.output, 0,
        copy.resource.staging, 0, copy.bytes);
    }
    const commandBuffer: WgpuCommandBufferLike = encoder.finish();
    device.queue.submit([commandBuffer]);
    this.counters.flushes += 1;
    this.counters.dispatches += groups.length;
    this.counters.samples += flushSamples;
    void this.finishGpuSlot(slot, readbacks);
  }

  private async finishGpuSlot(slot: PipelineSlot,
                              readbacks: readonly Readback[]): Promise<void> {
    let flatResults: Float32Array[] | null = null;
    try {
      await Promise.all(readbacks.map((readback) =>
        readback.resource.staging.mapAsync(MAP_READ)));
      flatResults = readbacks.map((readback) => {
        const range = readback.resource.staging.getMappedRange(
          0, readback.bytes);
        const copy = new Float32Array(range.slice(0));
        readback.resource.staging.unmap();
        this.counters.bytesReadback += readback.bytes;
        return copy;
      });
    } catch {
      this.counters.fallbacks += 1;
      this.disableGpu();
      for (const readback of readbacks) {
        try {
          readback.resource.staging.unmap();
        } catch {
          // already unmapped or failed
        }
      }
    }
    if (flatResults !== null) {
      for (let index = 0; index < readbacks.length; index++) {
        const readback = readbacks[index];
        const flat = flatResults[index];
        const perSample = readback.group.samples === 0 ? 0
          : readback.outputFloats / readback.group.samples;
        const results = new Array<Float32Array>(readback.group.samples);
        for (let sample = 0; sample < readback.group.samples; sample++) {
          results[sample] = flat.slice(
            sample * perSample, (sample + 1) * perSample);
        }
        this.applyGroupResults(readback.group, results);
      }
    } else {
      for (const readback of readbacks) {
        this.computeGroupCpu(readback.group);
      }
    }
    this.releaseSlot(slot);
  }
}
