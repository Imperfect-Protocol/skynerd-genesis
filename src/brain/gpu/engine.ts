/**
 * Queued, pipelined GPU tensor inference engine.
 *
 * Callers enqueue inference jobs (dense MLP, sparse CSR SpMV, delta-rule
 * bank). The scheduler groups compatible jobs into small batches, keeps
 * model weights resident on the GPU, records all dispatches of a flush in
 * ONE command encoder, and rotates a ring of pipeline slots so upload,
 * GPU compute and staging readback overlap. When WebGPU is absent or the
 * device is lost, the same queue runs the deterministic CPU reference.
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
  deltaRuleWgsl, mlpWgsl, sparseWgsl,
} from "./wgsl.js";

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

export interface GpuTensorEngineOptions {
  readonly device?: WgpuDeviceLike | null;
  /** Number of pipeline slots (in-flight flushes). Default 2, max 3 useful. */
  readonly pipelineDepth?: number;
  /** Maximum samples packed into one flush. Default 256. */
  readonly maxSamplesPerFlush?: number;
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

type JobKind = "mlp" | "sparse" | "deltaRules";

interface Job {
  readonly kind: JobKind;
  readonly modelId: string;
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
  private readonly mlps = new Map<string, RegisteredMlp>();
  private readonly sparse = new Map<string, RegisteredSparse>();
  private readonly deltas = new Map<string, RegisteredDelta>();
  private sparsePipeline: WgpuComputePipelineLike | null = null;
  private sparseLayout: WgpuBindGroupLayoutLike | null = null;
  private deltaPipeline: WgpuComputePipelineLike | null = null;
  private deltaLayout: WgpuBindGroupLayoutLike | null = null;
  private readonly slots: PipelineSlot[] = [];
  private readonly queue: Job[] = [];
  private readonly pumpWaiters: Array<() => void> = [];
  private readonly idleWaiters: Array<() => void> = [];
  private readonly slotWaiters: Array<(slot: PipelineSlot) => void> = [];
  private pumping = false;
  private pumpScheduled = false;
  private inFlight = 0;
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
           inputs: readonly (readonly number[])[]): Promise<Float32Array[]> {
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
    return this.enqueue("mlp", modelId, inputs, undefined);
  }

  inferSparse(id: string,
              vectors: readonly (readonly number[])[]): Promise<Float32Array[]> {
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
    return this.enqueue("sparse", id, vectors, undefined);
  }

  inferDeltaRules(id: string,
                  observations: readonly (readonly (number | null)[])[]):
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
    return this.enqueue("deltaRules", id, undefined, observations);
  }

  /** Wait until every queued job has been submitted and every in-flight
   *  flush has completed its readback. */
  async drain(): Promise<void> {
    this.schedulePump();
    while (this.queue.length > 0 || this.pumping) {
      await new Promise<void>((resolve) => {
        this.pumpWaiters.push(resolve);
      });
    }
    while (this.inFlight > 0) {
      await new Promise<void>((resolve) => {
        this.idleWaiters.push(resolve);
      });
    }
  }

  private enqueue(kind: JobKind, modelId: string,
                  inputs: readonly (readonly number[])[] | undefined,
                  observations: readonly (readonly (number | null)[])[] | undefined):
    Promise<Float32Array[]> {
    const total = inputs?.length ?? observations?.length ?? 0;
    return new Promise<Float32Array[]>((resolve, reject) => {
      if (total === 0) {
        resolve([]);
        return;
      }
      const job: Job = {
        kind, modelId, totalSamples: total, inputs, observations,
        results: new Array<Float32Array | undefined>(total),
        resolve, reject, cursor: 0, completedSamples: 0,
      };
      this.counters.jobsEnqueued += 1;
      this.queue.push(job);
      this.schedulePump();
    });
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
      while (this.queue.length > 0) {
        if (this.backend === "webgpu") {
          const slot = await this.acquireSlot();
          if (this.queue.length === 0) {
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
      for (const job of this.queue.splice(0)) {
        job.reject(error);
      }
    } finally {
      this.pumping = false;
      const waiters = this.pumpWaiters.splice(0);
      for (const resolve of waiters) {
        resolve();
      }
      if (this.queue.length > 0) {
        this.schedulePump();
      }
      if (this.queue.length === 0 && this.inFlight === 0) {
        this.notifyIdle();
      }
    }
  }

  private takeBatch(): BatchGroup[] {
    const groups = new Map<string, BatchGroup>();
    let budget = this.maxSamplesPerFlush;
    let index = 0;
    while (budget > 0 && index < this.queue.length) {
      const job = this.queue[index];
      const remaining = job.totalSamples - job.cursor;
      if (remaining <= 0) {
        this.queue.splice(index, 1);
        continue;
      }
      const take = Math.min(remaining, budget);
      const key = `${job.kind}:${job.modelId}`;
      let group = groups.get(key);
      if (group === undefined) {
        group = { kind: job.kind, modelId: job.modelId,
          samples: 0, chunks: [] };
        groups.set(key, group);
      }
      group.chunks.push({
        job, start: job.cursor, count: take, groupOffset: group.samples,
      });
      group.samples += take;
      job.cursor += take;
      budget -= take;
      if (job.cursor >= job.totalSamples) {
        this.queue.splice(index, 1);
      } else {
        index += 1;
      }
    }
    return [...groups.values()];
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
    if (this.inFlight === 0 && this.queue.length === 0) {
      this.notifyIdle();
    }
  }

  private notifyIdle(): void {
    if (this.inFlight !== 0 || this.queue.length !== 0) {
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

  private ensureSparsePipeline(): void {
    if (this.sparsePipeline !== null || this.device === null) {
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
