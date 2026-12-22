/**
 * GPU tensor inference engine: queued batching, pipeline slots,
 * weight residency, sparse CSR representation, delta rules, WGSL
 * kernels, CPU fallback parity and PretrainedBrain integration.
 */
import { check, section, finish } from "./harness.js";
import {
  GpuTensorEngine, mlpModelFromSnapshot,
  sparseCsrFromDense, sparseMatVecCpu, sparseCsrBytes, denseBytes,
  mlpWgsl, sparseWgsl, deltaRuleWgsl,
  GPU_WORKGROUP_SIZE, MAX_SHARED_WEIGHT_FLOATS,
  BUF, MAP_READ,
  type WgpuBindGroupLayoutLike, type WgpuBindGroupLike,
  type WgpuBufferLike, type WgpuCommandBufferLike,
  type WgpuCommandEncoderLike, type WgpuComputePassLike,
  type WgpuComputePipelineLike, type WgpuDeviceLike,
  type WgpuPipelineLayoutLike, type WgpuQueueLike,
  type WgpuShaderModuleLike,
} from "../src/brain/gpu/index.js";
import { MlpClassifier }
  from "../src/brain/learning/pretraining.js";
import { PretrainedBrain }
  from "../src/brain/learning/pretrained-brain.js";
import { SimulatorPlant, TRIM_COMMAND }
  from "../src/brain/adapters/simulator-adapter.js";
import { observeAircraft }
  from "../src/brain/adapters/simulator-adapter.js";
import { World } from "../src/core/world.js";
import { episodeId, frameId } from "../src/brain/core/ids.js";

const METADATA = {
  datasetVersion: "test/1", labelVersion: "test/1",
  profileVersion: "test/1", modelVersion: "gpu-test/1",
};

function testModel(): { model: MlpClassifier; snapshot: ReturnType<MlpClassifier["snapshot"]> } {
  const model = new MlpClassifier(8, 10, ["a", "b", "c", "d", "e", "f", "g"],
    METADATA, 17);
  return { model, snapshot: model.snapshot() };
}

function vector(seed: number, length: number = 8): number[] {
  return Array.from({ length }, (_, index) =>
    Math.sin(seed * 1.7 + index * 0.9) * 0.6);
}

async function settle(): Promise<void> {
  for (let i = 0; i < 12; i++) {
    await Promise.resolve();
  }
}

class FakeBuffer implements WgpuBufferLike {
  mapped = false;
  destroyed = false;
  constructor(readonly size: number,
              private readonly device: FakeDevice) {}

  mapAsync(_mode: number): Promise<void> {
    this.device.mapCalls += 1;
    if (this.device.failMaps) {
      return Promise.reject(new Error("fake map failure"));
    }
    if (this.device.autoResolveMaps) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve, reject) => {
      this.device.pendingMaps.push({ resolve, reject });
    });
  }

  getMappedRange(): ArrayBuffer {
    return new ArrayBuffer(this.size);
  }

  unmap(): void {
    this.mapped = false;
  }

  destroy(): void {
    this.destroyed = true;
  }
}

class FakeDevice implements WgpuDeviceLike {
  readonly buffers: FakeBuffer[] = [];
  readonly writeBuffers: Array<{
    buffer: WgpuBufferLike; bytes: number; data: ArrayBufferView;
  }> = [];
  readonly dispatches: Array<{ x: number; y: number; z: number }> = [];
  readonly shaderModules: string[] = [];
  readonly pendingMaps: Array<{ resolve: () => void; reject: (e: unknown) => void }> = [];
  submits = 0;
  mapCalls = 0;
  autoResolveMaps: boolean;
  failMaps: boolean;
  readonly queue: WgpuQueueLike;
  readonly limits = {
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxBufferSize: 256 * 1024 * 1024,
  };

  constructor(options: { autoResolveMaps?: boolean; failMaps?: boolean } = {}) {
    this.autoResolveMaps = options.autoResolveMaps ?? true;
    this.failMaps = options.failMaps ?? false;
    this.queue = {
      writeBuffer: (buffer: WgpuBufferLike, _offset: number,
                   data: ArrayBufferView) => {
        this.writeBuffers.push({ buffer, bytes: data.byteLength, data });
      },
      submit: (_commandBuffers: readonly WgpuCommandBufferLike[]) => {
        this.submits += 1;
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    };
  }

  releaseOneMap(): void {
    const pending = this.pendingMaps.shift();
    if (pending !== undefined) {
      pending.resolve();
    }
  }

  releaseAllMaps(): void {
    for (const pending of this.pendingMaps.splice(0)) {
      pending.resolve();
    }
  }

  createShaderModule(descriptor: { code: string }): WgpuShaderModuleLike {
    this.shaderModules.push(descriptor.code);
    return {};
  }

  createBuffer(descriptor: { size: number; usage: number }): WgpuBufferLike {
    const buffer = new FakeBuffer(descriptor.size, this);
    this.buffers.push(buffer);
    return buffer;
  }

  createBindGroupLayout(_descriptor: unknown): WgpuBindGroupLayoutLike {
    return {};
  }

  createPipelineLayout(_descriptor: unknown): WgpuPipelineLayoutLike {
    return {};
  }

  createComputePipeline(_descriptor: unknown): WgpuComputePipelineLike {
    return {};
  }

  createBindGroup(_descriptor: unknown): WgpuBindGroupLike {
    return {};
  }

  createCommandEncoder(): WgpuCommandEncoderLike {
    const device = this;
    return {
      beginComputePass(): WgpuComputePassLike {
        return {
          setPipeline: () => {},
          setBindGroup: () => {},
          dispatchWorkgroups: (x: number, y: number = 1, z: number = 1) => {
            device.dispatches.push({ x, y, z });
          },
          end: () => {},
        };
      },
      copyBufferToBuffer: () => {},
      finish: (): WgpuCommandBufferLike => ({}),
    };
  }
}

section("MLP CPU fallback matches MlpClassifier and coalesces queued jobs");
{
  const { model, snapshot } = testModel();
  const engine = new GpuTensorEngine();
  engine.registerMlp(mlpModelFromSnapshot("classifier", snapshot));
  check("no device selects the CPU backend", engine.backend === "cpu");
  const inputs = [vector(1), vector(2), vector(3)];
  const first = engine.inferMlp("classifier", inputs.slice(0, 1));
  const second = engine.inferMlp("classifier", inputs.slice(1));
  const [r1, r2] = await Promise.all([first, second]);
  const results = [...r1, ...r2];
  const expected = inputs.map((input) =>
    model.predictProbabilities(input));
  let maxError = 0;
  for (let i = 0; i < results.length; i++) {
    for (let j = 0; j < results[i].length; j++) {
      maxError = Math.max(maxError,
        Math.abs(results[i][j] - expected[i][j]));
    }
  }
  check("CPU-fallback MLP probabilities match the reference classifier",
    maxError < 1e-6);
  const stats = engine.stats;
  check("jobs queued together coalesce into one batch/dispatch",
    stats.jobsEnqueued === 2 && stats.jobsCompleted === 2
    && stats.flushes === 1 && stats.dispatches === 1
    && stats.samples === 3);
}

section("sparse CSR representation and SpMV inference");
{
  const dense = [
    [1.5, 0, 0, 0, 0],
    [0, -2.0, 0, 0, 0],
    [0, 0, 0.5, 0, 0],
  ];
  const sparse = sparseCsrFromDense(dense);
  check("CSR stores only nonzeros with an offset index map",
    sparse.rows === 3 && sparse.cols === 5 && sparse.nnz === 3
    && sparse.rowPtrs.join(",") === "0,1,2,3"
    && sparse.colIndices.join(",") === "0,1,2"
    && sparseCsrBytes(sparse) === 4 * 4 + 8 * 3);
  check("CSR is smaller than dense for sparse matrices",
    sparseCsrBytes(sparse) < denseBytes(3, 5));
  const vectors = [[2, 3, 4, 5, 6], [-1, 2, -3, 4, -5]];
  const cpu = vectors.map((entry) => sparseMatVecCpu(sparse, entry));
  check("CPU CSR SpMV matches the dense row products",
    Math.abs(cpu[0][0] - 3.0) < 1e-6
    && Math.abs(cpu[0][1] - -6.0) < 1e-6
    && Math.abs(cpu[0][2] - 2.0) < 1e-6);
  const engine = new GpuTensorEngine();
  engine.registerSparse("assoc", sparse);
  const results = await engine.inferSparse("assoc", vectors);
  let maxError = 0;
  for (let s = 0; s < vectors.length; s++) {
    for (let r = 0; r < sparse.rows; r++) {
      maxError = Math.max(maxError, Math.abs(results[s][r] - cpu[s][r]));
    }
  }
  check("queued sparse inference matches CPU reference", maxError < 1e-6);
}

section("delta-rule bank inference matches the sigmoid rule");
{
  const engine = new GpuTensorEngine();
  engine.registerDeltaRules({
    id: "rules", terms: 2,
    rules: [
      { termIndex: 0, threshold: 0.2, softness: 0.05 },
      { termIndex: 1, threshold: -0.5, softness: 0.1 },
    ],
  });
  const observations = [[0.5, 0.0], [null, 0.0]];
  const results = await engine.inferDeltaRules("rules", observations);
  const sig = (z: number): number => 1.0 / (1.0 + Math.exp(-z));
  check("delta rule activations use smooth thresholds and unknown masks",
    Math.abs(results[0][0] - sig((0.5 - 0.2) / 0.05)) < 1e-6
    && Math.abs(results[0][1] - sig((0.0 + 0.5) / 0.1)) < 1e-6
    && results[1][0] === 0.0
    && Math.abs(results[1][1] - sig((0.0 + 0.5) / 0.1)) < 1e-6);
}

section("WGSL kernels use portable tiling and workgroup-shared weights");
{
  const shared = mlpWgsl(8, 10, 7, true);
  const global = mlpWgsl(8, 10, 7, false);
  check("MLP kernel uses workgroup size 64 and shared weight tile",
    shared.includes(`@workgroup_size(${GPU_WORKGROUP_SIZE})`)
    && shared.includes("var<workgroup> shW1")
    && shared.includes("workgroupBarrier()")
    && shared.includes("tanh")
    && shared.includes("exp")
    && !global.includes("var<workgroup>"));
  check("shared weight budget is 8 KiB (half the portable 16 KiB)",
    MAX_SHARED_WEIGHT_FLOATS * 4 === 8192);
  const sparse = sparseWgsl();
  check("sparse kernel walks CSR rows and batches across gid.y",
    sparse.includes("rowPtrs[row]")
    && sparse.includes("colIndices[k]")
    && sparse.includes("gid.y")
    && sparse.includes("params.batch"));
  const delta = deltaRuleWgsl();
  check("delta-rule kernel evaluates the smooth sigmoid threshold",
    delta.includes("1.0 / (1.0 + exp(-z))")
    && delta.includes("known[inputIndex] < 0.5"));
}

section("GPU queue keeps weights resident and reuses slot buffers");
{
  const { snapshot } = testModel();
  const fake = new FakeDevice();
  const engine = new GpuTensorEngine({
    device: fake, pipelineDepth: 2, maxSamplesPerFlush: 64,
  });
  engine.registerMlp(mlpModelFromSnapshot("classifier", snapshot));
  const weightWrites = fake.writeBuffers.length;
  check("registering a model uploads its four weight arrays once",
    engine.backend === "webgpu" && weightWrites === 4
    && fake.shaderModules.length === 1);
  const first = engine.inferMlp("classifier", [vector(4), vector(5)]);
  const second = engine.inferMlp("classifier", [vector(6)]);
  await Promise.all([first, second]);
  let stats = engine.stats;
  check("queued GPU jobs share one flush, one encoder and one dispatch",
    stats.flushes === 1 && stats.dispatches === 1
    && stats.samples === 3 && fake.submits === 1
    && fake.dispatches.length === 1
    && fake.dispatches[0].x === 1);
  check("weights are not re-uploaded per flush (only input + params)",
    fake.writeBuffers.length === weightWrites + 2);
  await engine.inferMlp("classifier", [vector(7)]);
  stats = engine.stats;
  check("slot buffers are reused on the next flush",
    stats.flushes === 2 && stats.bufferReuses >= 1
    && fake.writeBuffers.length === weightWrites + 4);
}

section("pipeline ring overlaps submissions and applies backpressure");
{
  const { snapshot } = testModel();
  const fake = new FakeDevice({ autoResolveMaps: false });
  const engine = new GpuTensorEngine({
    device: fake, pipelineDepth: 2, maxSamplesPerFlush: 1,
  });
  engine.registerMlp(mlpModelFromSnapshot("classifier", snapshot));
  const jobs = [
    engine.inferMlp("classifier", [vector(10)]),
    engine.inferMlp("classifier", [vector(11)]),
    engine.inferMlp("classifier", [vector(12)]),
  ];
  await settle();
  let stats = engine.stats;
  check("two flushes are in flight while the third waits for a slot",
    stats.maxInFlight === 2 && fake.submits === 2
    && stats.flushes === 2 && fake.pendingMaps.length === 2);
  fake.releaseOneMap();
  await settle();
  stats = engine.stats;
  check("releasing a slot submits the waiting third flush",
    fake.submits === 3 && stats.flushes === 3
    && stats.maxInFlight === 2);
  fake.releaseAllMaps();
  const results = await Promise.all(jobs);
  await engine.drain();
  stats = engine.stats;
  check("all pipelined jobs resolve after their readbacks complete",
    results.length === 3 && results.every((entry) => entry.length === 1)
    && stats.jobsCompleted === 3 && stats.fallbacks === 0);
}

section("weighted fair scheduling keeps fast loops from starving slow ones");
{
  const { snapshot } = testModel();
  const run = async (fairness: "fifo" | "weighted-fair"):
    Promise<number[]> => {
    const fake = new FakeDevice();
    const engine = new GpuTensorEngine({
      device: fake, pipelineDepth: 1, maxSamplesPerFlush: 1, fairness,
    });
    engine.registerMlp(mlpModelFromSnapshot("classifier", snapshot));
    const start = fake.writeBuffers.length;
    const jobs = [];
    for (let i = 0; i < 20; i++) {
      const input = new Array<number>(8).fill(1.0);
      jobs.push(engine.inferMlp("classifier", [input], { client: "fast" }));
    }
    const slowInput = new Array<number>(8).fill(-1.0);
    jobs.push(engine.inferMlp("classifier", [slowInput], { client: "slow" }));
    await Promise.all(jobs);
    const inputs = fake.writeBuffers.slice(start)
      .map((write) => write.data)
      .filter((data): data is Float32Array => data instanceof Float32Array)
      .map((data) => data[0]);
    return inputs;
  };
  const fairOrder = await run("weighted-fair");
  const fifoOrder = await run("fifo");
  check("fair scheduler serves the slow client within the first two flushes",
    fairOrder.length === 21
    && fairOrder.slice(0, 2).includes(-1.0));
  check("FIFO lets the fast client run ahead of the slow one",
    fifoOrder.length === 21
    && fifoOrder.slice(0, 2).every((value) => value === 1.0)
    && fifoOrder[20] === -1.0);

  const fake = new FakeDevice();
  const engine = new GpuTensorEngine({
    device: fake, pipelineDepth: 1, maxSamplesPerFlush: 4,
  });
  engine.registerMlp(mlpModelFromSnapshot("classifier", snapshot));
  const start = fake.writeBuffers.length;
  const jobs = [];
  for (let i = 0; i < 4; i++) {
    jobs.push(engine.inferMlp("classifier",
      [new Array<number>(8).fill(1.0)], { client: "heavy", weight: 3 }));
  }
  for (let i = 0; i < 4; i++) {
    jobs.push(engine.inferMlp("classifier",
      [new Array<number>(8).fill(-1.0)], { client: "light", weight: 1 }));
  }
  await Promise.all(jobs);
  const firstInput = fake.writeBuffers.slice(start)
    .map((write) => write.data)
    .find((data): data is Float32Array => data instanceof Float32Array);
  const batch = firstInput === undefined ? 0 : firstInput.length / 8;
  const firstFeatureRow = firstInput === undefined ? []
    : Array.from({ length: batch }, (_, sample) => firstInput[sample]);
  const heavyCount = firstFeatureRow.filter((value) => value === 1.0).length;
  const lightCount = firstFeatureRow.filter((value) => value === -1.0).length;
  check("client weights allocate a 3:1 share of the first flush",
    batch === 4 && heavyCount === 3 && lightCount === 1);
}

section("device map failure falls back to CPU deterministically");
{
  const { model, snapshot } = testModel();
  const fake = new FakeDevice({ failMaps: true });
  const engine = new GpuTensorEngine({ device: fake });
  engine.registerMlp(mlpModelFromSnapshot("classifier", snapshot));
  const input = vector(20);
  const results = await engine.inferMlp("classifier", [input]);
  const expected = model.predictProbabilities(input);
  let maxError = 0;
  for (let i = 0; i < expected.length; i++) {
    maxError = Math.max(maxError, Math.abs(results[0][i] - expected[i]));
  }
  check("failed GPU readback retries on CPU and disables the GPU path",
    maxError < 1e-6 && engine.backend === "cpu"
    && engine.stats.fallbacks >= 1);
  const again = await engine.inferMlp("classifier", [input]);
  check("subsequent jobs run on the CPU fallback",
    Math.abs(again[0][0] - expected[0]) < 1e-6);
}

section("PretrainedBrain attaches the GPU engine and matches CPU inference");
{
  const { model, snapshot } = testModel();
  const brain = new PretrainedBrain([{
    task: "PitchClass", tensorId: "InertialTensor",
    axisId: "PitchClass", snapshot,
  }]);
  const engine = new GpuTensorEngine();
  brain.attachGpu(engine);
  check("PretrainedBrain uploads models when attached",
    brain.gpuAttached && engine.stats.jobsEnqueued === 0);
  const plant = new SimulatorPlant({
    episodeId: episodeId("gpu-pretrain"), seed: 7,
  });
  plant.step(TRIM_COMMAND);
  const frame = observeAircraft(plant.aircraft, new World({ halfExtent: 800 }),
    episodeId("gpu-pretrain"), frameId("gpu-frame"), 1, 0.02);
  const cpu = brain.probabilities("PitchClass", frame);
  const gpu = await brain.probabilitiesAsync("PitchClass", frame);
  let maxError = 0;
  for (let i = 0; i < (cpu?.length ?? 0); i++) {
    maxError = Math.max(maxError,
      Math.abs((cpu?.[i] ?? 0) - (gpu?.[i] ?? 0)));
  }
  check("async pretrained inference matches the synchronous CPU path",
    cpu !== null && gpu !== null && cpu.length === gpu.length
    && maxError < 1e-6);
  void model;
  void BUF;
  void MAP_READ;
}

finish("brain-gpu.test");
