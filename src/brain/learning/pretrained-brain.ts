/**
 * Frozen Stage A pretrained perception models (plan §5.1): a bundle of
 * backprop-trained MLP classifiers that initialise the Astra perception
 * tensors' encoders. Once created the models are frozen — Stage B online
 * Hebbian/STDP learning never updates them.
 */
import { type SensorFrame } from "../adapters/sensor-frame.js";
import {
  MlpClassifier, featuresFromFrame, type MlpSnapshot,
} from "./pretraining.js";
import {
  mlpModelFromSnapshot, type GpuTensorEngine,
} from "../gpu/engine.js";

export interface PretrainedModelEntry {
  readonly task: string;
  readonly tensorId: string;
  readonly axisId: string;
  readonly snapshot: MlpSnapshot;
}

export class PretrainedBrain {
  private readonly models = new Map<string, MlpClassifier>();
  private readonly entries: PretrainedModelEntry[] = [];
  private gpu: GpuTensorEngine | null = null;

  constructor(entries: readonly PretrainedModelEntry[]) {
    for (const entry of entries) {
      const model = MlpClassifier.restore(entry.snapshot);
      this.models.set(entry.task, model);
      this.entries.push(entry);
    }
  }

  /** Attach a GPU inference engine and upload the frozen models once.
   *  Synchronous `probabilities` stays the deterministic CPU path;
   *  `probabilitiesAsync` uses the queued GPU path when attached. */
  attachGpu(engine: GpuTensorEngine | null): void {
    this.gpu = engine;
    if (engine === null) {
      return;
    }
    for (const entry of this.entries) {
      engine.registerMlp(mlpModelFromSnapshot(entry.task, entry.snapshot));
    }
  }

  get gpuAttached(): boolean {
    return this.gpu !== null;
  }

  /** Queued GPU/CPU-fallback classifier inference for one frame. */
  async probabilitiesAsync(task: string,
                           frame: SensorFrame): Promise<Float64Array | null> {
    const model = this.models.get(task);
    if (model === undefined) {
      return null;
    }
    if (this.gpu === null) {
      return this.probabilities(task, frame);
    }
    const results = await this.gpu.inferMlp(task,
      [featuresFromFrame(frame)]);
    return Float64Array.from(results[0] ?? []);
  }

  has(task: string): boolean {
    return this.models.has(task);
  }

  tasks(): readonly string[] {
    return [...this.models.keys()];
  }

  /** Frozen classifier probabilities for a task at inference time
   *  (features = measured runtime channels only). */
  probabilities(task: string, frame: SensorFrame): Float64Array | null {
    const model = this.models.get(task);
    if (model === undefined) {
      return null;
    }
    return Float64Array.from(
      model.predictProbabilities(featuresFromFrame(frame)));
  }

  model(task: string): MlpClassifier | null {
    return this.models.get(task) ?? null;
  }

  checkpoint(): PretrainedModelEntry[] {
    return this.entries.map((entry) => ({
      ...entry,
      snapshot: {
        ...entry.snapshot,
        labels: [...entry.snapshot.labels],
        w1: entry.snapshot.w1.map((row) => [...row]),
        b1: [...entry.snapshot.b1],
        w2: entry.snapshot.w2.map((row) => [...row]),
        b2: [...entry.snapshot.b2],
      },
    }));
  }

  toJSON(): { schema: string; entries: PretrainedModelEntry[] } {
    return { schema: "pretrained-brain/1", entries: this.checkpoint() };
  }

  static fromJSON(json: { schema?: string;
                          entries: readonly PretrainedModelEntry[] }):
    PretrainedBrain {
    if (json.schema !== undefined && json.schema !== "pretrained-brain/1") {
      throw new Error(`pretrained-brain: unsupported schema ${json.schema}`);
    }
    return new PretrainedBrain(json.entries);
  }
}
