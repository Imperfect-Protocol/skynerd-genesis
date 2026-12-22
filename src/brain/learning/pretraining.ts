/**
 * Frozen Stage A MLP classifier used by the pretrained brain.
 * Features come only from measured runtime sensor channels — never from
 * simulator truth fields.
 */
import { rngFromSeed } from "../core/seeded-rng.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import {
  classificationMetrics, type ClassificationReport,
} from "../evaluation/metrics.js";

export const FEATURE_CHANNELS = [
  "pitch", "bank", "roll_rate", "pitch_rate", "yaw_rate", "airspeed",
  "vertical_speed", "altitude",
] as const;

export interface LabelledSample {
  readonly episode: string;
  readonly features: readonly number[];
  readonly label: number;
}

const FEATURE_SCALES: Record<string, number> = {
  pitch: 0.35, bank: 0.7, roll_rate: 2.0, pitch_rate: 1.0, yaw_rate: 1.0,
  airspeed: 40.0, vertical_speed: 8.0, altitude: 2000.0,
};

/** Inference features for a frame — measured runtime channels ONLY
 *  (never AoA truth, never force channels that are not sensed). */
export function featuresFromFrame(frame: SensorFrame): number[] {
  return FEATURE_CHANNELS.map((name) => frame.isValid(name)
    ? frame.value(name) / FEATURE_SCALES[name] : 0.0);
}

/** Raw matrix storage. When all four views point into one
 *  SharedArrayBuffer, several workers train the SAME weights with no
 *  locks and no Atomics — the deliberate data race of the boot threads. */
export interface MlpWeightViews {
  readonly w1: Float64Array;
  readonly b1: Float64Array;
  readonly w2: Float64Array;
  readonly b2: Float64Array;
}

export interface MlpSnapshot {
  readonly version: string;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly labels: readonly string[];
  readonly w1: number[][];
  readonly b1: number[];
  readonly w2: number[][];
  readonly b2: number[];
  readonly metadata: {
    readonly datasetVersion: string;
    readonly labelVersion: string;
    readonly profileVersion: string;
    readonly modelVersion: string;
  };
}

export interface TrainConfig {
  readonly hiddenSize: number;
  readonly epochs: number;
  readonly learningRate: number;
  readonly seed: number;
  readonly modelVersion?: string;
  /** Optional throttled progress callback (1-based sample within an epoch). */
  readonly onSample?: (sample: number, total: number) => void;
}

export class MlpClassifier {
  private readonly w1: Float64Array;
  private readonly b1: Float64Array;
  private readonly w2: Float64Array;
  private readonly b2: Float64Array;
  private frozen = false;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly labels: readonly string[];
  readonly metadata: MlpSnapshot["metadata"];

  /** `views` may be backed by a SharedArrayBuffer; pass `initialize=false`
   *  in every worker after the host has seeded the one shared buffer. */
  constructor(inputSize: number, hiddenSize: number, labels: readonly string[],
              metadata: MlpSnapshot["metadata"], seed: number = 1,
              views?: MlpWeightViews, initialize: boolean = true) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = labels.length;
    this.labels = labels;
    this.metadata = metadata;
    this.w1 = views?.w1 ?? new Float64Array(hiddenSize * inputSize);
    this.b1 = views?.b1 ?? new Float64Array(hiddenSize);
    this.w2 = views?.w2 ?? new Float64Array(labels.length * hiddenSize);
    this.b2 = views?.b2 ?? new Float64Array(labels.length);
    if (!initialize) {
      return;
    }
    const rng = rngFromSeed(seed);
    const scale = (size: number): number => Math.sqrt(2.0 / size);
    for (let h = 0; h < hiddenSize; h++) {
      for (let i = 0; i < inputSize; i++) {
        this.w1[h * inputSize + i] = (rng.uniform() * 2 - 1)
          * scale(inputSize);
      }
      this.b1[h] = 0.0;
    }
    for (let c = 0; c < labels.length; c++) {
      for (let h = 0; h < hiddenSize; h++) {
        this.w2[c * hiddenSize + h] = (rng.uniform() * 2 - 1)
          * scale(hiddenSize);
      }
      this.b2[c] = 0.0;
    }
  }

  /** Forward pass; returns softmax probabilities. */
  predictProbabilities(features: readonly number[]): number[] {
    const hidden = this.hiddenActivations(features);
    const logits = new Array<number>(this.outputSize);
    for (let c = 0; c < this.outputSize; c++) {
      let sum = this.b2[c];
      for (let h = 0; h < this.hiddenSize; h++) {
        sum += this.w2[c * this.hiddenSize + h] * hidden[h];
      }
      logits[c] = sum;
    }
    const max = Math.max(...logits);
    const exps = logits.map((value) => Math.exp(value - max));
    const total = exps.reduce((sum, value) => sum + value, 0);
    return exps.map((value) => value / total);
  }

  predict(features: readonly number[]): number {
    const probs = this.predictProbabilities(features);
    return probs.indexOf(Math.max(...probs));
  }

  private hiddenActivations(features: readonly number[]): number[] {
    const hidden = new Array<number>(this.hiddenSize);
    for (let h = 0; h < this.hiddenSize; h++) {
      let sum = this.b1[h];
      for (let i = 0; i < this.inputSize; i++) {
        sum += this.w1[h * this.inputSize + i] * features[i];
      }
      hidden[h] = Math.tanh(sum);
    }
    return hidden;
  }

  train(samples: readonly LabelledSample[], config: TrainConfig): void {
    if (this.frozen) {
      throw new Error("pretraining: classifier is frozen");
    }
    for (let epoch = 0; epoch < config.epochs; epoch++) {
      for (let sampleIndex = 0; sampleIndex < samples.length; sampleIndex++) {
        const sample = samples[sampleIndex];
        if (config.onSample !== undefined
            && (sampleIndex % 50 === 0
              || sampleIndex === samples.length - 1)) {
          config.onSample(sampleIndex + 1, samples.length);
        }
        const hidden = this.hiddenActivations(sample.features);
        const logits = new Array<number>(this.outputSize);
        for (let c = 0; c < this.outputSize; c++) {
          let sum = this.b2[c];
          for (let h = 0; h < this.hiddenSize; h++) {
            sum += this.w2[c * this.hiddenSize + h] * hidden[h];
          }
          logits[c] = sum;
        }
        const max = Math.max(...logits);
        const exps = logits.map((value) => Math.exp(value - max));
        const total = exps.reduce((sum, value) => sum + value, 0);
        const probs = exps.map((value) => value / total);
        const dLogits = probs.map((prob, c) =>
          prob - (c === sample.label ? 1 : 0));
        const dHidden = new Array<number>(this.hiddenSize).fill(0);
        for (let c = 0; c < this.outputSize; c++) {
          for (let h = 0; h < this.hiddenSize; h++) {
            dHidden[h] += dLogits[c] * this.w2[c * this.hiddenSize + h];
            this.w2[c * this.hiddenSize + h] -= config.learningRate
              * dLogits[c] * hidden[h];
          }
          this.b2[c] -= config.learningRate * dLogits[c];
        }
        for (let h = 0; h < this.hiddenSize; h++) {
          const dPre = dHidden[h] * (1.0 - hidden[h] * hidden[h]);
          for (let i = 0; i < this.inputSize; i++) {
            this.w1[h * this.inputSize + i] -= config.learningRate
              * dPre * sample.features[i];
          }
          this.b1[h] -= config.learningRate * dPre;
        }
      }
    }
  }

  /** dL/dlogits for a labelled sample — the error `train` backprops.
   *  A trusted upstream stage can turn a known downstream outcome into
   *  this gradient signal for its own weights. */
  outputError(features: readonly number[], label: number): number[] {
    const probs = this.predictProbabilities(features);
    return probs.map((prob, classIndex) =>
      prob - (classIndex === label ? 1 : 0));
  }

  /** Propagate an output error back to this module's inputs — the
   *  trusted intermediate target for the preceding stage. */
  inputError(features: readonly number[],
             dLogits: readonly number[]): number[] {
    const hidden = this.hiddenActivations(features);
    const dInput = new Array<number>(this.inputSize).fill(0.0);
    for (let h = 0; h < this.hiddenSize; h++) {
      let dHidden = 0.0;
      for (let c = 0; c < this.outputSize; c++) {
        dHidden += dLogits[c] * this.w2[c * this.hiddenSize + h];
      }
      dHidden *= 1.0 - hidden[h] * hidden[h];
      for (let i = 0; i < this.inputSize; i++) {
        dInput[i] += dHidden * this.w1[h * this.inputSize + i];
      }
    }
    return dInput;
  }

  /** Backprop from a downstream-supplied output error: this module keeps
   *  its own local error AND receives the error arriving from after it. */
  trainWithOutputError(dLogits: readonly number[], learningRate: number,
                       features: readonly number[]): void {
    if (this.frozen) {
      throw new Error("pretraining: classifier is frozen");
    }
    const hidden = this.hiddenActivations(features);
    const dHidden = new Array<number>(this.hiddenSize).fill(0.0);
    for (let c = 0; c < this.outputSize; c++) {
      for (let h = 0; h < this.hiddenSize; h++) {
        dHidden[h] += dLogits[c] * this.w2[c * this.hiddenSize + h];
        this.w2[c * this.hiddenSize + h] -= learningRate
          * dLogits[c] * hidden[h];
      }
      this.b2[c] -= learningRate * dLogits[c];
    }
    for (let h = 0; h < this.hiddenSize; h++) {
      const dPre = dHidden[h] * (1.0 - hidden[h] * hidden[h]);
      for (let i = 0; i < this.inputSize; i++) {
        this.w1[h * this.inputSize + i] -= learningRate * dPre * features[i];
      }
      this.b1[h] -= learningRate * dPre;
    }
  }

  evaluate(samples: readonly LabelledSample[]): ClassificationReport {
    const truth = samples.map((sample) => sample.label);
    const predicted: number[] = [];
    const confidence: number[] = [];
    for (const sample of samples) {
      const probs = this.predictProbabilities(sample.features);
      const best = probs.indexOf(Math.max(...probs));
      predicted.push(best);
      confidence.push(probs[best]);
    }
    return classificationMetrics(this.labels, truth, predicted, confidence);
  }

  /** Freeze the checkpoint (no further training). */
  freeze(): void {
    this.frozen = true;
  }

  get isFrozen(): boolean {
    return this.frozen;
  }

  snapshot(): MlpSnapshot {
    const rows = (flat: Float64Array, width: number, height: number): number[][] =>
      Array.from({ length: height }, (_, index) =>
        Array.from(flat.subarray(index * width, (index + 1) * width)));
    return {
      version: this.metadata.modelVersion,
      inputSize: this.inputSize,
      hiddenSize: this.hiddenSize,
      outputSize: this.outputSize,
      labels: [...this.labels],
      w1: rows(this.w1, this.inputSize, this.hiddenSize),
      b1: Array.from(this.b1),
      w2: rows(this.w2, this.hiddenSize, this.outputSize),
      b2: Array.from(this.b2),
      metadata: { ...this.metadata },
    };
  }

  static restore(snapshot: MlpSnapshot): MlpClassifier {
    const model = new MlpClassifier(snapshot.inputSize,
      snapshot.hiddenSize, snapshot.labels, snapshot.metadata, 1,
      undefined, false);
    snapshot.w1.forEach((row, h) => row.forEach((value, i) => {
      model.w1[h * snapshot.inputSize + i] = value;
    }));
    snapshot.b1.forEach((value, h) => { model.b1[h] = value; });
    snapshot.w2.forEach((row, c) => row.forEach((value, h) => {
      model.w2[c * snapshot.hiddenSize + h] = value;
    }));
    snapshot.b2.forEach((value, c) => { model.b2[c] = value; });
    model.freeze();
    return model;
  }
}
