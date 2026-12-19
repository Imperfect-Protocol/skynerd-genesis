/**
 * Hybrid backprop / gradient-modulated Hebbian regression.
 *
 * The ordinary backprop term follows dL/dy. The local Hebbian term uses
 * the same error as its third factor: pre-synaptic activity × post-
 * synaptic activity × the backprop descent direction. Thus Hebbian
 * plasticity reinforces the error-correcting pathway instead of drifting
 * on unmodulated co-activity. All outputs are tanh-bounded normalized
 * values, which makes the four control levers and the perception vector
 * share one stable regression surface.
 */
import { rngFromSeed } from "../core/seeded-rng.js";
import { type MlpWeightViews } from "./pretraining.js";

export interface RegressionSample {
  readonly episode: string;
  readonly features: readonly number[];
  readonly target: readonly number[];
}

export interface RegressionReport {
  readonly mse: number;
  readonly rmse: number;
  /** 1 - RMSE, clamped to [0, 1], for the boot table's common scale. */
  readonly accuracy: number;
  readonly samples: number;
}

export interface HybridTrainConfig {
  readonly learningRate: number;
  /** Strength of the local error-modulated Hebbian term. */
  readonly hebbianRate: number;
  readonly epochs?: number;
}

const WEIGHT_LIMIT = 8.0;

function bounded(value: number): number {
  return Math.max(-WEIGHT_LIMIT, Math.min(WEIGHT_LIMIT, value));
}

export class HybridMlpRegressor {
  private readonly w1: Float64Array;
  private readonly b1: Float64Array;
  private readonly w2: Float64Array;
  private readonly b2: Float64Array;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;

  constructor(inputSize: number, hiddenSize: number, outputSize: number,
              seed: number = 1, views?: MlpWeightViews,
              initialize: boolean = true) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    this.w1 = views?.w1 ?? new Float64Array(hiddenSize * inputSize);
    this.b1 = views?.b1 ?? new Float64Array(hiddenSize);
    this.w2 = views?.w2 ?? new Float64Array(outputSize * hiddenSize);
    this.b2 = views?.b2 ?? new Float64Array(outputSize);
    if (!initialize) {
      return;
    }
    const rng = rngFromSeed(seed);
    const inputScale = Math.sqrt(2.0 / inputSize);
    const outputScale = Math.sqrt(2.0 / hiddenSize);
    for (let h = 0; h < hiddenSize; h++) {
      for (let i = 0; i < inputSize; i++) {
        this.w1[h * inputSize + i] = (rng.uniform() * 2 - 1) * inputScale;
      }
    }
    for (let c = 0; c < outputSize; c++) {
      for (let h = 0; h < hiddenSize; h++) {
        this.w2[c * hiddenSize + h] = (rng.uniform() * 2 - 1) * outputScale;
      }
    }
  }

  private forward(features: readonly number[]):
    { hidden: number[]; output: number[] } {
    const hidden = new Array<number>(this.hiddenSize);
    for (let h = 0; h < this.hiddenSize; h++) {
      let sum = this.b1[h];
      for (let i = 0; i < this.inputSize; i++) {
        sum += this.w1[h * this.inputSize + i] * features[i];
      }
      hidden[h] = Math.tanh(sum);
    }
    const output = new Array<number>(this.outputSize);
    for (let c = 0; c < this.outputSize; c++) {
      let sum = this.b2[c];
      for (let h = 0; h < this.hiddenSize; h++) {
        sum += this.w2[c * this.hiddenSize + h] * hidden[h];
      }
      output[c] = Math.tanh(sum);
    }
    return { hidden, output };
  }

  predict(features: readonly number[]): number[] {
    return this.forward(features).output;
  }

  /** dL/d(pre-activation output) for mean squared regression error. */
  outputError(features: readonly number[], target: readonly number[]): number[] {
    const output = this.forward(features).output;
    return output.map((value, index) =>
      (value - target[index]) * (1.0 - value * value));
  }

  /** Propagate an output gradient to this module's input vector. */
  inputError(features: readonly number[], dOutput: readonly number[]): number[] {
    const hidden = this.forward(features).hidden;
    const dInput = new Array<number>(this.inputSize).fill(0.0);
    for (let h = 0; h < this.hiddenSize; h++) {
      let dHidden = 0.0;
      for (let c = 0; c < this.outputSize; c++) {
        dHidden += dOutput[c] * this.w2[c * this.hiddenSize + h];
      }
      const dPre = dHidden * (1.0 - hidden[h] * hidden[h]);
      for (let i = 0; i < this.inputSize; i++) {
        dInput[i] += dPre * this.w1[h * this.inputSize + i];
      }
    }
    return dInput;
  }

  /**
   * Apply one hybrid update. `dOutput` is the backprop gradient; the
   * Hebbian term is its local, activity-weighted descent modulation.
   */
  trainWithOutputError(dOutput: readonly number[], learningRate: number,
                       features: readonly number[], hebbianRate = 0.0): void {
    const { hidden, output } = this.forward(features);
    const dPre = new Array<number>(this.hiddenSize).fill(0.0);
    for (let h = 0; h < this.hiddenSize; h++) {
      let dHidden = 0.0;
      for (let c = 0; c < this.outputSize; c++) {
        dHidden += dOutput[c] * this.w2[c * this.hiddenSize + h];
      }
      dPre[h] = dHidden * (1.0 - hidden[h] * hidden[h]);
    }
    for (let c = 0; c < this.outputSize; c++) {
      const descent = -dOutput[c];
      for (let h = 0; h < this.hiddenSize; h++) {
        const index = c * this.hiddenSize + h;
        const backprop = learningRate * descent * hidden[h];
        const hebbian = hebbianRate * descent * hidden[h] * output[c];
        this.w2[index] = bounded(this.w2[index] + backprop + hebbian);
      }
      this.b2[c] = bounded(this.b2[c] + learningRate * descent);
    }
    for (let h = 0; h < this.hiddenSize; h++) {
      const descent = -dPre[h];
      for (let i = 0; i < this.inputSize; i++) {
        const index = h * this.inputSize + i;
        const backprop = learningRate * descent * features[i];
        const hebbian = hebbianRate * descent * features[i] * hidden[h];
        this.w1[index] = bounded(this.w1[index] + backprop + hebbian);
      }
      this.b1[h] = bounded(this.b1[h] + learningRate * descent);
    }
  }

  train(samples: readonly RegressionSample[], config: HybridTrainConfig): void {
    const epochs = config.epochs ?? 1;
    for (let epoch = 0; epoch < epochs; epoch++) {
      for (const sample of samples) {
        const error = this.outputError(sample.features, sample.target);
        this.trainWithOutputError(error, config.learningRate,
          sample.features, config.hebbianRate);
      }
    }
  }

  evaluate(samples: readonly RegressionSample[]): RegressionReport {
    if (samples.length === 0) {
      return { mse: 0.0, rmse: 0.0, accuracy: 0.0, samples: 0 };
    }
    let squared = 0.0;
    let count = 0;
    for (const sample of samples) {
      const predicted = this.predict(sample.features);
      for (let index = 0; index < predicted.length; index++) {
        const error = predicted[index] - sample.target[index];
        squared += error * error;
        count += 1;
      }
    }
    const mse = count === 0 ? 0.0 : squared / count;
    const rmse = Math.sqrt(mse);
    return { mse, rmse, accuracy: Math.max(0.0, 1.0 - rmse),
      samples: samples.length };
  }
}
