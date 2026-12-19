/**
 * Hybrid backprop / gradient-modulated Hebbian regression.
 *
 * The ordinary backprop term follows dL/dy. The local Hebbian term uses
 * the same error as its third factor: pre-synaptic activity × post-
 * synaptic activity × the backprop descent direction. Thus Hebbian
 * plasticity reinforces the error-correcting pathway instead of drifting
 * on unmodulated co-activity. Outputs are tanh-bounded by default;
 * residual lesson models may use linear outputs because their skip
 * connection already supplies the physical operating point. Batch Adam
 * and the online update share the same gradient/Hebbian rule.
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

/** A skip-connected regressor for small 20 ms transitions. The caller
 *  supplies the residual base (previous controls or current perception);
 *  the network learns only the correction. */
export class ResidualMlpRegressor {
  constructor(readonly model: HybridMlpRegressor) {}

  predict(features: readonly number[], residual: readonly number[]): number[] {
    const output = this.model.predict(features);
    return output.map((value, index) => value + residual[index]);
  }

  outputError(features: readonly number[], residual: readonly number[],
              target: readonly number[]): number[] {
    return this.model.outputError(features,
      target.map((value, index) => value - residual[index]));
  }

  inputError(features: readonly number[], dOutput: readonly number[]): number[] {
    return this.model.inputError(features, dOutput);
  }

  trainBatchWithOutputErrors(
    entries: readonly { features: readonly number[]; dOutput: readonly number[] }[],
    config: HybridTrainConfig,
  ): void {
    this.model.trainBatchWithOutputErrors(entries, config);
  }

  trainWithOutputError(dOutput: readonly number[], learningRate: number,
                       features: readonly number[], hebbianRate = 0.0): void {
    this.model.trainWithOutputError(dOutput, learningRate, features, hebbianRate);
  }
}

export class HybridMlpRegressor {
  private readonly w1: Float64Array;
  private readonly b1: Float64Array;
  private readonly w2: Float64Array;
  private readonly b2: Float64Array;
  private readonly mW1: Float64Array;
  private readonly vW1: Float64Array;
  private readonly mB1: Float64Array;
  private readonly vB1: Float64Array;
  private readonly mW2: Float64Array;
  private readonly vW2: Float64Array;
  private readonly mB2: Float64Array;
  private readonly vB2: Float64Array;
  private adamStep = 0;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  private readonly boundedOutput: boolean;

  constructor(inputSize: number, hiddenSize: number, outputSize: number,
              seed: number = 1, views?: MlpWeightViews,
              initialize: boolean = true, boundedOutput: boolean = true,
              zeroOutput: boolean = false) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    this.boundedOutput = boundedOutput;
    this.w1 = views?.w1 ?? new Float64Array(hiddenSize * inputSize);
    this.b1 = views?.b1 ?? new Float64Array(hiddenSize);
    this.w2 = views?.w2 ?? new Float64Array(outputSize * hiddenSize);
    this.b2 = views?.b2 ?? new Float64Array(outputSize);
    this.mW1 = new Float64Array(hiddenSize * inputSize);
    this.vW1 = new Float64Array(hiddenSize * inputSize);
    this.mB1 = new Float64Array(hiddenSize);
    this.vB1 = new Float64Array(hiddenSize);
    this.mW2 = new Float64Array(outputSize * hiddenSize);
    this.vW2 = new Float64Array(outputSize * hiddenSize);
    this.mB2 = new Float64Array(outputSize);
    this.vB2 = new Float64Array(outputSize);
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
    if (zeroOutput) {
      this.w2.fill(0.0);
      this.b2.fill(0.0);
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
      output[c] = this.boundedOutput ? Math.tanh(sum) : sum;
    }
    return { hidden, output };
  }

  predict(features: readonly number[]): number[] {
    return this.forward(features).output;
  }

  /** dL/d(pre-activation output) for mean squared regression error. */
  outputError(features: readonly number[], target: readonly number[]): number[] {
    const output = this.forward(features).output;
    return output.map((value, index) => (value - target[index])
      * (this.boundedOutput ? 1.0 - value * value : 1.0));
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

  private applyAdam(values: Float64Array, gradients: Float64Array,
                    first: Float64Array, second: Float64Array,
                    learningRate: number, step: number): void {
    const beta1 = 0.9;
    const beta2 = 0.999;
    const correction1 = 1.0 - beta1 ** step;
    const correction2 = 1.0 - beta2 ** step;
    for (let index = 0; index < values.length; index++) {
      const gradient = gradients[index];
      first[index] = beta1 * first[index] + (1.0 - beta1) * gradient;
      second[index] = beta2 * second[index]
        + (1.0 - beta2) * gradient * gradient;
      const estimate = first[index] / correction1;
      const variance = second[index] / correction2;
      values[index] = bounded(values[index] - learningRate * estimate
        / (Math.sqrt(variance) + 1e-8));
    }
  }

  /** Batch version of the hybrid rule. Adam handles the correlated flight
   *  frames; the averaged local Hebbian term is applied beside it. */
  trainBatchWithOutputErrors(
    entries: readonly { features: readonly number[]; dOutput: readonly number[] }[],
    config: HybridTrainConfig,
  ): void {
    if (entries.length === 0) {
      return;
    }
    const gW1 = new Float64Array(this.w1.length);
    const gB1 = new Float64Array(this.b1.length);
    const gW2 = new Float64Array(this.w2.length);
    const gB2 = new Float64Array(this.b2.length);
    const hW1 = new Float64Array(this.w1.length);
    const hW2 = new Float64Array(this.w2.length);
    for (const entry of entries) {
      const { hidden, output } = this.forward(entry.features);
      const dPre = new Array<number>(this.hiddenSize).fill(0.0);
      for (let h = 0; h < this.hiddenSize; h++) {
        let dHidden = 0.0;
        for (let c = 0; c < this.outputSize; c++) {
          dHidden += entry.dOutput[c] * this.w2[c * this.hiddenSize + h];
        }
        dPre[h] = dHidden * (1.0 - hidden[h] * hidden[h]);
      }
      for (let c = 0; c < this.outputSize; c++) {
        const gradient = entry.dOutput[c];
        gB2[c] += gradient;
        for (let h = 0; h < this.hiddenSize; h++) {
          const index = c * this.hiddenSize + h;
          gW2[index] += gradient * hidden[h];
          hW2[index] += -gradient * hidden[h] * output[c];
        }
      }
      for (let h = 0; h < this.hiddenSize; h++) {
        gB1[h] += dPre[h];
        for (let i = 0; i < this.inputSize; i++) {
          const index = h * this.inputSize + i;
          gW1[index] += dPre[h] * entry.features[i];
          hW1[index] += -dPre[h] * entry.features[i] * hidden[h];
        }
      }
    }
    const scale = 1.0 / entries.length;
    for (const gradient of [gW1, gB1, gW2, gB2, hW1, hW2]) {
      for (let index = 0; index < gradient.length; index++) {
        gradient[index] *= scale;
      }
    }
    this.adamStep += 1;
    this.applyAdam(this.w1, gW1, this.mW1, this.vW1,
      config.learningRate, this.adamStep);
    this.applyAdam(this.b1, gB1, this.mB1, this.vB1,
      config.learningRate, this.adamStep);
    this.applyAdam(this.w2, gW2, this.mW2, this.vW2,
      config.learningRate, this.adamStep);
    this.applyAdam(this.b2, gB2, this.mB2, this.vB2,
      config.learningRate, this.adamStep);
    for (let index = 0; index < this.w1.length; index++) {
      this.w1[index] = bounded(this.w1[index] + config.hebbianRate * hW1[index]);
    }
    for (let index = 0; index < this.w2.length; index++) {
      this.w2[index] = bounded(this.w2[index] + config.hebbianRate * hW2[index]);
    }
  }

  trainBatch(samples: readonly RegressionSample[], config: HybridTrainConfig): void {
    const epochs = config.epochs ?? 1;
    for (let epoch = 0; epoch < epochs; epoch++) {
      this.trainBatchWithOutputErrors(samples.map((sample) => ({
        features: sample.features,
        dOutput: this.outputError(sample.features, sample.target),
      })), config);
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
