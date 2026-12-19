/**
 * Element-gated pattern policy.
 *
 * Each lesson is already mission-conditioned (one policy per lesson).
 * Inside a lesson, the maneuver element selects a small linear bank of
 * proportional control relationships: instrument readings, current yoke/
 * rudder, and reference errors -> four lever commands. The bank is trained
 * with backprop plus a gradient-modulated local Hebbian term (ADR-008).
 *
 * This is pattern learning, not trajectory playback: the feature vector
 * contains no sample index and the output is not a residual of the
 * instructor's previous lever position.
 */
import { rngFromSeed } from "../core/seeded-rng.js";

export interface PatternTrainEntry {
  readonly features: readonly number[];
  readonly elementId: number;
  readonly target: readonly number[];
  /** Optional downstream constraint gradient (dynamics -> controls). */
  readonly extraGradient?: readonly number[];
}

export interface PatternTrainConfig {
  readonly learningRate: number;
  readonly hebbianRate: number;
  readonly epochs: number;
  readonly primaryWeight?: number;
}

const WEIGHT_LIMIT = 8.0;

function bounded(value: number): number {
  return Math.max(-WEIGHT_LIMIT, Math.min(WEIGHT_LIMIT, value));
}

export class PatternPolicy {
  private readonly weights: Float64Array[];
  private readonly biases: Float64Array[];
  private readonly mW: Float64Array[];
  private readonly vW: Float64Array[];
  private readonly mB: Float64Array[];
  private readonly vB: Float64Array[];
  private adamStep = 0;
  readonly inputSize: number;
  readonly outputSize: number;
  readonly elementCount: number;

  constructor(inputSize: number, outputSize: number, elementCount: number,
              seed: number = 1) {
    this.inputSize = inputSize;
    this.outputSize = outputSize;
    this.elementCount = elementCount;
    this.weights = [];
    this.biases = [];
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];
    const rng = rngFromSeed(seed);
    const scale = Math.sqrt(2.0 / Math.max(1, inputSize));
    for (let element = 0; element < elementCount; element++) {
      const w = new Float64Array(outputSize * inputSize);
      for (let index = 0; index < w.length; index++) {
        w[index] = (rng.uniform() * 2 - 1) * scale;
      }
      this.weights.push(w);
      this.biases.push(new Float64Array(outputSize));
      this.mW.push(new Float64Array(w.length));
      this.vW.push(new Float64Array(w.length));
      this.mB.push(new Float64Array(outputSize));
      this.vB.push(new Float64Array(outputSize));
    }
  }

  private bank(elementId: number): number {
    return Math.max(0, Math.min(this.elementCount - 1, elementId));
  }

  predict(features: readonly number[], elementId: number): number[] {
    const bank = this.bank(elementId);
    const w = this.weights[bank];
    const b = this.biases[bank];
    const output = new Array<number>(this.outputSize);
    for (let c = 0; c < this.outputSize; c++) {
      let sum = b[c];
      for (let i = 0; i < this.inputSize; i++) {
        sum += w[c * this.inputSize + i] * features[i];
      }
      output[c] = sum;
    }
    return output;
  }

  outputError(features: readonly number[], elementId: number,
              target: readonly number[]): number[] {
    const predicted = this.predict(features, elementId);
    return predicted.map((value, index) => value - target[index]);
  }

  inputError(features: readonly number[], elementId: number,
             dOutput: readonly number[]): number[] {
    const w = this.weights[this.bank(elementId)];
    const dInput = new Array<number>(this.inputSize).fill(0.0);
    for (let c = 0; c < this.outputSize; c++) {
      for (let i = 0; i < this.inputSize; i++) {
        dInput[i] += dOutput[c] * w[c * this.inputSize + i];
      }
    }
    return dInput;
  }

  /** Batch Adam + averaged local Hebbian update, gated per element. */
  trainBatch(entries: readonly PatternTrainEntry[],
             config: PatternTrainConfig): void {
    if (entries.length === 0) {
      return;
    }
    const counts = new Uint32Array(this.elementCount);
    for (const entry of entries) {
      counts[this.bank(entry.elementId)] += 1;
    }
    for (let epoch = 0; epoch < config.epochs; epoch++) {
      const gW = this.weights.map((w) => new Float64Array(w.length));
      const gB = this.biases.map((b) => new Float64Array(b.length));
      const hW = this.weights.map((w) => new Float64Array(w.length));
      for (const entry of entries) {
        const bank = this.bank(entry.elementId);
        const w = this.weights[bank];
        const b = this.biases[bank];
        const output = new Array<number>(this.outputSize);
        for (let c = 0; c < this.outputSize; c++) {
          let sum = b[c];
          for (let i = 0; i < this.inputSize; i++) {
            sum += w[c * this.inputSize + i] * entry.features[i];
          }
          output[c] = sum;
        }
        for (let c = 0; c < this.outputSize; c++) {
          const gradient = (output[c] - entry.target[c])
            * (config.primaryWeight ?? 1.0)
            + (entry.extraGradient?.[c] ?? 0.0);
          gB[bank][c] += gradient;
          for (let i = 0; i < this.inputSize; i++) {
            const index = c * this.inputSize + i;
            gW[bank][index] += gradient * entry.features[i];
            hW[bank][index] += -gradient * entry.features[i] * output[c];
          }
        }
      }
      this.adamStep += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const correction1 = 1.0 - beta1 ** this.adamStep;
      const correction2 = 1.0 - beta2 ** this.adamStep;
      for (let element = 0; element < this.elementCount; element++) {
        if (counts[element] === 0) {
          continue;
        }
        const scale = 1.0 / counts[element];
        const w = this.weights[element];
        const b = this.biases[element];
        for (let c = 0; c < this.outputSize; c++) {
          const gb = gB[element][c] * scale;
          this.mB[element][c] = beta1 * this.mB[element][c]
            + (1.0 - beta1) * gb;
          this.vB[element][c] = beta2 * this.vB[element][c]
            + (1.0 - beta2) * gb * gb;
          const mb = this.mB[element][c] / correction1;
          const vb = this.vB[element][c] / correction2;
          b[c] = bounded(b[c] - config.learningRate * mb
            / (Math.sqrt(vb) + 1e-8));
          for (let i = 0; i < this.inputSize; i++) {
            const index = c * this.inputSize + i;
            const g = gW[element][index] * scale;
            this.mW[element][index] = beta1 * this.mW[element][index]
              + (1.0 - beta1) * g;
            this.vW[element][index] = beta2 * this.vW[element][index]
              + (1.0 - beta2) * g * g;
            const mw = this.mW[element][index] / correction1;
            const vw = this.vW[element][index] / correction2;
            const backprop = config.learningRate * mw
              / (Math.sqrt(vw) + 1e-8);
            const hebbian = config.hebbianRate * hW[element][index] * scale;
            w[index] = bounded(w[index] - backprop + hebbian);
          }
        }
      }
    }
  }
}
