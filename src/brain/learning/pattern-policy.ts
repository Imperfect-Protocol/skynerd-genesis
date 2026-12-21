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
  /** Error magnitude above which a sample is a mistake event. */
  readonly mistakeThreshold?: number;
  /** Hebbian punishment strength on mistake events. */
  readonly mistakeRate?: number;
}

export interface PatternMistakeConfig {
  /** Backprop error magnitude sets the update quantity; Hebbian pairing
   *  sets the direction: desired outcome fires, mistaken outcome is
   *  depressed. */
  readonly learningRate: number;
  /** Only samples whose absolute error exceeds this are punished. */
  readonly threshold: number;
  readonly epochs?: number;
}

export interface PatternPolicySnapshot {
  readonly version: "pattern-policy/1";
  readonly inputSize: number;
  readonly outputSize: number;
  readonly elementCount: number;
  readonly weights: readonly (readonly number[])[];
  readonly biases: readonly (readonly number[])[];
}

// Deltified features are small (differences scaled into [-1, 1]), so the
// linear banks need large coefficients to reconstruct the physical lever.
const WEIGHT_LIMIT = 4096.0;

function bounded(value: number): number {
  return Math.max(-WEIGHT_LIMIT, Math.min(WEIGHT_LIMIT, value));
}

/** Gaussian elimination with partial pivoting for a small dense system. */
function solveLinearSystem(matrix: Float64Array, n: number,
                           rhs: Float64Array): Float64Array {
  for (let column = 0; column < n; column++) {
    let pivot = column;
    let best = Math.abs(matrix[column * n + column]);
    for (let row = column + 1; row < n; row++) {
      const value = Math.abs(matrix[row * n + column]);
      if (value > best) {
        best = value;
        pivot = row;
      }
    }
    if (best < 1e-12) {
      continue;
    }
    if (pivot !== column) {
      for (let c = column; c < n; c++) {
        const swap = matrix[column * n + c];
        matrix[column * n + c] = matrix[pivot * n + c];
        matrix[pivot * n + c] = swap;
      }
      const swap = rhs[column];
      rhs[column] = rhs[pivot];
      rhs[pivot] = swap;
    }
    const pivotValue = matrix[column * n + column];
    for (let row = column + 1; row < n; row++) {
      const factor = matrix[row * n + column] / pivotValue;
      if (factor === 0.0) {
        continue;
      }
      for (let c = column; c < n; c++) {
        matrix[row * n + c] -= factor * matrix[column * n + c];
      }
      rhs[row] -= factor * rhs[column];
    }
  }
  const solution = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = rhs[row];
    for (let column = row + 1; column < n; column++) {
      sum -= matrix[row * n + column] * solution[column];
    }
    const pivot = matrix[row * n + row];
    solution[row] = Math.abs(pivot) < 1e-12 ? 0.0 : sum / pivot;
  }
  return solution;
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

  snapshot(): PatternPolicySnapshot {
    return {
      version: "pattern-policy/1",
      inputSize: this.inputSize,
      outputSize: this.outputSize,
      elementCount: this.elementCount,
      weights: this.weights.map((w) => Array.from(w)),
      biases: this.biases.map((b) => Array.from(b)),
    };
  }

  restore(snapshot: PatternPolicySnapshot): void {
    if (snapshot.version !== "pattern-policy/1"
        || snapshot.inputSize !== this.inputSize
        || snapshot.outputSize !== this.outputSize
        || snapshot.elementCount !== this.elementCount) {
      throw new Error("pattern-policy: snapshot shape/version mismatch");
    }
    for (let element = 0; element < this.elementCount; element++) {
      this.weights[element].set(snapshot.weights[element]);
      this.biases[element].set(snapshot.biases[element]);
    }
  }

  static fromSnapshot(snapshot: PatternPolicySnapshot,
                      seed: number = 1): PatternPolicy {
    const policy = new PatternPolicy(snapshot.inputSize,
      snapshot.outputSize, snapshot.elementCount, seed);
    policy.restore(snapshot);
    return policy;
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
    const mistakeThreshold = config.mistakeThreshold ?? Infinity;
    const mistakeRate = config.mistakeRate ?? 0.0;
    for (let epoch = 0; epoch < config.epochs; epoch++) {
      const gW = this.weights.map((w) => new Float64Array(w.length));
      const gB = this.biases.map((b) => new Float64Array(b.length));
      const hW = this.weights.map((w) => new Float64Array(w.length));
      const pW = this.weights.map((w) => new Float64Array(w.length));
      const mistakeCounts = new Uint32Array(this.elementCount);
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
          const deltaSignal = entry.target[c] - output[c];
          const isMistake = mistakeRate > 0
            && Math.abs(deltaSignal) > mistakeThreshold;
          if (isMistake) {
            mistakeCounts[bank] += 1;
          }
          // Base local term: gradient-modulated Hebbian descent using
          // activity magnitude so negative outputs keep the same direction.
          const post = Math.abs(output[c]);
          // Mistake pairing: an active delta feature (e.g. VSI below goal
          // while climbing) wires together with the outcome action that
          // should fire (pull the yoke); the mistaken firing is punished.
          const desiredPost = entry.target[c];
          const mistakenPost = isMistake ? output[c] : 0.0;
          for (let i = 0; i < this.inputSize; i++) {
            const index = c * this.inputSize + i;
            const feature = entry.features[i];
            gW[bank][index] += gradient * feature;
            hW[bank][index] += -gradient * feature * post;
            if (isMistake) {
              pW[bank][index] += feature * (desiredPost - mistakenPost);
            }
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
        const mistakeScale = mistakeCounts[element] > 0
          ? 1.0 / mistakeCounts[element] : 0.0;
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
            // Backprop sets the quantity; mistake-gated Hebbian punishes
            // only the samples whose error crossed the threshold.
            const punish = mistakeRate * pW[element][index] * mistakeScale;
            w[index] = bounded(w[index] - backprop + hebbian + punish);
          }
        }
      }
    }
  }

  /** Solve the batch least-squares objective exactly per element bank.
   *  This is the zero-gradient solution of the same backprop objective;
   *  it is used for fast initial fits before on-policy self-run rounds. */
  fitLeastSquares(entries: readonly PatternTrainEntry[],
                  ridge: number = 1e-8): void {
    if (entries.length === 0) {
      return;
    }
    const n = this.inputSize + 1;
    const normal = new Map<number, Float64Array>();
    const rhs = new Map<number, Float64Array>();
    const counts = new Uint32Array(this.elementCount);
    for (const entry of entries) {
      const bank = this.bank(entry.elementId);
      counts[bank] += 1;
      let matrix = normal.get(bank);
      if (matrix === undefined) {
        matrix = new Float64Array(n * n);
        normal.set(bank, matrix);
        rhs.set(bank, new Float64Array(this.outputSize * n));
      }
      const target = rhs.get(bank)!;
      for (let row = 0; row < n; row++) {
        const left = row < this.inputSize ? entry.features[row] : 1.0;
        for (let column = row; column < n; column++) {
          const right = column < this.inputSize ? entry.features[column] : 1.0;
          matrix[row * n + column] += left * right;
        }
        for (let output = 0; output < this.outputSize; output++) {
          target[output * n + row] += left * (entry.target[output] ?? 0.0);
        }
      }
    }
    for (const [bank, matrix] of normal) {
      for (let row = 0; row < n; row++) {
        for (let column = 0; column < row; column++) {
          matrix[row * n + column] = matrix[column * n + row];
        }
        matrix[row * n + row] += ridge;
      }
      const target = rhs.get(bank)!;
      const weights = this.weights[bank];
      const biases = this.biases[bank];
      for (let output = 0; output < this.outputSize; output++) {
        const solution = solveLinearSystem(
          Float64Array.from(matrix), n,
          Float64Array.from(target.subarray(output * n, (output + 1) * n)));
        for (let index = 0; index < this.inputSize; index++) {
          weights[output * this.inputSize + index] = bounded(solution[index]);
        }
        biases[output] = bounded(solution[this.inputSize]);
      }
    }
    this.mW.forEach((values) => values.fill(0.0));
    this.vW.forEach((values) => values.fill(0.0));
    this.mB.forEach((values) => values.fill(0.0));
    this.vB.forEach((values) => values.fill(0.0));
    this.adamStep = 0;
  }

  /** Mistake-only Hebbian correction: active delta features are paired
   *  with the desired outcome action, and the mistaken firing is
   *  depressed. The backprop error supplies the quantity. */
  trainMistakes(entries: readonly PatternTrainEntry[],
                config: PatternMistakeConfig): void {
    const threshold = config.threshold;
    const epochs = Math.max(1, Math.floor(config.epochs ?? 1));
    for (let epoch = 0; epoch < epochs; epoch++) {
      const gW = this.weights.map((w) => new Float64Array(w.length));
      const gB = this.biases.map((b) => new Float64Array(b.length));
      const mistakeCounts = new Uint32Array(this.elementCount);
      let mistakes = 0;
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
        let bankMistake = false;
        for (let c = 0; c < this.outputSize; c++) {
          const delta = entry.target[c] - output[c];
          if (Math.abs(delta) <= threshold) {
            continue;
          }
          bankMistake = true;
          mistakes += 1;
          // Hebbian pair with the desired action; anti-Hebbian depression
          // of the action that mistakenly fired.
          const pair = entry.target[c];
          const punish = output[c];
          for (let i = 0; i < this.inputSize; i++) {
            const feature = entry.features[i];
            gW[bank][c * this.inputSize + i]
              += feature * (pair - punish);
          }
          gB[bank][c] += delta;
        }
        if (bankMistake) {
          mistakeCounts[bank] += 1;
        }
      }
      if (mistakes === 0) {
        break;
      }
      for (let element = 0; element < this.elementCount; element++) {
        const count = mistakeCounts[element];
        if (count === 0) {
          continue;
        }
        const scale = 1.0 / count;
        const w = this.weights[element];
        const b = this.biases[element];
        for (let c = 0; c < this.outputSize; c++) {
          b[c] = bounded(b[c] + config.learningRate * gB[element][c] * scale);
          for (let i = 0; i < this.inputSize; i++) {
            const index = c * this.inputSize + i;
            w[index] = bounded(w[index]
              + config.learningRate * gW[element][index] * scale);
          }
        }
      }
    }
  }
}
