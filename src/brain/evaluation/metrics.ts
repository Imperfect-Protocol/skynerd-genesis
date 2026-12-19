/**
 * Metrics and statistics (M10): mean, median and deterministic bootstrap
 * confidence intervals (seeded PCG64; no wall-clock dependence).
 */
import { rngFromSeed } from "../core/seeded-rng.js";
export { hashStable } from "../core/hash.js";

export interface ClassMetrics {
  readonly label: string;
  readonly precision: number;
  readonly recall: number;
  readonly f1: number;
  readonly support: number;
}

export interface ClassificationReport {
  readonly accuracy: number;
  readonly macroF1: number;
  readonly classes: readonly ClassMetrics[];
  readonly confusion: readonly (readonly number[])[];
  readonly calibrationError: number;
}

/**
 * Per-class precision/recall/F1, confusion matrix and expected
 * calibration error (ECE) over labelled samples.
 */
export function classificationMetrics(
  labels: readonly string[], truth: readonly number[],
  predicted: readonly number[], confidence?: readonly number[],
  calibrationBins: number = 10): ClassificationReport {
  const n = truth.length;
  if (predicted.length !== n
      || (confidence !== undefined && confidence.length !== n)) {
    throw new Error("classificationMetrics: length mismatch");
  }
  const k = labels.length;
  const confusion = Array.from({ length: k }, () => new Array<number>(k)
    .fill(0));
  for (let i = 0; i < n; i++) {
    const t = truth[i];
    const p = predicted[i];
    if (t < 0 || t >= k || p < 0 || p >= k) {
      throw new Error("classificationMetrics: class index out of range");
    }
    confusion[t][p] += 1;
  }
  let correct = 0;
  const classes: ClassMetrics[] = [];
  for (letIndex(labels)) {
    const c = letIndexResult;
    void c;
  }
  for (let c = 0; c < k; c++) {
    const tp = confusion[c][c];
    let rowSum = 0;
    let colSum = 0;
    for (let j = 0; j < k; j++) {
      rowSum += confusion[c][j];
      colSum += confusion[j][c];
    }
    correct += tp;
    const precision = colSum === 0 ? 0 : tp / colSum;
    const recall = rowSum === 0 ? 0 : tp / rowSum;
    const f1 = precision + recall === 0 ? 0
      : 2 * precision * recall / (precision + recall);
    classes.push({ label: labels[c], precision, recall, f1,
      support: rowSum });
  }
  const accuracy = n === 0 ? 0 : correct / n;
  const macroF1 = k === 0 ? 0
    : classes.reduce((sum, item) => sum + item.f1, 0) / k;
  let calibrationError = 0;
  if (confidence !== undefined && n > 0) {
    const binCounts = new Array<number>(calibrationBins).fill(0);
    const binConfidence = new Array<number>(calibrationBins).fill(0);
    const binCorrect = new Array<number>(calibrationBins).fill(0);
    for (let i = 0; i < n; i++) {
      const bin = Math.min(calibrationBins - 1,
        Math.floor(confidence[i] * calibrationBins));
      binCounts[bin] += 1;
      binConfidence[bin] += confidence[i];
      binCorrect[bin] += predicted[i] === truth[i] ? 1 : 0;
    }
    for (let b = 0; b < calibrationBins; b++) {
      if (binCounts[b] === 0) {
        continue;
      }
      const avgConfidence = binConfidence[b] / binCounts[b];
      const avgAccuracy = binCorrect[b] / binCounts[b];
      calibrationError += (binCounts[b] / n)
        * Math.abs(avgAccuracy - avgConfidence);
    }
  }
  return { accuracy, macroF1, classes, confusion, calibrationError };
}

export interface MetricSummary {
  readonly n: number;
  readonly mean: number;
  readonly median: number;
  readonly ciLow: number;
  readonly ciHigh: number;
}

export function summarize(values: readonly number[], seed: number = 1,
                         bootstrapSamples: number = 500): MetricSummary {
  const n = values.length;
  if (n === 0) {
    return { n: 0, mean: NaN, median: NaN, ciLow: NaN, ciHigh: NaN };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mean = values.reduce((sum, v) => sum + v, 0) / n;
  const median = n % 2 === 1 ? sorted[(n - 1) / 2]
    : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const rng = rngFromSeed(seed);
  const means = new Float64Array(bootstrapSamples);
  for (let b = 0; b < bootstrapSamples; b++) {
    let sum = 0.0;
    for (let i = 0; i < n; i++) {
      sum += values[Math.floor(rng.uniform() * n)];
    }
    means[b] = sum / n;
  }
  const sortedMeans = Array.from(means).sort((a, b) => a - b);
  const lowIndex = Math.floor(0.025 * (bootstrapSamples - 1));
  const highIndex = Math.ceil(0.975 * (bootstrapSamples - 1));
  return {
    n, mean, median,
    ciLow: sortedMeans[lowIndex],
    ciHigh: sortedMeans[highIndex],
  };
}


