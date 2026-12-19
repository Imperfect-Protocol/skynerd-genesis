/**
 * Metrics and statistics (M10): mean, median and deterministic bootstrap
 * confidence intervals (seeded PCG64; no wall-clock dependence).
 */
import { rngFromSeed } from "../core/seeded-rng.js";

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

/** Deterministic FNV-1a 64-bit hash of a stable JSON string. */
export function hashStable(value: unknown): string {
  const text = JSON.stringify(value, (_key, item) => {
    if (item !== null && typeof item === "object" && !Array.isArray(item)) {
      const ordered: Record<string, unknown> = {};
      for (const key of Object.keys(item).sort()) {
        ordered[key] = (item as Record<string, unknown>)[key];
      }
      return ordered;
    }
    return item;
  });
  let hash = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = (1n << 64n) - 1n;
  for (let i = 0; i < text.length; i++) {
    hash ^= BigInt(text.charCodeAt(i));
    hash = (hash * prime) & mask;
  }
  return hash.toString(16).padStart(16, "0");
}
