/**
 * Sparse associative weight store (M9): named connections between
 * stable feature IDs, bounded weights, exact snapshot/restore with a
 * model version. No dense Cartesian tensor is ever materialised.
 */
import { type ModelVersion, modelVersion } from "../core/ids.js";

export interface WeightBounds {
  readonly minWeight: number;
  readonly maxWeight: number;
  readonly initialWeight: number;
}

export interface WeightSnapshot {
  readonly version: string;
  readonly bounds: WeightBounds;
  readonly weights: Array<[string, number]>;
}

export interface WeightUpdate {
  readonly key: string;
  readonly before: number;
  readonly after: number;
  readonly delta: number;
  readonly tick: number;
  readonly modulator: number;
  readonly eligibility: number;
  readonly rule: string;
}

export class WeightStore {
  private readonly weights = new Map<string, number>();
  readonly version: ModelVersion;

  constructor(readonly bounds: WeightBounds,
              version: ModelVersion = modelVersion("weights-v1")) {
    if (!(bounds.minWeight < bounds.maxWeight)) {
      throw new Error("weight-store: minWeight must be below maxWeight");
    }
    if (bounds.initialWeight < bounds.minWeight
        || bounds.initialWeight > bounds.maxWeight) {
      throw new Error("weight-store: initialWeight outside bounds");
    }
    this.version = version;
  }

  get(key: string): number {
    return this.weights.get(key) ?? this.bounds.initialWeight;
  }

  has(key: string): boolean {
    return this.weights.has(key);
  }

  set(key: string, value: number): number {
    const clamped = Math.max(this.bounds.minWeight,
      Math.min(this.bounds.maxWeight, value));
    this.weights.set(key, clamped);
    return clamped;
  }

  /** Apply a delta, clamping to bounds; returns the clamped new weight. */
  add(key: string, delta: number): number {
    return this.set(key, this.get(key) + delta);
  }

  get size(): number {
    return this.weights.size;
  }

  keys(): readonly string[] {
    return [...this.weights.keys()];
  }

  snapshot(): WeightSnapshot {
    return {
      version: this.version,
      bounds: { ...this.bounds },
      weights: [...this.weights.entries()],
    };
  }

  restore(snapshot: WeightSnapshot): void {
    if (snapshot.version !== this.version) {
      throw new Error(`weight-store: snapshot version `
        + `${snapshot.version} != ${this.version}`);
    }
    this.weights.clear();
    for (const [key, value] of snapshot.weights) {
      this.weights.set(key, value);
    }
  }
}
