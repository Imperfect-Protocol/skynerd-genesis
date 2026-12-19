/**
 * Reward-modulated Hebbian learning (M9): co-activity writes an
 * eligibility trace (no weight change); a later signed outcome modulator
 * expresses or discards it. Learning mode is explicit:
 *   off            — nothing is traced or changed
 *   shadow         — traces and proposed changes are logged; weights and
 *                    therefore forward outputs are untouched
 *   sim_experiment — eligible weights are updated inside bounds
 */
import {
  EligibilityTrace, type EligibilityConfig,
} from "./eligibility-trace.js";
import {
  WeightStore, type WeightBounds, type WeightUpdate,
} from "./weight-store.js";
import { type ModelVersion, modelVersion } from "../core/ids.js";

export type HebbianMode = "off" | "shadow" | "sim_experiment";

export interface HebbianConfig {
  readonly learningRate: number;
  readonly eligibility: EligibilityConfig;
  readonly bounds: WeightBounds;
  readonly dt: number;
  readonly tauSelect: "short" | "long";
}

export class RewardModulatedHebbian {
  readonly store: WeightStore;
  readonly trace: EligibilityTrace;
  /** Applied weight updates (sim_experiment mode). */
  readonly updates: WeightUpdate[] = [];
  /** Proposed weight updates (shadow mode) — never applied. */
  readonly proposed: WeightUpdate[] = [];

  constructor(readonly config: HebbianConfig, public mode: HebbianMode,
              version: ModelVersion = modelVersion("hebbian-v1")) {
    this.store = new WeightStore(config.bounds, version);
    this.trace = new EligibilityTrace(config.eligibility, config.dt);
  }

  /** Connection key for a source -> target feature pair. */
  static keyOf(source: string, target: string): string {
    return `${source}->${target}`;
  }

  /** Co-activity creates/increments eligibility; never changes weight. */
  coactivate(source: string, target: string, tick: number,
             amount: number = 1.0): string {
    const key = RewardModulatedHebbian.keyOf(source, target);
    if (this.mode !== "off") {
      this.trace.increment(key, tick, amount);
    }
    return key;
  }

  /** Apply a signed outcome modulator to eligible traces. */
  applyModulator(modulator: number, tick: number,
                 keys?: readonly string[]): WeightUpdate[] {
    if (this.mode === "off" || modulator === 0.0) {
      return [];
    }
    const targets = keys ?? this.trace.keys();
    const applied: WeightUpdate[] = [];
    for (const key of targets) {
      const sample = this.trace.value(key, tick);
      const eligibility = this.config.tauSelect === "long"
        ? sample.long : sample.short;
      if (eligibility === 0.0) {
        continue;
      }
      const before = this.store.get(key);
      const delta = this.config.learningRate * modulator * eligibility;
      const after = Math.max(this.config.bounds.minWeight,
        Math.min(this.config.bounds.maxWeight, before + delta));
      const update: WeightUpdate = {
        key, before, after, delta: after - before, tick, modulator,
        eligibility, rule: `hebbian-v1:${this.config.tauSelect}`,
      };
      if (this.mode === "shadow") {
        this.proposed.push(update);
      } else {
        this.store.set(key, after);
        this.updates.push(update);
      }
      applied.push(update);
    }
    return applied;
  }

  /** Save/load exact weights and traces (checkpoint/revert). */
  snapshot(): {
    version: string; mode: HebbianMode;
    weights: ReturnType<WeightStore["snapshot"]>;
    traces: ReturnType<EligibilityTrace["snapshot"]>;
  } {
    return {
      version: this.store.version, mode: this.mode,
      weights: this.store.snapshot(), traces: this.trace.snapshot(),
    };
  }

  restore(snapshot: ReturnType<RewardModulatedHebbian["snapshot"]>): void {
    this.store.restore(snapshot.weights);
    this.trace.restore(snapshot.traces);
  }
}
