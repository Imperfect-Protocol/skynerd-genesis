/**
 * Learned Servo map (gap closure for plan §2.1 step 7 / §5.5): the ONLY
 * place learned weights may influence simulated control outputs, and
 * only in `sim_experiment` mode. Off/shadow modes never alter outputs.
 * The learned bias is bounded and still passes through the deterministic
 * envelope/rate clamps afterwards.
 */
import { type WeightStore } from "./weight-store.js";
import { type HebbianMode } from "./reward-modulated-hebbian.js";

export interface LearnedServoMapConfig {
  /** Blend gain toward the learned target class (0..1]. */
  readonly gain: number;
  /** Maximum absolute change of a normalized demand. */
  readonly maxAbsDelta: number;
}

export class LearnedServoMap {
  constructor(readonly store: WeightStore, readonly mode: HebbianMode,
              readonly config: LearnedServoMapConfig) {}

  /**
   * Expected target class index from context feature keys using the
   * weighted average of learned associations to the target axis's
   * classes. Returns null when there is no learned evidence or when the
   * mode is not sim_experiment.
   */
  expectedClass(targetAxis: string, classCount: number,
                contextKeys: readonly string[]): number | null {
    if (this.mode !== "sim_experiment") {
      return null;
    }
    let numerator = 0.0;
    let denominator = 0.0;
    for (const source of contextKeys) {
      for (let c = 0; c < classCount; c++) {
        const weight = this.store.get(`${source}->${targetAxis}.${c}`);
        numerator += weight * c;
        denominator += Math.abs(weight);
      }
    }
    if (denominator < 1e-9) {
      return null;
    }
    return Math.max(0, Math.min(classCount - 1, numerator / denominator));
  }

  /**
   * Blend a normalized demand toward the learned class target, bounded
   * by gain and maxAbsDelta. Returns the original demand when no
   * learned evidence exists.
   */
  applyDemand(currentNormalized: number, expectedClass: number | null,
              classCount: number, low: number, high: number): number {
    if (expectedClass === null) {
      return currentNormalized;
    }
    const target = low + (high - low)
      * (expectedClass / Math.max(1, classCount - 1));
    const delta = Math.max(-this.config.maxAbsDelta,
      Math.min(this.config.maxAbsDelta,
        (target - currentNormalized) * this.config.gain));
    return Math.max(low, Math.min(high, currentNormalized + delta));
  }
}
