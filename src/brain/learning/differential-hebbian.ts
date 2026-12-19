/**
 * Continuous differential-Hebbian baseline (gap closure for Appendix B.4
 * / STDP-06): a local rule on continuous activity and its derivative,
 * kept as a SEPARATE learning mode from pair-based STDP. Causal order
 * (x rises before y) yields positive update; anti-causal yields
 * negative; coincidence yields zero. Bounded weights.
 */
export interface DifferentialHebbianConfig {
  readonly learningRate: number;
  readonly minWeight: number;
  readonly maxWeight: number;
  readonly traceTauS: number;
  readonly dt: number;
}

interface PairState {
  weight: number;
  lastX: number;
  lastY: number;
  xTrace: number;
  yTrace: number;
}

export interface DifferentialUpdate {
  readonly key: string;
  readonly before: number;
  readonly after: number;
  readonly delta: number;
  readonly tick: number;
  readonly rule: string;
}

export class DifferentialHebbian {
  private readonly pairs = new Map<string, PairState>();
  readonly updates: DifferentialUpdate[] = [];

  constructor(readonly config: DifferentialHebbianConfig) {
    if (!(config.traceTauS > 0) || !(config.dt > 0)) {
      throw new Error("differential-hebbian: time constants must be positive");
    }
  }

  private state(key: string): PairState {
    let state = this.pairs.get(key);
    if (state === undefined) {
      state = { weight: 0.0, lastX: 0.0, lastY: 0.0,
        xTrace: 0.0, yTrace: 0.0 };
      this.pairs.set(key, state);
    }
    return state;
  }

  /**
   * One continuous sample update:
   *   dw = eta * (x * dy - y * dx) + trace leakage of recent activity.
   * Uses the new values against the previous sample's derivatives.
   */
  update(key: string, x: number, y: number, tick: number): number {
    const state = this.state(key);
    const decay = Math.exp(-this.config.dt / this.config.traceTauS);
    const dx = x - state.lastX;
    const dy = y - state.lastY;
    const causal = x * dy - y * dx;
    const delta = this.config.learningRate * causal;
    state.xTrace = decay * state.xTrace + x * this.config.dt;
    state.yTrace = decay * state.yTrace + y * this.config.dt;
    state.lastX = x;
    state.lastY = y;
    if (delta !== 0.0) {
      const before = state.weight;
      const after = Math.max(this.config.minWeight,
        Math.min(this.config.maxWeight, before + delta));
      state.weight = after;
      this.updates.push({
        key, before, after, delta: after - before, tick,
        rule: "differential-hebbian-v1",
      });
    }
    return state.weight;
  }

  weight(key: string): number {
    return this.pairs.get(key)?.weight ?? 0.0;
  }

  snapshot(): Array<[string, PairState]> {
    return [...this.pairs.entries()].map(([key, state]) =>
      [key, { ...state }]);
  }

  restore(snapshot: Array<[string, PairState]>): void {
    this.pairs.clear();
    for (const [key, state] of snapshot) {
      this.pairs.set(key, { ...state });
    }
  }
}
