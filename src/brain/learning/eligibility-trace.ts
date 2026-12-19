/**
 * Eligibility traces (M9, ADR-006): sparse per-connection traces that
 * decay as exp(-dt_sim / tau) in SIMULATION time — never wall-clock.
 * Short and long time constants run side by side. A trace retains
 * signed timing evidence until a later outcome modulator expresses or
 * discards it.
 */
export interface EligibilityConfig {
  readonly shortTauS: number;
  readonly longTauS: number;
}

export interface TraceSample {
  readonly short: number;
  readonly long: number;
}

interface TraceEntry {
  short: number;
  long: number;
  lastTick: number;
}

export class EligibilityTrace {
  private readonly entries = new Map<string, TraceEntry>();
  private readonly decayShort: number;
  private readonly decayLong: number;

  constructor(readonly config: EligibilityConfig, readonly dt: number) {
    if (!(config.shortTauS > 0) || !(config.longTauS > 0)) {
      throw new Error("eligibility: time constants must be positive");
    }
    if (!(dt > 0)) {
      throw new Error("eligibility: dt must be positive");
    }
    this.decayShort = Math.exp(-dt / config.shortTauS);
    this.decayLong = Math.exp(-dt / config.longTauS);
  }

  /** Advance one tick's exponential decay for a stored entry. */
  private decay(entry: TraceEntry, tick: number): void {
    const steps = tick - entry.lastTick;
    if (steps <= 0) {
      return;
    }
    entry.short *= Math.pow(this.decayShort, steps);
    entry.long *= Math.pow(this.decayLong, steps);
    entry.lastTick = tick;
  }

  /** Add timing evidence to a connection's trace (no weight change). */
  increment(key: string, tick: number, amount: number = 1.0): void {
    let entry = this.entries.get(key);
    if (entry === undefined) {
      entry = { short: 0.0, long: 0.0, lastTick: tick };
      this.entries.set(key, entry);
    }
    this.decay(entry, tick);
    entry.short += amount;
    entry.long += amount;
  }

  /** Current decayed trace values at `tick`. */
  value(key: string, tick: number): TraceSample {
    const entry = this.entries.get(key);
    if (entry === undefined) {
      return { short: 0.0, long: 0.0 };
    }
    this.decay(entry, tick);
    return { short: entry.short, long: entry.long };
  }

  keys(): readonly string[] {
    return [...this.entries.keys()];
  }

  /** Decay-only tick for every stored trace (cheap, periodic). */
  advanceAll(tick: number): void {
    for (const entry of this.entries.values()) {
      this.decay(entry, tick);
    }
  }

  /** Drop traces whose decayed magnitude fell below the floor. */
  prune(tick: number, floor: number = 1e-6): number {
    let removed = 0;
    for (const [key, entry] of this.entries) {
      this.decay(entry, tick);
      if (Math.abs(entry.short) < floor && Math.abs(entry.long) < floor) {
        this.entries.delete(key);
        removed += 1;
      }
    }
    return removed;
  }

  snapshot(): Array<[string, TraceSample, number]> {
    return [...this.entries.entries()].map(([key, entry]) =>
      [key, { short: entry.short, long: entry.long }, entry.lastTick]);
  }

  restore(snapshot: Array<[string, TraceSample, number]>): void {
    this.entries.clear();
    for (const [key, sample, lastTick] of snapshot) {
      this.entries.set(key, { short: sample.short, long: sample.long,
        lastTick });
    }
  }
}
