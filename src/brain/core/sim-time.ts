/**
 * Deterministic simulation time (M1). The simulation clock is the ONLY
 * time base: integer ticks advanced at a fixed dt. Neural state, frame
 * ordering, staleness and every learning rule measure time here, never
 * wall-clock or GPU time.
 */

/** An integer simulation tick (must be a safe integer). */
export type SimTick = number;

export class SimTimeError extends Error {
  constructor(message: string) {
    super(`sim-time: ${message}`);
  }
}

/** Assert a value is a safe non-negative integer tick. */
export function assertTick(tick: SimTick): void {
  if (!Number.isSafeInteger(tick) || tick < 0) {
    throw new SimTimeError(`invalid tick ${tick}`);
  }
}

/** The monotonic clock every brain component shares. */
export class SimClock {
  private currentTick: SimTick = 0;

  constructor(readonly dt: number) {
    if (!(dt > 0.0) || !Number.isFinite(dt)) {
      throw new SimTimeError(`dt must be positive and finite, got ${dt}`);
    }
  }

  get tick(): SimTick {
    return this.currentTick;
  }

  /** Simulation seconds elapsed since the epoch of this clock. */
  get simTime(): number {
    return this.currentTick * this.dt;
  }

  advance(by: number = 1): void {
    if (!Number.isSafeInteger(by) || by <= 0) {
      throw new SimTimeError(`advance must be a positive integer, got ${by}`);
    }
    assertTick(this.currentTick + by);
    this.currentTick += by;
  }

  /** Elapsed simulation seconds between two ticks. */
  elapsed(from: SimTick, to: SimTick): number {
    assertTick(from);
    assertTick(to);
    return (to - from) * this.dt;
  }
}

/**
 * Frame ordering rules: frames must arrive in non-decreasing tick order;
 * a frame older than the newest observed tick is stale/out-of-order and
 * must be rejected, not silently accepted.
 */
export class FrameOrdering {
  private newestTick: SimTick = -1;

  /** Accept the next frame's tick, or throw on an out-of-order frame. */
  accept(tick: SimTick): void {
    assertTick(tick);
    if (tick < this.newestTick) {
      throw new SimTimeError(
        `out-of-order frame: tick ${tick} after ${this.newestTick}`);
    }
    this.newestTick = tick;
  }

  /** Whether a frame observed at `observedTick` is stale at `nowTick`. */
  static isStale(observedTick: SimTick, nowTick: SimTick,
                 maxAgeSeconds: number, dt: number): boolean {
    assertTick(observedTick);
    assertTick(nowTick);
    return (nowTick - observedTick) * dt > maxAgeSeconds;
  }

  /** Fail closed on a stale frame (throws SimTimeError). */
  static assertFresh(observedTick: SimTick, nowTick: SimTick,
                     maxAgeSeconds: number, dt: number): void {
    if (FrameOrdering.isStale(observedTick, nowTick, maxAgeSeconds, dt)) {
      throw new SimTimeError(
        `stale frame: observed at ${observedTick}, now ${nowTick}, `
        + `max age ${maxAgeSeconds}s`);
    }
  }

  reset(): void {
    this.newestTick = -1;
  }
}
