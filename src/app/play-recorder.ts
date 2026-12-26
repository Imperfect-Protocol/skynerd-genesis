/**
 * Play session telemetry — recorded at the physics tick (100 Hz) so a
 * flight can be inspected offline after the user flies it.
 *
 * Pure observation: the recorder holds numbers, never writes to controls
 * or physics. Bounded capacity keeps a long session inside browser memory;
 * `drainFrom` lets a caller collect new rows incrementally without gaps.
 */

export interface PlaySample {
  /** Monotonic sample index (1-based). */
  readonly seq: number;
  /** Seconds into the current attempt. */
  readonly t: number;
  readonly lesson: string;
  readonly element: string;
  /** Commanded lever targets [aileron, elevator, rudder, throttle]. */
  readonly cmd: readonly number[];
  /** Physical actuator positions [aileron, elevator, rudder, throttle]. */
  readonly pos: readonly number[];
  /** World position [x, y, z] (metres, +Z up). */
  readonly p: readonly number[];
  /** World velocity [x, y, z] (m/s). */
  readonly v: readonly number[];
  /** Deck attitude [pitch, bank, heading] (rad). */
  readonly att: readonly number[];
  /** Body angular rates [p, q, r] (rad/s). */
  readonly rates: readonly number[];
  /** Indicated airspeed, angle of attack, sideslip, altitude (SI). */
  readonly asi: number;
  readonly alpha: number;
  readonly beta: number;
  readonly alt: number;
  /** Local AoA of each lifting surface, keyed by name. */
  readonly aoa: Readonly<Record<string, number>>;
  /** Stall flags for the same surfaces (1 = stalled). */
  readonly stall: Readonly<Record<string, number>>;
  /** Player key directions per channel (-1/0/+1) and elevator trim (rad). */
  readonly dirs: readonly number[] | null;
  readonly trim: number | null;
  /** Flap selector detent (0..3), actual flap degrees, and main-wheel
   *  brake pressures (0..1). */
  readonly flapSelector: number;
  readonly flapPositionDeg: number;
  readonly brakeLeft: number;
  readonly brakeRight: number;
}

export type PlaySampleInput = Omit<PlaySample, "seq">;

export class PlayRecorder {
  private readonly rows: PlaySample[] = [];
  private nextSeq = 1;
  private lost = 0;

  constructor(readonly capacity: number = 60000) {}

  get count(): number {
    return this.rows.length;
  }

  get lastSeq(): number {
    return this.nextSeq - 1;
  }

  get dropped(): number {
    return this.lost;
  }

  /** Append one physics-tick observation. */
  sample(input: PlaySampleInput): void {
    if (this.rows.length >= this.capacity) {
      this.rows.shift();
      this.lost += 1;
    }
    this.rows.push({ seq: this.nextSeq++, ...input });
  }

  /** Return all samples with seq > afterSeq, up to `limit`. */
  drainFrom(afterSeq: number, limit: number = 5000): {
    readonly rows: readonly PlaySample[];
    readonly lastSeq: number;
    readonly dropped: number;
  } {
    const start = Math.max(0, afterSeq - (this.rows[0]?.seq ?? 1) + 1);
    return {
      rows: this.rows.slice(start, start + limit),
      lastSeq: this.lastSeq,
      dropped: this.lost,
    };
  }

  /** Discard collected samples and reset sequence numbering. */
  clear(): void {
    this.rows.length = 0;
    this.nextSeq = 1;
    this.lost = 0;
  }
}
