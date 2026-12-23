/**
 * Force-input / impulse servo.
 *
 * The brain outputs a FORCE demand, never an absolute lever position.
 * Zero force holds the current lever (no spring to neutral); a pull
 * force integrates the lever up at the bounded rate, and only an
 * opposite force moves it back. External disturbances (wind/tactile
 * feedback moving the yoke) change the lever position without a servo
 * command; the next tactile delta makes the brain issue a correcting
 * force.
 */
export interface ImpulseServoConfig {
  /** Mechanical lever limits per output channel. */
  readonly limits: readonly (readonly [number, number])[];
  readonly maxSurfaceRateRadS: number;
  readonly maxThrottleRatePerS: number;
  readonly throttleChannel?: number;
}

export class ImpulseServo {
  private readonly positions: Float64Array;
  private readonly limits: readonly (readonly [number, number])[];
  private readonly throttleChannel: number;

  constructor(readonly config: ImpulseServoConfig,
              initial?: ArrayLike<number>) {
    if (!(config.maxSurfaceRateRadS > 0)
        || !(config.maxThrottleRatePerS > 0)) {
      throw new Error("impulse-servo: rates must be positive");
    }
    this.limits = config.limits.map(([low, high]) => {
      if (!(low < high)) {
        throw new Error("impulse-servo: invalid limits");
      }
      return [low, high] as const;
    });
    this.throttleChannel = config.throttleChannel
      ?? this.limits.length - 1;
    this.positions = new Float64Array(this.limits.length);
    this.setLevers(initial ?? new Float64Array(this.limits.length));
  }

  get channelCount(): number {
    return this.limits.length;
  }

  /** Current lever positions (copy). */
  get levers(): Float64Array {
    return Float64Array.from(this.positions);
  }

  position(channel: number): number {
    return this.positions[channel] ?? 0.0;
  }

  private rateOf(channel: number,
                 rates?: { readonly surface?: number;
                           readonly throttle?: number }): number {
    if (channel === this.throttleChannel) {
      return rates?.throttle ?? this.config.maxThrottleRatePerS;
    }
    return rates?.surface ?? this.config.maxSurfaceRateRadS;
  }

  /** Apply a force demand in [-1, 1] for `dt` seconds. Zero force is a
   *  hold: the lever stays exactly where it is. Optional per-call rates
   *  let a phase (e.g. an untaught entry) use the same hand speed as the
   *  instructor demonstration. */
  step(force: ArrayLike<number>, dt: number,
       rates?: { readonly surface?: number;
                 readonly throttle?: number }): Float64Array {
    if (!(dt > 0) || !Number.isFinite(dt)) {
      throw new Error("impulse-servo: dt must be positive");
    }
    for (let channel = 0; channel < this.positions.length; channel++) {
      const demand = Math.max(-1.0, Math.min(1.0, force[channel] ?? 0.0));
      if (demand === 0.0) {
        continue;
      }
      const delta = demand * this.rateOf(channel, rates) * dt;
      this.setChannel(channel, this.positions[channel] + delta);
    }
    return Float64Array.from(this.positions);
  }

  /** External lever movement (wind / tactile disturbance). */
  disturb(delta: ArrayLike<number>): Float64Array {
    for (let channel = 0; channel < this.positions.length; channel++) {
      this.setChannel(channel, this.positions[channel] + (delta[channel] ?? 0));
    }
    return Float64Array.from(this.positions);
  }

  setLevers(values: ArrayLike<number>): Float64Array {
    for (let channel = 0; channel < this.positions.length; channel++) {
      this.setChannel(channel, values[channel] ?? 0.0);
    }
    return Float64Array.from(this.positions);
  }

  reset(initial?: ArrayLike<number>): void {
    this.setLevers(initial ?? new Float64Array(this.positions.length));
  }

  private setChannel(channel: number, value: number): void {
    const [low, high] = this.limits[channel];
    this.positions[channel] = Math.max(low, Math.min(high, value));
  }
}
