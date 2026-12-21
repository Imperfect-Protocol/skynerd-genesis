/**
 * Deterministic actuator fault injector (M11): lag, saturation,
 * reversed, and stuck control channels for robustness campaigns.
 */
import { SURFACE_LIMITS } from "../../physics/surfaces.js";

export interface ActuatorFaultConfig {
  /** Command smoothing in [0,1]; 1 = no lag. */
  readonly lagAlpha?: number;
  /** Saturation fraction of channel range in (0,1]; 1 = none. */
  readonly maxCommandFraction?: number;
  readonly stuckChannels?: readonly number[];
  readonly reversedChannels?: readonly number[];
}

export class ActuatorFaultInjector {
  private previous: Float64Array | null = null;
  private readonly stuckValues = new Map<number, number>();

  constructor(readonly config: ActuatorFaultConfig) {}

  get isFault(): boolean {
    return (this.config.stuckChannels?.length ?? 0) > 0
      || (this.config.reversedChannels?.length ?? 0) > 0;
  }

  apply(command: ArrayLike<number>): Float64Array {
    const out = new Float64Array(4);
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      let value = command[channel];
      if (this.config.reversedChannels?.includes(channel) === true) {
        value = channel === 3 ? 1.0 - value : -value;
      }
      const fraction = this.config.maxCommandFraction ?? 1.0;
      if (fraction < 1.0) {
        if (channel === 3) {
          value = Math.min(value, fraction);
        } else {
          const limit = high * fraction;
          value = Math.max(-limit, Math.min(limit, value));
        }
      }
      const alpha = this.config.lagAlpha ?? 1.0;
      if (this.previous !== null && alpha < 1.0) {
        value = this.previous[channel]
          + (value - this.previous[channel]) * alpha;
      }
      if (this.config.stuckChannels?.includes(channel) === true) {
        if (!this.stuckValues.has(channel)) {
          this.stuckValues.set(channel, value);
        }
        value = this.stuckValues.get(channel)!;
      }
      out[channel] = Math.max(low, Math.min(high, value));
    }
    this.previous = out;
    return out;
  }
}
