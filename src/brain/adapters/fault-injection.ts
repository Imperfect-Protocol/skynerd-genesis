/**
 * Fault injection layer (M11): explicit, deterministic sensor and
 * actuator faults for robustness testing. This is a TEST/CAMPAIGN layer,
 * never part of the nominal runtime path; every fault is configured and
 * reproducible from a seed.
 */
import { SensorFrame, type ChannelReading }
  from "./sensor-frame.js";
import { rngFromSeed } from "../core/seeded-rng.js";
import { SURFACE_LIMITS } from "../../physics/surfaces.js";
import { type NumpyPcg64 } from "../../core/rng.js";

export interface SensorFaultConfig {
  readonly seed: number;
  readonly noiseSigma?: number;
  readonly delayTicks?: number;
  readonly dropoutProbability?: number;
  readonly bias?: Readonly<Record<string, number>>;
  readonly stuckChannels?: readonly string[];
}

export class SensorFaultInjector {
  private readonly rng: NumpyPcg64;
  private readonly queue: SensorFrame[] = [];
  private readonly stuckValues = new Map<string, number>();

  constructor(readonly config: SensorFaultConfig) {
    this.rng = rngFromSeed(config.seed);
  }

  apply(frame: SensorFrame): SensorFrame {
    const delay = config_delay(this.config);
    let source = frame;
    if (delay > 0) {
      this.queue.push(frame);
      if (this.queue.length > delay) {
        source = this.queue.shift()!;
      }
    }
    const readings = new Map<string, ChannelReading>();
    for (const [name, reading] of source.readings) {
      let value = reading.value;
      let valid = reading.valid;
      const bias = this.config.bias?.[name];
      if (bias !== undefined) {
        value += bias;
      }
      if (this.config.stuckChannels?.includes(name) === true) {
        if (!this.stuckValues.has(name)) {
          this.stuckValues.set(name, value);
        }
        value = this.stuckValues.get(name)!;
      }
      if ((this.config.noiseSigma ?? 0) > 0 && valid) {
        const u1 = Math.max(1e-12, this.rng.uniform());
        const u2 = this.rng.uniform();
        value += this.config.noiseSigma! * Math.sqrt(-2.0 * Math.log(u1))
          * Math.cos(2.0 * Math.PI * u2);
      }
      if ((this.config.dropoutProbability ?? 0) > 0
          && this.rng.uniform() < this.config.dropoutProbability!) {
        valid = false;
      }
      readings.set(name, {
        ...reading, value, valid,
        confidence: valid ? reading.confidence : 0.0,
      });
    }
    return new SensorFrame(source.episodeId, source.frameId, source.tick,
      source.dt, readings, source.truth);
  }
}

function config_delay(config: SensorFaultConfig): number {
  return Math.max(0, Math.floor(config.delayTicks ?? 0));
}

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
