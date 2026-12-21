/**
 * Deterministic sensor fault injector (M11): delay, noise, dropout,
 * bias, and stuck channels for robustness campaigns.
 */
import { SensorFrame, type ChannelReading } from "./sensor-frame.js";
import { rngFromSeed } from "../core/seeded-rng.js";
import type { NumpyPcg64 } from "../../core/rng.js";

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
