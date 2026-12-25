/**
 * SensorFrame (M2): a versioned observation of the simulator, with raw
 * measured values preserved in their units/frames, per-channel validity,
 * confidence and source. Fields the simulator does not expose are
 * OMITTED (absent = invalid), never synthesised silently.
 *
 * Simulator-only truth (AeroDiag) travels in a separate TruthFrame —
 * labels/evaluation only, never a runtime tensor input.
 */
import { type EpisodeId, type FrameId, type SensorId, sensorId } from "../core/ids.js";
import { assertTick, type SimTick } from "../core/sim-time.js";

export const UNITS = {
  metres: "m",
  mps: "m/s",
  rad: "rad",
  radPerSec: "rad/s",
  rpm: "rpm",
  fraction: "1",
  newtons: "N",
  g: "g",
} as const;

export const FRAMES = {
  world: "world+z-up",
  body: "body+X-fwd+Y-right+Z-up",
  pilot: "pilot-force-pull-positive-push-negative",
  none: "none",
} as const;

export interface ChannelReading {
  readonly value: number;
  readonly valid: boolean;
  readonly unit: string;
  readonly frame: string;
  readonly confidence: number;
  readonly source: SensorId;
}

export class SensorFrameError extends Error {
  constructor(message: string) {
    super(`sensor-frame: ${message}`);
  }
}

/** Simulator-only truth — labels and evaluation, never inference input. */
export interface TruthFrame {
  readonly alphaRad: number;
  readonly sideslipRad: number;
  readonly qDyn: number;
  readonly liftCoefficient: number;
  readonly liftN: number;
  readonly dragN: number;
  readonly thrustN: number;
  readonly groundEffect: number;
}

export interface RawPlantState {
  readonly position: { readonly x: number; readonly y: number;
                       readonly z: number };
  readonly velocity: { readonly x: number; readonly y: number;
                       readonly z: number };
  /** Airspeed through the air mass (defaults to |velocity| for calm air). */
  readonly airspeed?: number;
  readonly headingRad: number;
  readonly groundTrackRad: number;
  readonly pitchRad: number;
  readonly bankRad: number;
  readonly rollRate: number;
  readonly pitchRate: number;
  readonly yawRate: number;
  readonly turnCoordinator: number;
  readonly actuatorPositions: ArrayLike<number>;
  readonly truth: TruthFrame;
}

export interface SensorFrameOptions {
  /** Expose AoA/sideslip/load as a clearly-labelled synthetic sensor
   *  channel (the simulator computes them internally but has no AoA
   *  sensor). Off by default. */
  readonly syntheticAerodynamicChannels?: boolean;
}

export const SENSOR_FRAME_SCHEMA = "sensor-frame/1";

export class SensorFrame {
  readonly schemaVersion = SENSOR_FRAME_SCHEMA;

  constructor(
    readonly episodeId: EpisodeId,
    readonly frameId: FrameId,
    readonly tick: SimTick,
    readonly dt: number,
    readonly readings: ReadonlyMap<string, ChannelReading>,
    readonly truth?: TruthFrame,
  ) {
    assertTick(tick);
    for (const [name, reading] of readings) {
      if (!Number.isFinite(reading.value) || !Number.isFinite(reading.confidence)
          || reading.confidence < 0.0 || reading.confidence > 1.0) {
        throw new SensorFrameError(`channel ${name} carries a non-finite `
          + `value or out-of-range confidence`);
      }
    }
  }

  /** Build the sensor frame from the simulator's raw plant state. */
  static fromPlant(episode: EpisodeId, frame: FrameId, tick: SimTick,
                   dt: number, state: RawPlantState,
                   options: SensorFrameOptions = {}): SensorFrame {
    const readings = new Map<string, ChannelReading>();
    const add = (name: string, value: number, unit: string, frameId: string,
                 source: string, valid = true, confidence = 1.0): void => {
      readings.set(name, { value, valid, unit, frame: frameId,
        confidence, source: sensorId(source) });
    };
    add("position_x", state.position.x, UNITS.metres, FRAMES.world, "sim:position");
    add("position_y", state.position.y, UNITS.metres, FRAMES.world, "sim:position");
    add("altitude", state.position.z, UNITS.metres, FRAMES.world, "sim:altitude");
    add("airspeed", state.airspeed ?? Math.hypot(state.velocity.x,
      state.velocity.y, state.velocity.z), UNITS.mps, FRAMES.world,
      "sim:airspeed");
    add("vertical_speed", state.velocity.z, UNITS.mps, FRAMES.world,
      "sim:vsi");
    add("heading", state.headingRad, UNITS.rad, FRAMES.world, "sim:heading");
    add("ground_track", state.groundTrackRad, UNITS.rad, FRAMES.world,
      "sim:ground-track");
    add("pitch", state.pitchRad, UNITS.rad, FRAMES.body, "sim:attitude");
    add("bank", state.bankRad, UNITS.rad, FRAMES.body, "sim:attitude");
    add("roll_rate", state.rollRate, UNITS.radPerSec, FRAMES.body,
      "sim:body-rates");
    add("pitch_rate", state.pitchRate, UNITS.radPerSec, FRAMES.body,
      "sim:body-rates");
    add("yaw_rate", state.yawRate, UNITS.radPerSec, FRAMES.body,
      "sim:body-rates");
    add("turn_coordinator", state.turnCoordinator, UNITS.fraction,
      FRAMES.body, "sim:turn-coordinator");
    add("throttle_position", state.actuatorPositions[3], UNITS.fraction,
      FRAMES.body, "sim:actuator-measured");
    add("aileron_position", state.actuatorPositions[0], UNITS.rad,
      FRAMES.body, "sim:actuator-measured");
    add("elevator_position", state.actuatorPositions[1], UNITS.rad,
      FRAMES.body, "sim:actuator-measured");
    add("rudder_position", state.actuatorPositions[2], UNITS.rad,
      FRAMES.body, "sim:actuator-measured");
    // The RPM gauge is a display synthesis of throttle (frozen simulator
    // behaviour) — labelled synthetic, not a measured engine channel.
    add("rpm", 700.0 + 2000.0 * state.actuatorPositions[3], UNITS.rpm,
      FRAMES.none, "synthetic:throttle-rpm");
    if (options.syntheticAerodynamicChannels === true) {
      add("aoa", state.truth.alphaRad, UNITS.rad, FRAMES.body,
        "synthetic:physics-truth-aoa");
      add("sideslip", state.truth.sideslipRad, UNITS.rad, FRAMES.body,
        "synthetic:physics-truth-sideslip");
      const weight = 1111.0 * 9.81;
      add("load_factor", state.truth.liftN / weight, UNITS.g, FRAMES.body,
        "synthetic:physics-truth-load");
    }
    // Absent by construction (never fabricated): control forces, force
    // rate, vibration, actuator rate/load/torque, navigation-fix quality.
    return new SensorFrame(episode, frame, tick, dt, readings, state.truth);
  }

  get(name: string): ChannelReading | undefined {
    return this.readings.get(name);
  }

  /** Whether the channel exists and is valid. Absent => false. */
  isValid(name: string): boolean {
    const reading = this.readings.get(name);
    return reading !== undefined && reading.valid;
  }

  value(name: string): number {
    const reading = this.readings.get(name);
    if (reading === undefined) {
      throw new SensorFrameError(`channel ${name} is absent`);
    }
    return reading.value;
  }

  /** Whether this frame is stale at `nowTick` for `maxAgeSeconds`. */
  isStaleAt(nowTick: SimTick, maxAgeSeconds: number): boolean {
    return (nowTick - this.tick) * this.dt > maxAgeSeconds;
  }

  /** JSON-safe plain object (Map becomes an array of [name, reading]). */
  toJSON(): unknown {
    return {
      schemaVersion: SENSOR_FRAME_SCHEMA,
      episodeId: this.episodeId,
      frameId: this.frameId,
      tick: this.tick,
      dt: this.dt,
      readings: [...this.readings.entries()],
      truth: this.truth,
    };
  }

  static fromJSON(json: {
    schemaVersion?: string;
    episodeId: string; frameId: string; tick: number; dt: number;
    readings: Array<[string, ChannelReading]>;
    truth?: TruthFrame;
  }): SensorFrame {
    if (json.schemaVersion !== undefined
        && json.schemaVersion !== SENSOR_FRAME_SCHEMA) {
      throw new SensorFrameError(
        `unsupported schema version ${json.schemaVersion}`);
    }
    const readings = new Map<string, ChannelReading>();
    for (const [name, reading] of json.readings) {
      readings.set(name, { ...reading, source: sensorId(reading.source) });
    }
    return new SensorFrame(json.episodeId as EpisodeId,
      json.frameId as FrameId, json.tick, json.dt, readings, json.truth);
  }
}
