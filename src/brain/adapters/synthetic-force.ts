/**
 * Synthetic control-force fixture (M3, ADR-003): builds clearly-labelled
 * synthetic force channels onto a SensorFrame for UNIT/INTEGRATION TESTS
 * ONLY. The simulator has no force sensor model; this is never wired into
 * the live adapter by default, and every channel's source says
 * "synthetic:control-force-fixture".
 */
import { sensorId } from "../core/ids.js";
import { SensorFrame, type ChannelReading, UNITS, FRAMES }
  from "./sensor-frame.js";

export interface SyntheticForceSample {
  readonly pitchForceN: number;   // pull positive / push negative
  readonly rollForceN: number;    // right positive
  readonly rudderForceN: number;  // right positive
  readonly vibrationCue?: number; // 0..4
  readonly source?: number;       // 0..2
}

/** Return a copy of `frame` with synthetic force channels attached. */
export function withSyntheticForces(frame: SensorFrame,
                                    sample: SyntheticForceSample): SensorFrame {
  const readings = new Map<string, ChannelReading>(frame.readings);
  const add = (name: string, value: number, unit: string): void => {
    readings.set(name, {
      value, valid: true, unit, frame: FRAMES.pilot, confidence: 1.0,
      source: sensorId("synthetic:control-force-fixture"),
    });
  };
  add("pitch_force", sample.pitchForceN, UNITS.newtons);
  add("roll_force", sample.rollForceN, UNITS.newtons);
  add("rudder_force", sample.rudderForceN, UNITS.newtons);
  if (sample.vibrationCue !== undefined) {
    add("vibration_cue", sample.vibrationCue, UNITS.fraction);
  }
  if (sample.source !== undefined) {
    add("force_sensor_source", sample.source, UNITS.fraction);
  }
  return new SensorFrame(frame.episodeId, frame.frameId, frame.tick,
    frame.dt, readings, frame.truth);
}
