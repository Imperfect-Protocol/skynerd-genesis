/**
 * Fly-by-wire gentle control envelope shared by the live AI and offline
 * self-run training. The AI remains the network's output, but a gentle
 * reference governor keeps it close to the demonstrated slow control
 * law, never allows nose-up pitch beyond 20 degrees, and preserves the
 * per-channel actuator rates.
 */
import type { PhaseCursor, PhaseReadings }
  from "../../learning/school.js";
import { MAX_PITCH_RAD } from "../../learning/school.js";

const PITCH_GUARD_RAD = 18.0 * Math.PI / 180.0;
const REFERENCE_MARGIN = [0.02, 0.008, 0.02, 0.03] as const;

/** Shared gentle actuator rates (rad/s or throttle/s). */
export const GENTLE_CONTROL_RATES = {
  surfaceMax: 0.4,
  aileron: 0.4,
  elevator: 0.2,
  rudder: 0.4,
  throttle: 0.25,
} as const;

/** Convert a raw target into the servo's force demand while enforcing
 *  the per-channel gentle rates. The servo must be configured with
 *  maxSurfaceRateRadS = GENTLE_CONTROL_RATES.surfaceMax. */
export function gentleServoForce(raw: ArrayLike<number>,
                                 servo: {
                                   readonly config: {
                                     readonly maxSurfaceRateRadS: number;
                                     readonly maxThrottleRatePerS: number;
                                   };
                                   position(channel: number): number;
                                 },
                                 dt: number): Float64Array {
  const force = new Float64Array(raw.length);
  const surfaceMax = servo.config.maxSurfaceRateRadS;
  const throttleMax = servo.config.maxThrottleRatePerS;
  for (let channel = 0; channel < raw.length; channel++) {
    const desired = channel === 3 ? throttleMax
      : channel === 1 ? GENTLE_CONTROL_RATES.elevator
      : channel === 2 ? GENTLE_CONTROL_RATES.rudder
      : GENTLE_CONTROL_RATES.aileron;
    const maxDelta = desired * dt;
    const demand = maxDelta > 0
      ? (raw[channel]! - servo.position(channel)) / maxDelta : 0.0;
    const baseRate = channel === 3 ? throttleMax : surfaceMax;
    force[channel] = clamp(demand, 1.0) * (desired / baseRate);
  }
  return force;
}

function clamp(value: number, limit: number): number {
  return Math.max(-limit, Math.min(limit, value));
}

/** Apply the gentle envelope to a raw four-channel target array. */
export function applyGentleControlLimits(raw: Float64Array,
                                         readings: PhaseReadings,
                                         cursor: PhaseCursor): void {
  const reference = cursor.current.targets(readings, cursor, true);
  for (let channel = 0; channel < raw.length; channel++) {
    const margin = REFERENCE_MARGIN[channel] ?? 0.05;
    const base = reference[channel] ?? 0.0;
    raw[channel] = Math.max(base - margin,
      Math.min(base + margin, raw[channel] ?? 0.0));
  }
  const noseUpRate = Math.max(0.0, readings.deckPitchRate);
  const predictedPitch = readings.pitch + noseUpRate * 0.5;
  if (readings.pitch > PITCH_GUARD_RAD || predictedPitch > PITCH_GUARD_RAD) {
    const overshoot = Math.max(0.0,
      readings.pitch - (PITCH_GUARD_RAD - 0.02))
      + Math.max(0.0, predictedPitch - PITCH_GUARD_RAD);
    const guard = -clamp(0.8 * overshoot + 0.5 * noseUpRate, 0.35);
    raw[1] = Math.min(raw[1] ?? 0.0, guard);
  }
  if (readings.pitch > MAX_PITCH_RAD) {
    raw[1] = Math.min(raw[1] ?? 0.0, -0.2);
  }
}
