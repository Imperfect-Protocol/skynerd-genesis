/**
 * Shared flight constants and the classroom stick spring.
 */
import { THROTTLE } from "../physics/surfaces.js";

export const TRIM_SPEED = 38.0;       // m/s — 85 mph, the C172 economy cruise
const STICK_SPRING_TAU = 1.5;    // s: hands off, the stick springs back toward neutral
export const TRIM_COMMAND = [0.0, 0.02485, 0.0, 0.8];   // trimmed for level cruise: 85 mph at 2300 RPM

/**
 * The student's stick spring: the three STICK channels self-center
 * toward trim, but the THROTTLE is a friction lever — it stays where
 * the student last set it. A spring-loaded throttle silently pulls
 * power off a hands-off student mid-climb, and no memory can hold a
 * setting the airframe keeps undoing.
 */
export function springStickTowardNeutral(commands: Float64Array,
                                         dt: number): Float64Array {
  const out = new Float64Array(4);
  for (let channel = 0; channel < 4; channel++) {
    out[channel] = channel === THROTTLE
      ? commands[channel]   // friction holds the lever
      : commands[channel]
        + (TRIM_COMMAND[channel] - commands[channel]) * (dt / STICK_SPRING_TAU);
  }
  return out;
}
