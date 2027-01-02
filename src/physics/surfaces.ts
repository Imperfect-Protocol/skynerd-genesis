/**
 * Control surfaces: four channels, rate-limited slew toward commanded targets.
 * Ported 1:1 from `skynerd/physics/surfaces.py` (Genesis Milestone 3).
 *
 * The brain commands surface targets; physics obeys with real actuator
 * limits. Deflections teleport nowhere: a servo moves at a bounded slew rate
 * toward its target and clamps at its mechanical limits. These are airframe
 * properties, not control logic.
 *
 * C172S Maintenance Manual mechanical limits:
 *   - Aileron:  up 20° / down 15° (differential)
 *   - Elevator: up 28° / down 23° (relative to stabilizer)
 *   - Rudder:   ±17°44' (perpendicular to hinge line)
 *   - Trim tab: up 22° / down 19°
 *   - Throttle: input 0.0 (knob fully out) calibrates to 0.1 engine idle
 */

export const AILERON = 0;
export const ELEVATOR = 1;
export const RUDDER = 2;
export const THROTTLE = 3;
export const CHANNEL_NAMES = ["aileron", "elevator", "rudder", "throttle"] as const;

const DEG = Math.PI / 180.0;

/** C172S Maintenance Manual mechanical deflection limits (radians). */
export const AILERON_UP_RAD = 20.0 * DEG;
export const AILERON_DOWN_RAD = 15.0 * DEG;
export const ELEVATOR_UP_RAD = 28.0 * DEG;
export const ELEVATOR_DOWN_RAD = 23.0 * DEG;
export const RUDDER_LIMIT_RAD = (17.0 + 44.0 / 60.0) * DEG;
export const TRIM_TAB_UP_RAD = 22.0 * DEG;
export const TRIM_TAB_DOWN_RAD = 19.0 * DEG;
/** Internal engine idle floor when throttle knob input is 0.0 (fully out). */
export const THROTTLE_IDLE_CALIBRATION = 0.1;

/** Mechanical limits per channel: [min, max], radians for the three
 *  surfaces, [0, 1] for throttle. */
export const SURFACE_LIMITS: readonly (readonly [number, number])[] = [
  [-AILERON_UP_RAD, AILERON_DOWN_RAD],
  [-ELEVATOR_DOWN_RAD, ELEVATOR_UP_RAD],
  [-RUDDER_LIMIT_RAD, RUDDER_LIMIT_RAD],
  [0.0, 1.0],
];

/** Slew rate: rad/s for surfaces, full range per second for throttle. */
export const SURFACE_SLEW_RATE = 6.0;

/** Map throttle knob input [0, 1] to engine throttle [0.1, 1.0]. */
export function engineThrottleFromInput(input: number): number {
  const clamped = Math.max(0.0, Math.min(1.0, input));
  return THROTTLE_IDLE_CALIBRATION
    + (1.0 - THROTTLE_IDLE_CALIBRATION) * clamped;
}

/** Map normalized trim input [-1, 1] to C172S elevator trim tab radians. */
export function trimTabDeflectionRad(normalized: number): number {
  const clamped = Math.max(-1.0, Math.min(1.0, normalized));
  return clamped >= 0.0
    ? clamped * TRIM_TAB_UP_RAD
    : clamped * TRIM_TAB_DOWN_RAD;
}

/**
 * Effective elevator-equivalent authority of the C172 trim tab. The tab
 * changes elevator hinge moment; it does not rotate the whole elevator by
 * its own travel. This calibrated ratio maps the tab's up 22° / down 19°
 * travel to the equivalent elevator bias that trims the C172 across its
 * operating speed envelope (~65-140 mph), derived from tab/elevator area
 * ratio (~0.2), thin-airfoil plain-flap effectiveness, and tab lever arm.
 */
export const TRIM_TAB_ELEVATOR_AUTHORITY = 0.25;

/** Elevator-command bias (radians) produced by a normalized trim input.
 *  Positive trim (tab UP) pushes the elevator/nose DOWN; negative trim
 *  (tab DOWN) pushes the nose UP. */
export function trimElevatorBiasRad(normalized: number): number {
  return -TRIM_TAB_ELEVATOR_AUTHORITY * trimTabDeflectionRad(normalized);
}

/** Recover the normalized trim input from a physical trim-tab angle. */
export function trimNormalizedFromTabRad(radians: number): number {
  const clamped = Math.max(-TRIM_TAB_DOWN_RAD,
    Math.min(TRIM_TAB_UP_RAD, radians));
  return clamped >= 0.0
    ? clamped / TRIM_TAB_UP_RAD
    : clamped / TRIM_TAB_DOWN_RAD;
}

/** Recover normalized trim from an elevator-command trim bias. */
export function trimNormalizedFromElevatorBias(radians: number): number {
  const tabRad = -radians / TRIM_TAB_ELEVATOR_AUTHORITY;
  return trimNormalizedFromTabRad(tabRad);
}

/** Map normalized control input ([-1, 1] signed or [0, 1] throttle) to physical C172S units. */
export function surfaceDeflectionRad(channel: number, normalized: number): number {
  const [low, high] = SURFACE_LIMITS[channel] ?? [-1.0, 1.0];
  if (channel === THROTTLE) {
    return Math.max(0.0, Math.min(1.0, normalized));
  }
  const clamped = Math.max(-1.0, Math.min(1.0, normalized));
  return clamped >= 0.0 ? clamped * high : -clamped * low;
}

/** Physical surface positions. Owned by the airframe, updated per tick. */
export class SurfacesState {
  readonly positions = new Float64Array(4);

  /** Slew toward targets, rate-limited and clamped. Deterministic. */
  command(targets: ArrayLike<number>, dt: number): void {
    if (dt <= 0.0) {
      throw new Error("dt must be positive");
    }
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      const target = Math.min(high, Math.max(low, targets[channel]));
      const delta = target - this.positions[channel];
      const maxStep = SURFACE_SLEW_RATE * dt;
      const step = Math.max(-maxStep, Math.min(maxStep, delta));
      this.positions[channel] += step;
    }
  }

  reset(): void {
    this.positions.fill(0.0);
  }
}
