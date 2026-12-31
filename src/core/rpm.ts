/** Shared engine RPM law: throttle 0 is IDLE_RPM, throttle 0.8 is
 *  CRUISE_RPM (2300), throttle 1 is FULL_THROTTLE_RPM (2700). An engine
 *  that is shut off reads 0 RPM. */
export const IDLE_RPM = 700.0;
export const FULL_THROTTLE_RPM = 2700.0;
export const CRUISE_RPM = 2300.0;

export function rpmOf(throttle: number, engineOn: boolean = true): number {
  if (!engineOn) {
    return 0.0;
  }
  const clamped = Math.max(0.0, Math.min(1.0, throttle));
  return IDLE_RPM + clamped * (FULL_THROTTLE_RPM - IDLE_RPM);
}

/** Number of RPM bar segments to light: exactly one at idle, all segments
 *  at full throttle, zero only when the engine is shut off. */
export function rpmBarLitCount(throttle: number, engineOn: boolean = true,
                                segments: number = 14): number {
  if (!engineOn) return 0;
  const rpm = rpmOf(throttle);
  const revs = Math.max(0.0, Math.min(1.0,
    (rpm - IDLE_RPM) / (FULL_THROTTLE_RPM - IDLE_RPM)));
  return Math.max(1, Math.min(segments,
    1 + Math.round(revs * (segments - 1))));
}
