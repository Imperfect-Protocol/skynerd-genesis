/**
 * C172S flap actuator and deployment limits.
 *
 * The selector has four detents: 0°, 10°, 20° and 30°. The electric flap
 * actuator slews toward the selected detent at a bounded rate; extension
 * past a detent is inhibited above that detent's Vfe limit. Retraction is
 * always available. These are airframe actuator properties, not pilot
 * control logic.
 */
import { MAX_FLAP_NOTCH_STEPS } from "../core/loop-limits.js";

const DEG = Math.PI / 180.0;
const KNOTS_TO_MPS = 0.514444;

export const FLAP_POSITIONS_DEG = [0.0, 10.0, 20.0, 30.0] as const;
export const FLAP_POSITIONS_RAD = FLAP_POSITIONS_DEG.map(
  (deg) => deg * DEG,
) as readonly number[];
export const FLAP_MAX_DEFLECTION_RAD = FLAP_POSITIONS_RAD[3]!;
/** C172S POH maximum flap-extended speeds: 10° = 110 KIAS, 20°/30° = 85 KIAS. */
export const FLAP_VFE_MPS = [
  Number.POSITIVE_INFINITY,
  110.0 * KNOTS_TO_MPS,
  85.0 * KNOTS_TO_MPS,
  85.0 * KNOTS_TO_MPS,
] as const;
/** Electric flap motor travel, rad/s (full travel in about five seconds). */
export const FLAP_SLEW_RATE_RAD_S = 6.0 * DEG;

function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

/** Snap an arbitrary selector target into one of the four detents. */
export function clampFlapSelector(selector: number): number {
  return clamp(Math.round(Number.isFinite(selector) ? selector : 0.0),
    0, FLAP_POSITIONS_DEG.length - 1);
}

export class FlapActuator {
  private selected = 0;
  private positionRadValue = 0.0;

  /** Selected detent index: 0, 1, 2 or 3. */
  get selector(): number { return this.selected; }

  /** Selected detent indication in degrees. */
  get selectedDegrees(): number { return FLAP_POSITIONS_DEG[this.selected]!; }

  /** Actual flap position, radians from the clean wing. */
  get positionRad(): number { return this.positionRadValue; }

  /** Actual flap position, degrees from the clean wing. */
  get positionDegrees(): number { return this.positionRadValue / DEG; }

  command(selector: number, dt: number, airspeedMps: number): void {
    if (!(dt > 0.0) || !Number.isFinite(dt)) {
      throw new Error("dt must be finite and positive");
    }
    this.selected = clampFlapSelector(selector);
    const deployedNotch = this.deployedNotch();
    let targetNotch = this.selected;
    if (targetNotch > deployedNotch) {
      for (let guard = 0;
           guard < MAX_FLAP_NOTCH_STEPS
             && targetNotch > deployedNotch
             && airspeedMps > FLAP_VFE_MPS[targetNotch]!;
           guard++) {
        targetNotch -= 1;
      }
    }
    const targetRad = FLAP_POSITIONS_RAD[targetNotch]!;
    const delta = targetRad - this.positionRadValue;
    const maxStep = FLAP_SLEW_RATE_RAD_S * dt;
    this.positionRadValue += clamp(delta, -maxStep, maxStep);
  }

  private deployedNotch(): number {
    for (let index = FLAP_POSITIONS_RAD.length - 1; index >= 0; index--) {
      if (this.positionRadValue >= FLAP_POSITIONS_RAD[index]! - 1e-6) {
        return index;
      }
    }
    return 0;
  }

  reset(): void {
    this.selected = 0;
    this.positionRadValue = 0.0;
  }
}
