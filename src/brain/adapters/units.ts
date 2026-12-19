/**
 * Unit and angle conversions at the adapter boundary (M2). Pure,
 * explicit, tested; raw values in the SensorFrame keep their SI units.
 */
export const MPH_PER_MPS = 2.23694;
export const FPM_PER_MPS = 196.85;
export const FT_PER_M = 3.28084;
export const DEG_PER_RAD = 180.0 / Math.PI;

export const mpsToMph = (mps: number): number => mps * MPH_PER_MPS;
export const mphToMps = (mph: number): number => mph / MPH_PER_MPS;
export const mpsToFpm = (mps: number): number => mps * FPM_PER_MPS;
export const fpmToMps = (fpm: number): number => fpm / FPM_PER_MPS;
export const mToFt = (m: number): number => m * FT_PER_M;
export const ftToM = (ft: number): number => ft / FT_PER_M;
export const radToDeg = (rad: number): number => rad * DEG_PER_RAD;
export const degToRad = (deg: number): number => deg / DEG_PER_RAD;

/** Wrap an angle in radians to (-pi, pi]. */
export function wrapPi(angle: number): number {
  const twoPi = 2.0 * Math.PI;
  let wrapped = ((angle + Math.PI) % twoPi + twoPi) % twoPi - Math.PI;
  if (wrapped <= -Math.PI) {
    wrapped += twoPi;
  }
  return wrapped;
}
