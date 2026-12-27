/**
 * ISA standard atmosphere (1976) for the C172 flight model.
 *
 * Geometric altitude is metres above the sea-level datum (world Z).
 * Troposphere: 0..11 km with a 6.5 K/km lapse rate; lower stratosphere:
 * 11..20 km isothermal at 216.65 K. Above 20 km the model clamps (the
 * flight envelope never reaches it).
 */
export const RHO_SEA_LEVEL = 1.225;
export const PRESSURE_SEA_LEVEL_PA = 101325.0;
export const TEMPERATURE_SEA_LEVEL_K = 288.15;
export const TEMPERATURE_LAPSE_K_PER_M = 0.0065;
export const TROPOPAUSE_M = 11000.0;
export const ATMOSPHERE_TOP_M = 20000.0;
export const GRAVITY_MPS2 = 9.80665;
export const R_SPECIFIC_AIR = 287.05287;

const TROPOPAUSE_TEMPERATURE_K = TEMPERATURE_SEA_LEVEL_K
  - TEMPERATURE_LAPSE_K_PER_M * TROPOPAUSE_M;
const PRESSURE_EXPONENT = GRAVITY_MPS2
  / (R_SPECIFIC_AIR * TEMPERATURE_LAPSE_K_PER_M);
const TROPOPAUSE_PRESSURE_PA = PRESSURE_SEA_LEVEL_PA
  * (TROPOPAUSE_TEMPERATURE_K / TEMPERATURE_SEA_LEVEL_K) ** PRESSURE_EXPONENT;

function boundedAltitude(altitudeM: number): number {
  if (!Number.isFinite(altitudeM)) {
    return 0.0;
  }
  return Math.max(0.0, Math.min(ATMOSPHERE_TOP_M, altitudeM));
}

/** ISA temperature, kelvin. */
export function temperatureAt(altitudeM: number): number {
  const h = boundedAltitude(altitudeM);
  if (h <= TROPOPAUSE_M) {
    return TEMPERATURE_SEA_LEVEL_K - TEMPERATURE_LAPSE_K_PER_M * h;
  }
  return TROPOPAUSE_TEMPERATURE_K;
}

/** ISA static pressure, pascals. */
export function pressureAt(altitudeM: number): number {
  const h = boundedAltitude(altitudeM);
  if (h <= TROPOPAUSE_M) {
    const ratio = 1.0 - (TEMPERATURE_LAPSE_K_PER_M / TEMPERATURE_SEA_LEVEL_K) * h;
    return PRESSURE_SEA_LEVEL_PA * ratio ** PRESSURE_EXPONENT;
  }
  const dh = h - TROPOPAUSE_M;
  return TROPOPAUSE_PRESSURE_PA * Math.exp(
    -GRAVITY_MPS2 * dh / (R_SPECIFIC_AIR * TROPOPAUSE_TEMPERATURE_K));
}

/** ISA air density, kg/m³. */
export function densityAt(altitudeM: number): number {
  const h = boundedAltitude(altitudeM);
  const temperature = temperatureAt(h);
  return pressureAt(h) / (R_SPECIFIC_AIR * temperature);
}

/** Density relative to sea level (1.0 at h = 0). */
export function densityRatioAt(altitudeM: number): number {
  return densityAt(altitudeM) / RHO_SEA_LEVEL;
}
