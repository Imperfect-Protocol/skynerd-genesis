/**
 * Fallback policy (M6): the configured safe simulator fallback. It is a
 * fixed deterministic policy outside plastic weights: hold wings level,
 * nominal trim reference, no protective profile claimed.
 */
export interface FallbackReference {
  readonly mode: "fallback";
  readonly desiredTrackRad: null;
  readonly desiredAltitudeDeltaM: null;
  readonly desiredSpeedRegime: null;
  readonly recoveryProfile: null;
  readonly description: string;
}

export function fallbackReference(): FallbackReference {
  return {
    mode: "fallback",
    desiredTrackRad: null,
    desiredAltitudeDeltaM: null,
    desiredSpeedRegime: null,
    recoveryProfile: null,
    description: "configured simulator fallback: hold wings level at trim",
  };
}
