/**
 * Envelope guard (M6): deterministic, non-trainable checks and clamps for
 * proposed references. Never learns, never depends on weights.
 */
import { type AircraftProfile } from "../config/profile.js";

export interface ReferenceFields {
  readonly desiredAltitudeDeltaM: number | null;
  readonly desiredSpeedRegime: number | null;
}

export interface GuardedReference extends ReferenceFields {
  readonly constraints: readonly string[];
  readonly wasClamped: boolean;
}

/** The speed-regime indices whose centres lie inside the envelope. */
export function allowedSpeedRegimes(profile: AircraftProfile): [number, number] {
  const centres = profile.speedCentresMps;
  let low = centres.length - 1;
  let high = 0;
  for (let i = 0; i < centres.length; i++) {
    if (centres[i] >= profile.envelope.minSpeedMps
        && centres[i] <= profile.envelope.maxSpeedMps) {
      low = Math.min(low, i);
      high = Math.max(high, i);
    }
  }
  return [low, high];
}

/** Clamp a proposed reference into the hard simulator envelope. */
export function guardReference(reference: ReferenceFields,
                               profile: AircraftProfile): GuardedReference {
  const constraints: string[] = [];
  let wasClamped = false;
  let altitude = reference.desiredAltitudeDeltaM;
  if (altitude !== null) {
    const limit = profile.arbiter.maxAltitudeDeltaM;
    if (altitude > limit) {
      altitude = limit;
      constraints.push("altitude_delta_clamped_high");
      wasClamped = true;
    } else if (altitude < -limit) {
      altitude = -limit;
      constraints.push("altitude_delta_clamped_low");
      wasClamped = true;
    }
  }
  let speed = reference.desiredSpeedRegime;
  if (speed !== null) {
    const [low, high] = allowedSpeedRegimes(profile);
    if (speed < low) {
      speed = low;
      constraints.push("speed_regime_clamped_low");
      wasClamped = true;
    } else if (speed > high) {
      speed = high;
      constraints.push("speed_regime_clamped_high");
      wasClamped = true;
    }
  }
  return { desiredAltitudeDeltaM: altitude, desiredSpeedRegime: speed,
    constraints, wasClamped };
}

/** Whether a reference (already guarded) lies inside the hard envelope. */
export function referenceInsideEnvelope(reference: ReferenceFields,
                                        profile: AircraftProfile): boolean {
  if (reference.desiredAltitudeDeltaM !== null
      && Math.abs(reference.desiredAltitudeDeltaM)
         > profile.arbiter.maxAltitudeDeltaM) {
    return false;
  }
  if (reference.desiredSpeedRegime !== null) {
    const [low, high] = allowedSpeedRegimes(profile);
    if (reference.desiredSpeedRegime < low
        || reference.desiredSpeedRegime > high) {
      return false;
    }
  }
  return true;
}
