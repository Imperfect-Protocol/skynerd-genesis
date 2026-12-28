/**
 * Deterministic airport lighting layout and time-of-day visibility law.
 *
 * Geometry is derived from the shared RUNWAY/TAXIWAYS/APRONS definitions so
 * the renderer, tests and future collision/lighting code agree on every
 * light position. Arrays are built once at module load (no per-frame
 * allocations).
 */
import type { TimeOfDay } from "imperfect-graphics";
import { AIRFIELD, APRONS, RUNWAY, TAXIWAYS } from "../core/world.js";

export type AirportLightKind =
  | "taxi-edge" | "taxi-center" | "runway-edge"
  | "runway-threshold" | "runway-end" | "apron-flood";

export interface AirportLight {
  readonly id: string;
  readonly kind: AirportLightKind;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly color: readonly [number, number, number];
  /** Ground glow radius for floodlight pools, metres. */
  readonly radius?: number;
}

export interface FloodlightPole {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly height: number;
}

const GROUND_Z = AIRFIELD.elev;
const TAXI_EDGE_BLUE: readonly [number, number, number] = [70, 140, 255];
const TAXI_CENTRE_GREEN: readonly [number, number, number] = [70, 255, 130];
const RUNWAY_EDGE_WHITE: readonly [number, number, number] = [245, 245, 230];
const RUNWAY_THRESHOLD_GREEN: readonly [number, number, number] = [70, 255, 120];
const RUNWAY_END_RED: readonly [number, number, number] = [255, 70, 70];
const APRON_FLOOD_WARM: readonly [number, number, number] = [255, 225, 170];

function buildLights(): AirportLight[] {
  const lights: AirportLight[] = [];
  for (const taxiway of TAXIWAYS) {
    const centreX = (taxiway.x0 + taxiway.x1) * 0.5;
    for (let y = taxiway.y0 + 4; y <= taxiway.y1 - 4 + 1e-6; y += 20) {
      lights.push({
        id: `taxi-${taxiway.id}-edge-${y.toFixed(0)}-L`,
        kind: "taxi-edge", x: taxiway.x0 + 0.35, y, z: GROUND_Z,
        color: TAXI_EDGE_BLUE,
      });
      lights.push({
        id: `taxi-${taxiway.id}-edge-${y.toFixed(0)}-R`,
        kind: "taxi-edge", x: taxiway.x1 - 0.35, y, z: GROUND_Z,
        color: TAXI_EDGE_BLUE,
      });
    }
    for (let y = taxiway.y0 + 8; y <= taxiway.y1 - 8 + 1e-6; y += 16) {
      lights.push({
        id: `taxi-${taxiway.id}-centre-${y.toFixed(0)}`,
        kind: "taxi-center", x: centreX, y, z: GROUND_Z,
        color: TAXI_CENTRE_GREEN,
      });
    }
  }
  // Runway edge (white), threshold (green) and end (red) lights.
  for (let x = RUNWAY.near + 30; x <= RUNWAY.far - 30 + 1e-6; x += 120) {
    lights.push({
      id: `runway-edge-${x.toFixed(0)}-N`,
      kind: "runway-edge", x, y: RUNWAY.half + 0.6, z: GROUND_Z,
      color: RUNWAY_EDGE_WHITE,
    });
    lights.push({
      id: `runway-edge-${x.toFixed(0)}-S`,
      kind: "runway-edge", x, y: -RUNWAY.half - 0.6, z: GROUND_Z,
      color: RUNWAY_EDGE_WHITE,
    });
  }
  for (let y = -RUNWAY.half + 3; y <= RUNWAY.half - 3 + 1e-6; y += 8) {
    lights.push({
      id: `runway-threshold-${y.toFixed(0)}`,
      kind: "runway-threshold", x: RUNWAY.near + 2, y, z: GROUND_Z,
      color: RUNWAY_THRESHOLD_GREEN,
    });
    lights.push({
      id: `runway-end-${y.toFixed(0)}`,
      kind: "runway-end", x: RUNWAY.far - 2, y, z: GROUND_Z,
      color: RUNWAY_END_RED,
    });
  }
  return lights;
}

function buildPoles(): FloodlightPole[] {
  const poles: FloodlightPole[] = [];
  for (const apron of APRONS) {
    const north = apron.y1 > 0;
    const y = north ? apron.y1 + 5 : apron.y0 - 5;
    poles.push({
      id: `apron-${apron.id}-pole-L`,
      x: apron.x0 - 5, y, height: 9,
    });
    poles.push({
      id: `apron-${apron.id}-pole-R`,
      x: apron.x1 + 5, y, height: 9,
    });
  }
  return poles;
}

const BASE_LIGHTS = buildLights();
const BASE_POLES = buildPoles();

/** The deterministic light list (taxiway + runway + apron flood pools). */
export const AIRPORT_LIGHTS: readonly AirportLight[] = [
  ...BASE_LIGHTS,
  ...BASE_POLES.flatMap((pole): AirportLight[] => [
    {
      id: `${pole.id}-pool`,
      kind: "apron-flood", x: pole.x, y: pole.y, z: GROUND_Z,
      color: APRON_FLOOD_WARM, radius: 42,
    },
    {
      id: `${pole.id}-lamp`,
      kind: "apron-flood", x: pole.x, y: pole.y,
      z: GROUND_Z + pole.height, color: APRON_FLOOD_WARM,
    },
  ]),
];

export const AIRPORT_FLOOD_POLES: readonly FloodlightPole[] = BASE_POLES;

/** 0..1 light visibility by time-of-day: night/dusk/dawn lit, daylight off. */
export function airportLightLevel(tod: TimeOfDay): number {
  switch (tod) {
    case "night": return 1.0;
    case "dusk": return 0.8;
    case "dawn": return 0.7;
    case "sunrise": return 0.35;
    case "sunset": return 0.4;
    case "noon": return 0.0;
    default: return 0.0;
  }
}

/** Aircraft landing/taxi headlight beam visibility: night/dusk/dawn
 *  strong, daytime noon kept subtly visible so H gives clear feedback. */
export function aircraftHeadlightLevel(tod: TimeOfDay): number {
  return tod === "noon" ? 0.2 : airportLightLevel(tod);
}

/** Downward aim of the landing/taxi headlight cone relative to the nose. */
export const HEADLIGHT_DOWN_TILT_RAD = 0.16;
export const HEADLIGHT_MAX_RANGE_M = 4000;

/** Cessna 172S POH Section 7 exterior lighting: a dual landing (inboard) /
 *  taxi (outboard) light configuration in the LEFT WING leading edge,
 *  between wing stations WS 100.00 and WS 118.00 (~2.54-3.00 m left of the
 *  centerline). Body FLU metres: +X forward, +Y left, +Z up; the wing
 *  quarter-chord is x = 0 with chord 16.17/11 = 1.47 m (LE +0.37 m) and
 *  1.5 deg dihedral (z = y*tan(1.5 deg)). */
export const C172_HEADLIGHT_MOUNTS = [
  {
    id: "landing" as const,
    x: 0.37,
    y: 2.64,
    z: 2.64 * Math.tan(1.5 * Math.PI / 180),
    downTilt: 0.12,
    radiusFactor: 0.035,
    maxRange: 4000,
  },
  {
    id: "taxi" as const,
    x: 0.37,
    y: 2.92,
    z: 2.92 * Math.tan(1.5 * Math.PI / 180),
    downTilt: 0.22,
    radiusFactor: 0.060,
    maxRange: 1000,
  },
] as const;

export interface HeadlightAim {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly fwdX: number;
  readonly fwdY: number;
  readonly pitch: number;
}

export interface HeadlightSpot {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly distance: number;
  readonly radius: number;
}

/** Project the headlight cone axis onto the terrain: returns the ground
 *  spot centre/radius, or null when the ray leaves the max range first. */
export function headlightSpot(aim: HeadlightAim,
                              heightAt: (x: number, y: number) => number,
                              maxRange: number = HEADLIGHT_MAX_RANGE_M,
                              downTilt: number = HEADLIGHT_DOWN_TILT_RAD,
                              radiusFactor: number = 0.045):
    HeadlightSpot | null {
  const horizontal = Math.hypot(aim.fwdX, aim.fwdY) || 1.0;
  const fx = aim.fwdX / horizontal;
  const fy = aim.fwdY / horizontal;
  const beamPitch = aim.pitch - downTilt;
  const cp = Math.cos(beamPitch);
  const dx = fx * cp;
  const dy = fy * cp;
  const dz = Math.sin(beamPitch);
  if (dz >= -1e-4) {
    return null;
  }
  let t = 0.0;
  for (let i = 0; i < 24; i++) {
    const px = aim.x + dx * t;
    const py = aim.y + dy * t;
    const pz = aim.z + dz * t;
    const groundZ = heightAt(px, py);
    if (pz <= groundZ + 0.05) {
      const radius = Math.min(60.0, Math.max(2.5, t * radiusFactor));
      return { x: px, y: py, z: groundZ, distance: t, radius };
    }
    const step = Math.max(2.0, (pz - groundZ) / Math.max(-dz, 0.02));
    t += step;
    if (t > maxRange) {
      return null;
    }
  }
  return null;
}
