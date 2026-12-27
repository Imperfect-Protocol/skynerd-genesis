/**
 * Deterministic procedural air texture + gusts.
 *
 * A small seeded 3D wind lattice is generated procedurally and sampled
 * trilinearly at each lifting surface's world position (with a time
 * scroll). The local airflow vector therefore differs between the left
 * wing, right wing, elevator, stabiliser and fin — a cheap "pretend CFD"
 * texture that drives each surface's local AoA and force. A separate
 * deterministic slot pulse selects a surface for an AoA gust.
 *
 * The same seed always produces the same air texture and gust history,
 * so a training run can be replayed exactly by passing its recorded seed
 * back to the trainer.
 */
import { Vec3 } from "../core/vec.js";

export const GUST_SURFACES = [
  "left_wing",
  "left_aileron",
  "right_wing",
  "right_aileron",
  "elevator",
  "stabilizer",
  "vertical_stabilizer",
] as const;
export type GustSurface = typeof GUST_SURFACES[number];

/** C172 wind envelope used by every deterministic training condition. */
export const KNOTS_TO_MPS = 0.514444;
export const C172_MAX_WIND_KTS = 20;
export const C172_MAX_GUST_KTS = 9;
export const C172_MAX_WIND_MPS = C172_MAX_WIND_KTS * KNOTS_TO_MPS;
export const C172_MAX_GUST_MPS = C172_MAX_GUST_KTS * KNOTS_TO_MPS;

/** Neutral logarithmic surface-layer wind/turbulence profile over the open
 *  grass airfield: roughness length z0 = 0.03 m, meteorological reference
 *  height 10 m. Mean wind rises as ln(z/z0)/ln(z_ref/z0); relative turbulence
 *  intensity falls as ln(z_ref/z0)/ln(z/z0). Below 0.5 m the log law is
 *  clamped to keep the near-ground singularity bounded. */
export const WIND_REFERENCE_HEIGHT_M = 10.0;
export const SURFACE_ROUGHNESS_M = 0.03;
export const MIN_WIND_PROFILE_HEIGHT_M = 0.5;

export function windProfileFactor(heightAglM: number): number {
  const h = Math.max(MIN_WIND_PROFILE_HEIGHT_M,
    Number.isFinite(heightAglM) ? heightAglM : WIND_REFERENCE_HEIGHT_M);
  return Math.log(h / SURFACE_ROUGHNESS_M)
    / Math.log(WIND_REFERENCE_HEIGHT_M / SURFACE_ROUGHNESS_M);
}

export function turbulenceProfileFactor(heightAglM: number): number {
  const h = Math.max(MIN_WIND_PROFILE_HEIGHT_M,
    Number.isFinite(heightAglM) ? heightAglM : WIND_REFERENCE_HEIGHT_M);
  return Math.log(WIND_REFERENCE_HEIGHT_M / SURFACE_ROUGHNESS_M)
    / Math.log(h / SURFACE_ROUGHNESS_M);
}

export interface WindScenario {
  readonly name: string;
  /** Steady air velocity in world axes, knots: [x forward, y left, z up]. */
  readonly baseWindKts: readonly [number, number, number];
  /** Gust amplitude in knots (clamped to C172 max gust 9 kt). */
  readonly gustKts: number;
  /** Selected-surface AoA gust amplitude, radians. */
  readonly alphaGustRad: number;
}

export const CALM_WIND_SCENARIO: WindScenario = {
  name: "calm",
  baseWindKts: [0, 0, 0],
  gustKts: 1.65,
  alphaGustRad: 0.012,
};

/** Build a deterministic C172-bounded condition. Total instantaneous wind
 *  is clamped to 20 kt and gust delta to 9 kt in GustField. */
export function makeWindScenario(
  name: string,
  baseWindKts: readonly [number, number, number],
  gustKts: number,
  alphaGustRad: number = 0.015,
): WindScenario {
  const speedKts = Math.hypot(baseWindKts[0], baseWindKts[1], baseWindKts[2]);
  const scale = speedKts > C172_MAX_WIND_KTS
    ? C172_MAX_WIND_KTS / speedKts : 1.0;
  return Object.freeze({
    name,
    baseWindKts: [
      baseWindKts[0] * scale,
      baseWindKts[1] * scale,
      baseWindKts[2] * scale,
    ] as const,
    gustKts: Math.max(0, Math.min(C172_MAX_GUST_KTS, gustKts)),
    alphaGustRad: Math.max(0, alphaGustRad),
  });
}

export interface GustSample {
  readonly wind: Vec3;
  readonly surfaceAlpha: Readonly<Record<GustSurface, number>>;
}

export interface LocalAirSample {
  readonly wind: Vec3;
  readonly alphaBias: number;
}

const ZERO_ALPHA: Readonly<Record<GustSurface, number>> = Object.freeze({
  left_wing: 0,
  left_aileron: 0,
  right_wing: 0,
  right_aileron: 0,
  elevator: 0,
  stabilizer: 0,
  vertical_stabilizer: 0,
});

export const STILL_AIR: GustSample = Object.freeze({
  wind: Vec3.zero(),
  surfaceAlpha: ZERO_ALPHA,
});

function hash32(seed: number, a: number, b: number, c = 0): number {
  let h = (seed ^ Math.imul(a | 0, 0x9e3779b1)
    ^ Math.imul(b | 0, 0x85ebca6b) ^ Math.imul(c | 0, 0xc2b2ae35)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

function hash01(seed: number, a: number, b: number, c = 0): number {
  return hash32(seed, a, b, c) / 4294967296;
}

/** Deterministic seed for one lesson/scenario inside a training run. */
export function deriveGustSeed(baseSeed: number, label: string): number {
  let h = (baseSeed >>> 0) || 1;
  for (let index = 0; index < label.length; index++) {
    h = Math.imul(h ^ label.charCodeAt(index), 0x01000193) >>> 0;
  }
  return hash32(h, 0x51ed270b, label.length);
}

/** Next deterministic training seed. Pass the stored seed back through
 *  TRAIN_SEED (or the tool argument) to reproduce a run exactly. */
export function nextTrainingSeed(previous: number): number {
  return ((previous >>> 0) + 1) >>> 0;
}

/** Seeded procedural 3D air texture (a lattice of wind vectors and a
 *  scalar AoA bias). Trilinear sampling is fast enough for every surface
 *  on every 100 Hz physics tick. */
class ProceduralAirTexture {
  private readonly size: number;
  private readonly mask: number;
  private readonly wind: Float32Array;
  private readonly alpha: Float32Array;

  constructor(seed: number, size = 16) {
    this.size = size;
    this.mask = size - 1;
    this.wind = new Float32Array(size * size * size * 3);
    this.alpha = new Float32Array(size * size * size);
    for (let z = 0; z < size; z++) {
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const index = (x + size * (y + size * z));
          this.wind[index * 3] = hash01(seed, 1, index, x * 31 + y * 17 + z)
            * 2 - 1;
          this.wind[index * 3 + 1] = hash01(seed, 2, index, x * 13 + y * 29 + z)
            * 2 - 1;
          this.wind[index * 3 + 2] = hash01(seed, 3, index, x * 7 + y * 19 + z)
            * 2 - 1;
          this.alpha[index] = hash01(seed, 4, index, x * 23 + y * 11 + z)
            * 2 - 1;
        }
      }
    }
  }

  private wrap(index: number): number {
    return index & this.mask;
  }

  sample(x: number, y: number, z: number): { wind: Vec3; alpha: number } {
    const fx = x - Math.floor(x);
    const fy = y - Math.floor(y);
    const fz = z - Math.floor(z);
    const x0 = this.wrap(Math.floor(x));
    const y0 = this.wrap(Math.floor(y));
    const z0 = this.wrap(Math.floor(z));
    const x1 = this.wrap(x0 + 1);
    const y1 = this.wrap(y0 + 1);
    const z1 = this.wrap(z0 + 1);
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const sz = fz * fz * (3 - 2 * fz);
    const size = this.size;
    const at = (ix: number, iy: number, iz: number): number =>
      ix + size * (iy + size * iz);
    let wx = 0, wy = 0, wz = 0, alpha = 0;
    for (let corner = 0; corner < 8; corner++) {
      const ix = corner & 1 ? x1 : x0;
      const iy = corner & 2 ? y1 : y0;
      const iz = corner & 4 ? z1 : z0;
      const w = (corner & 1 ? sx : 1 - sx)
        * (corner & 2 ? sy : 1 - sy)
        * (corner & 4 ? sz : 1 - sz);
      const index = at(ix, iy, iz);
      wx += this.wind[index * 3]! * w;
      wy += this.wind[index * 3 + 1]! * w;
      wz += this.wind[index * 3 + 2]! * w;
      alpha += this.alpha[index]! * w;
    }
    return { wind: new Vec3(wx, wy, wz), alpha };
  }
}

function clampMagnitude(vector: Vec3, maxLength: number): Vec3 {
  const length = vector.length();
  if (length <= maxLength || length === 0) {
    return vector;
  }
  return vector.scale(maxLength / length);
}

export class GustField {
  private readonly texture: ProceduralAirTexture;
  readonly seed: number;
  readonly scenario: WindScenario;
  readonly baseWind: Vec3;
  readonly gustMps: number;
  readonly maxWindMps = C172_MAX_WIND_MPS;
  readonly maxGustMps: number;
  readonly alphaStrengthRad: number;
  readonly slotSeconds: number;

  constructor(rawSeed: number, scenario: WindScenario = CALM_WIND_SCENARIO) {
    this.seed = rawSeed >>> 0;
    this.scenario = scenario;
    this.texture = new ProceduralAirTexture(this.seed);
    this.baseWind = new Vec3(
      scenario.baseWindKts[0] * KNOTS_TO_MPS,
      scenario.baseWindKts[1] * KNOTS_TO_MPS,
      scenario.baseWindKts[2] * KNOTS_TO_MPS,
    );
    this.gustMps = Math.min(C172_MAX_GUST_MPS,
      Math.max(0, scenario.gustKts * KNOTS_TO_MPS));
    this.maxGustMps = C172_MAX_GUST_MPS;
    this.alphaStrengthRad = Math.max(0, scenario.alphaGustRad);
    this.slotSeconds = 0.85;
  }

  /** Global air sample at time `time` and height above ground: altitude-
   *  profiled mean wind + turbulence-scaled AoA pulses (used for diagnostics
   *  and the body-level reference). */
  sample(time: number,
         heightAglM: number = WIND_REFERENCE_HEIGHT_M): GustSample {
    const seed = this.seed;
    const t = Math.max(0, time);
    const windScale = windProfileFactor(heightAglM);
    const turbulenceScale = turbulenceProfileFactor(heightAglM);
    const center = this.texture.sample(0.5, 0.5, t * 0.08);
    const gustMps = this.gustMps * turbulenceScale;
    const gust = clampMagnitude(new Vec3(
      center.wind.x * gustMps,
      center.wind.y * gustMps,
      center.wind.z * gustMps * 0.55,
    ), this.maxGustMps);
    const baseWind = this.baseWind.scale(windScale);
    const wind = clampMagnitude(baseWind.add(gust), this.maxWindMps);
    const surfaceAlpha: Record<GustSurface, number> = {
      left_wing: 0, left_aileron: 0, right_wing: 0, right_aileron: 0,
      elevator: 0, stabilizer: 0, vertical_stabilizer: 0,
    };
    const slot = Math.max(0.1, this.slotSeconds);
    const current = Math.floor(t / slot);
    for (let index = current - 1; index <= current; index++) {
      if (index < 0) continue;
      const local = t / slot - index;
      if (local <= 0 || local >= 1) continue;
      const envelope = Math.sin(Math.PI * local) ** 2;
      const pick = hash01(seed, 101, index);
      const surface = GUST_SURFACES[Math.min(GUST_SURFACES.length - 1,
        Math.floor(pick * GUST_SURFACES.length))]!;
      const magnitude = (hash01(seed, 102, index) * 2 - 1)
        * this.alphaStrengthRad * turbulenceScale;
      surfaceAlpha[surface] += magnitude * envelope;
    }
    return { wind, surfaceAlpha };
  }

  /** Local air at a surface's world position and height above ground: the
   *  procedural texture's wind vector + AoA bias, plus the slot pulse for
   *  that surface, both scaled by the altitude wind/turbulence profiles. */
  localAir(position: Vec3, time: number, surface: GustSurface,
           heightAglM: number = WIND_REFERENCE_HEIGHT_M): LocalAirSample {
    const t = Math.max(0, time);
    const windScale = windProfileFactor(heightAglM);
    const turbulenceScale = turbulenceProfileFactor(heightAglM);
    // Texture cell scale ~6 m so wing/tail surfaces see distinct air.
    const scale = 1 / 6.0;
    const sample = this.texture.sample(
      position.x * scale + t * 0.11,
      position.y * scale - t * 0.07,
      position.z * scale + t * 0.09,
    );
    const gustMps = this.gustMps * turbulenceScale;
    const gust = clampMagnitude(new Vec3(
      sample.wind.x * gustMps,
      sample.wind.y * gustMps,
      sample.wind.z * gustMps * 0.55,
    ), this.maxGustMps);
    const baseWind = this.baseWind.scale(windScale);
    const wind = clampMagnitude(baseWind.add(gust), this.maxWindMps);
    const global = this.sample(t, heightAglM);
    return {
      wind,
      alphaBias: sample.alpha * this.alphaStrengthRad * turbulenceScale * 0.65
        + (global.surfaceAlpha[surface] ?? 0),
    };
  }
}
