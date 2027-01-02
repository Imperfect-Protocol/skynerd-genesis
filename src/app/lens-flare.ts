/** Pure eye-polar lens-flare geometry and field.
 *
 * The flare is one continuous optical field around the sun direction in
 * the shared eye frame (forward/right/up). Every pane evaluates the same
 * field from its own eye ray, so centre + curved side panes meet
 * seamlessly. Geometry sizes are fixed angular constants — brightness,
 * attenuation and exposure scale only the colour/intensity, never the
 * streak/ring/ghost radii or lengths. The reference tangent is fixed to
 * the eye's right axis (not a viewport's screen orientation), so rolling,
 * pitching or yawing the aircraft never rotates the flare.
 */
import { MAX_LENS_FLARE_RAY_STEPS } from "../core/loop-limits.js";
import type { LensFlare } from "./render-state.js";

export type FlareVec3 = readonly [number, number, number];

/** Flare family colour shifts: NERDVision blue, MichaelNerd purple. */
export const FLARE_COLOURS: Readonly<Record<
  Exclude<LensFlare, "none">, FlareVec3
>> = {
  panavision: [0.36, 0.68, 1.0],
  michaelbay: [0.72, 0.42, 1.0],
};

/** Shift the mood's sun tint toward the family colour (blue / purple). */
export function flareTintFor(mode: LensFlare, sunTint: FlareVec3): FlareVec3 {
  if (mode === "none") {
    return sunTint;
  }
  const target = FLARE_COLOURS[mode];
  return [
    sunTint[0] * 0.25 + target[0] * 0.75,
    sunTint[1] * 0.25 + target[1] * 0.75,
    sunTint[2] * 0.25 + target[2] * 0.75,
  ];
}

export interface FlarePoint {
  readonly x: number;
  readonly y: number;
}

/** Average normalised offset (-1..1 in each axis) of the occlusion boundary
 *  in a terrain visibility stencil grid; null when no boundary is present.
 *  Used to centre the flare streaks on the terrain edge occluding the sun. */
export function flareOcclusionEdgeOffset(
  visible: ArrayLike<number>,
  res: number,
): { readonly x: number; readonly y: number } | null {
  if (res < 2 || visible.length < res * res) {
    return null;
  }
  let sumX = 0.0;
  let sumY = 0.0;
  let boundaryCount = 0;
  let visibleSumX = 0.0;
  let visibleSumY = 0.0;
  let visibleCount = 0;
  const at = (x: number, y: number): boolean =>
    x >= 0 && x < res && y >= 0 && y < res
    && (visible[y * res + x] ?? 0) > 0.5;
  for (let y = 0; y < res; y++) {
    for (let x = 0; x < res; x++) {
      const v = at(x, y);
      const nx = ((x + 0.5) - res * 0.5) / (res * 0.5);
      const ny = ((y + 0.5) - res * 0.5) / (res * 0.5);
      if (v) {
        visibleSumX += nx;
        visibleSumY += ny;
        visibleCount += 1;
      }
      const differs = (xx: number, yy: number): boolean =>
        xx >= 0 && xx < res && yy >= 0 && yy < res
        && at(xx, yy) !== v;
      if (differs(x - 1, y) || differs(x + 1, y)
          || differs(x, y - 1) || differs(x, y + 1)) {
        sumX += nx;
        sumY += ny;
        boundaryCount += 1;
      }
    }
  }
  if (boundaryCount > 0) {
    return { x: sumX / boundaryCount, y: sumY / boundaryCount };
  }
  if (visibleCount > 0) {
    return { x: visibleSumX / visibleCount, y: visibleSumY / visibleCount };
  }
  return null;
}

/** Normalised (-1..1) centroid of the visible (unoccluded) area in a
 *  terrain visibility stencil grid; null when nothing is visible. */
export function flareVisibleCentreOffset(
  visible: ArrayLike<number>,
  res: number,
): { readonly x: number; readonly y: number } | null {
  if (res < 1 || visible.length < res * res) {
    return null;
  }
  let sumX = 0.0;
  let sumY = 0.0;
  let count = 0;
  for (let y = 0; y < res; y++) {
    for (let x = 0; x < res; x++) {
      if ((visible[y * res + x] ?? 0) <= 0.5) {
        continue;
      }
      sumX += ((x + 0.5) - res * 0.5) / (res * 0.5);
      sumY += ((y + 0.5) - res * 0.5) / (res * 0.5);
      count += 1;
    }
  }
  return count === 0 ? null : { x: sumX / count, y: sumY / count };
}

export interface FlareStreak {
  readonly start: FlarePoint;
  readonly end: FlarePoint;
  readonly thickness: number;
}

export interface FlareSmallStreak {
  readonly start: FlarePoint;
  readonly end: FlarePoint;
  readonly thickness: number;
  readonly glowRadius: number;
  readonly colour: FlareVec3;
  readonly index: number;
}

export interface FlareGhost {
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly index: number;
  readonly side: -1 | 1;
  /** The big central reflection is hollow inside (soft radial gradient). */
  readonly hollow: boolean;
}

export interface FlareAngularGeometry {
  readonly horizontalHalf: number;
  readonly horizontalThickness: number;
  readonly verticalHalf: number;
  readonly verticalThickness: number;
  readonly haloRadius: number;
  readonly coreRadius: number;
  readonly ringRadius: number;
  readonly ringThickness: number;
  readonly ghostRadius: number;
  readonly ghostStep: number;
}

/** MichaelNerd ring aspect (width:height) — only the ring is squashed
 *  vertically to a 4:3 ellipse; flare streaks stay perfectly straight and
 *  unsquished. */
export const FLARE_ASPECT = 4.0 / 3.0;
export const FLARE_VERTICAL_SQUASH = 1.0 / FLARE_ASPECT;

/** MichaelNerd ghost chain size pattern (small, medium, big, medium, small)
 *  and the big ghost's radius as a fraction of the outer ring radius. */
export const GHOST_SIZE_PATTERN: readonly number[] =
  [0.45, 0.70, 1.0, 0.70, 0.45];
export const BIG_GHOST_RING_FRACTION = 0.36;

/** Seven small radial streaks: length = 50% of the outer ring radius,
 *  cycling blue / gold / purple for both flare families. */
export const SMALL_STREAK_COUNT = 7;
export const SMALL_STREAK_RING_FRACTION = 0.5;
export const SMALL_STREAK_GLOW_MULTIPLIER = 2.0;
export const SMALL_STREAK_COLOURS: readonly FlareVec3[] = [
  [0.36, 0.68, 1.0],   // blue
  [1.0, 0.78, 0.28],   // gold
  [0.72, 0.42, 1.0],   // purple
];

/** Fixed angular sizes (radians) — independent of brightness/exposure. */
/** Ring/streak geometry growth applied to the flare (120% of prior size);
 *  the hot centre (core/halo) stays at its current size. */
export const FLARE_SIZE_SCALE = 1.2;

export const FLARE_ANGULAR: Readonly<
  Record<Exclude<LensFlare, "none">, FlareAngularGeometry>
> = {
  panavision: {
    horizontalHalf: 0.60 * FLARE_SIZE_SCALE,
    horizontalThickness: 0.0025 * FLARE_SIZE_SCALE,
    verticalHalf: 0.0825 * FLARE_SIZE_SCALE,
    verticalThickness: 0.0012 * FLARE_SIZE_SCALE,
    haloRadius: 0.0375,
    coreRadius: 0,
    ringRadius: 0,
    ringThickness: 0,
    ghostRadius: 0,
    ghostStep: 0,
  },
  michaelbay: {
    horizontalHalf: 0.367 * FLARE_SIZE_SCALE,
    horizontalThickness: 0.0030 * FLARE_SIZE_SCALE,
    verticalHalf: 0.150 * FLARE_SIZE_SCALE,
    verticalThickness: 0.0030 * FLARE_SIZE_SCALE,
    haloRadius: 0,
    coreRadius: 0.01875,
    ringRadius: 0.105 * FLARE_SIZE_SCALE,
    ringThickness: 0.00375 * FLARE_SIZE_SCALE,
    ghostRadius: 0.01125,
    ghostStep: 0.18,
  },
};

export function flareAngularGeometry(
  mode: LensFlare,
): FlareAngularGeometry | null {
  return mode === "none" ? null : FLARE_ANGULAR[mode];
}

/** The scalar alpha/intensity multiplier; never feeds geometry sizes. */
export function lensFlareStrength(
  align: number,
  discSize: number,
  exposure: number,
  brightness: number,
  boost: number = 10 ** (20 / 20),
): number {
  const s = Math.min(1.0, Math.max(0.0, (discSize - 0.035) / 0.055));
  return align * align * (0.75 + 0.6 * s) * exposure * brightness * boost;
}

export interface SunVisibilitySample {
  readonly centerHit: boolean;
  readonly edgeHits: number;
  readonly scale: number;
  /** Flare anchor direction in world space: sun centre when visible,
   *  otherwise the average of the unoccluded edge rays. */
  readonly center: FlareVec3;
}

export interface SmoothedSunVisibility {
  readonly centerHit: boolean;
  readonly edgeHits: number;
  readonly scale: number;
  readonly center: FlareVec3;
}

/** Exponential moving average for the flare visibility size + position
 *  (and the glare that shares the scale), so ray changes never step. */
export class FlareVisibilityEma {
  private scaleValue = 1.0;
  private centerValue: FlareVec3 = [1, 0, 0];
  private initialized = false;

  constructor(readonly tauSeconds: number = 0.12) {}

  reset(): void {
    this.scaleValue = 1.0;
    this.centerValue = [1, 0, 0];
    this.initialized = false;
  }

  update(sample: SunVisibilitySample, dtSeconds: number):
      SmoothedSunVisibility {
    if (!this.initialized) {
      this.initialized = true;
      this.scaleValue = sample.scale;
      this.centerValue = normalize3(sample.center);
      return { ...sample, scale: this.scaleValue, center: this.centerValue };
    }
    const dt = Math.max(0.0, Number.isFinite(dtSeconds) ? dtSeconds : 0.0);
    const alpha = 1.0 - Math.exp(-dt / Math.max(1e-4, this.tauSeconds));
    this.scaleValue += (sample.scale - this.scaleValue) * alpha;
    const target = normalize3(sample.center);
    this.centerValue = normalize3([
      this.centerValue[0] + (target[0] - this.centerValue[0]) * alpha,
      this.centerValue[1] + (target[1] - this.centerValue[1]) * alpha,
      this.centerValue[2] + (target[2] - this.centerValue[2]) * alpha,
    ]);
    return {
      centerHit: sample.centerHit,
      edgeHits: sample.edgeHits,
      scale: this.scaleValue,
      center: this.centerValue,
    };
  }
}

/** Flare size multiplier from the 5 sun-visibility rays: no hits -> no
 *  flare; a single edge ray -> the current size; all five rays (centre
 *  hit) -> 2.5x; centre blocked but edges visible -> between 1x and 2.5x. */
export function flareVisibilityScale(centerHit: boolean,
                                     edgeHits: number): number {
  if (!centerHit) {
    return 0.0;
  }
  const edges = Math.max(0, Math.min(4, Math.round(edgeHits)));
  const totalRays = 1 + edges;
  return 1.0 + (totalRays - 1) * (1.5 / 4.0);
}

/** Long exponential moving average for HDR exposure changes (ray-count
 *  dimming), so brightness eases over seconds instead of stepping. */
export class ExposureEma {
  private value: number | null = null;

  constructor(readonly tauSeconds: number = 2.0) {}

  reset(): void {
    this.value = null;
  }

  update(target: number, dtSeconds: number): number {
    if (!Number.isFinite(target) || target <= 0.0) {
      return this.value ?? 1.0;
    }
    if (this.value === null) {
      this.value = target;
      return this.value;
    }
    const dt = Math.max(0.0,
      Number.isFinite(dtSeconds) ? Math.min(0.1, dtSeconds) : 0.0);
    const alpha = 1.0 - Math.exp(-dt / Math.max(1e-4, this.tauSeconds));
    this.value += (target - this.value) * alpha;
    return this.value;
  }
}

/** Dynamic HDR exposure gain from the number of unoccluded sun rays:
 *  0 rays -> +2 dB, 1 ray -> 0 dB, 2..4 rays -> interpolate toward baseDim,
 *  5 rays -> baseDim (max dim). */
export function flareRayExposureGain(rays: number, baseDim: number): number {
  const count = Math.max(0, Math.min(5, Math.round(rays)));
  if (count <= 0) {
    return 10 ** (2 / 20);
  }
  if (count === 1) {
    return 1.0;
  }
  const dim = Math.max(1e-4, Math.min(1.0, baseDim));
  return Math.pow(dim, (count - 1) / 4);
}

/** Flare strength 0..1 from the number of unoccluded sun rays; zero unless
 *  the central ray is unoccluded. */
export function flareRayStrength(centerHit: boolean,
                                 edgeHits: number): number {
  if (!centerHit) {
    return 0.0;
  }
  const edges = Math.max(0, Math.min(4, Math.round(edgeHits)));
  return (1 + edges) / 5.0;
}

const SUN_EDGE_SAMPLES: readonly (readonly [number, number])[] = [
  [0.37, 1.00], [1.94, 0.86], [3.41, 0.94], [4.79, 0.78],
];

/** Cast one ray from eye to the sun centre plus four rays to the sun's
 *  edge; terrain occlusion reduces the flare size (0 = no flare). */
export function sampleSunVisibility(
  eye: FlareVec3,
  sunDir: FlareVec3,
  discSize: number,
  rayBlocked: (origin: FlareVec3, direction: FlareVec3) => boolean,
): SunVisibilitySample {
  const sun = normalize3(sunDir);
  const upRef: FlareVec3 = Math.abs(sun[2]) > 0.999 ? [1, 0, 0] : [0, 0, 1];
  const tangent = normalize3([
    upRef[0] - sun[0] * dot3(upRef, sun),
    upRef[1] - sun[1] * dot3(upRef, sun),
    upRef[2] - sun[2] * dot3(upRef, sun),
  ]);
  const bitangent = normalize3(cross3(sun, tangent));
  const centerHit = !rayBlocked(eye, sun);
  let edgeHits = 0;
  let sum: FlareVec3 = [0, 0, 0];
  for (const [angle, radiusFactor] of SUN_EDGE_SAMPLES) {
    const offset = Math.tan(discSize * radiusFactor);
    const direction = normalize3([
      sun[0] + tangent[0] * offset * Math.cos(angle)
        + bitangent[0] * offset * Math.sin(angle),
      sun[1] + tangent[1] * offset * Math.cos(angle)
        + bitangent[1] * offset * Math.sin(angle),
      sun[2] + tangent[2] * offset * Math.cos(angle)
        + bitangent[2] * offset * Math.sin(angle),
    ]);
    if (!rayBlocked(eye, direction)) {
      edgeHits += 1;
      sum = [sum[0] + direction[0], sum[1] + direction[1],
        sum[2] + direction[2]];
    }
  }
  const center = centerHit
    ? sun
    : edgeHits > 0 ? normalize3(sum) : sun;
  return {
    centerHit,
    edgeHits,
    scale: flareVisibilityScale(centerHit, edgeHits),
    center,
  };
}

/** Pure terrain march used by the CPU/tests when no analytic ray caster
 *  is supplied. */
export function terrainRayBlocked(
  eye: FlareVec3,
  direction: FlareVec3,
  heightAt: (x: number, y: number) => number,
  maxDistance: number = 50000.0,
): boolean {
  if (direction[2] < 0.0) {
    return true;                         // below the horizon: earth-blocked
  }
  let t = 4.0;
  for (let guard = 0;
       guard < MAX_LENS_FLARE_RAY_STEPS && t <= maxDistance; guard++) {
    const x = eye[0] + direction[0] * t;
    const y = eye[1] + direction[1] * t;
    const z = eye[2] + direction[2] * t;
    if (z <= heightAt(x, y)) {
      return true;
    }
    t += Math.max(4.0, t * 0.06);
  }
  return false;
}

export interface LensFlareGeometry {
  readonly mode: Exclude<LensFlare, "none">;
  readonly sun: FlarePoint;
  readonly center: FlarePoint;
  readonly horizontal: FlareStreak;
  readonly vertical: FlareStreak;
  readonly haloRadius: number;
  readonly coreRadius: number;
  readonly ringRadius: number;
  readonly ringThickness: number;
  readonly ghosts: readonly FlareGhost[];
  readonly smallStreaks: readonly FlareSmallStreak[];
}

/** A screen-axis-aligned streak through the sun. */
export function screenStreak(
  sun: FlarePoint,
  length: number,
  thickness: number,
  axis: "horizontal" | "vertical",
): FlareStreak {
  if (axis === "horizontal") {
    return {
      start: { x: sun.x - length, y: sun.y },
      end: { x: sun.x + length, y: sun.y },
      thickness,
    };
  }
  return {
    start: { x: sun.x, y: sun.y - length },
    end: { x: sun.x, y: sun.y + length },
    thickness,
  };
}

/** Ghost discs along the screen-space line through the sun and centre. */
export function screenGhosts(
  sun: FlarePoint,
  center: FlarePoint,
  height: number,
  step: number = 0.18,
  scaleOverride?: number,
): readonly FlareGhost[] {
  const dx = center.x - sun.x;
  const dy = center.y - sun.y;
  const scale = scaleOverride ?? height / 0.375;
  const ringRadius = FLARE_ANGULAR.michaelbay.ringRadius * scale;
  const bigRadius = BIG_GHOST_RING_FRACTION * ringRadius;
  const ghosts: FlareGhost[] = [];
  for (let index = 1; index <= 5; index++) {
    const size = GHOST_SIZE_PATTERN[index - 1] ?? 1.0;
    for (const side of [-1, 1] as const) {
      const offset = side * step * index;
      ghosts.push({
        x: sun.x + dx * (1 + offset),
        y: sun.y + dy * (1 + offset),
        radius: Math.max(0.5, bigRadius * size),
        index,
        side,
        hollow: index === 3,
      });
    }
  }
  return ghosts;
}

export function smallFlareStreaks(
  center: FlarePoint,
  outerRingRadius: number,
  scale: number,
  rollRad: number = 0.0,
  centralGlowRadius: number = 0.0,
): readonly FlareSmallStreak[] {
  const length = SMALL_STREAK_RING_FRACTION * outerRingRadius;
  const thickness = Math.max(1.5, 0.0024 * scale);
  const glowRadius = SMALL_STREAK_GLOW_MULTIPLIER * centralGlowRadius;
  const streaks: FlareSmallStreak[] = [];
  for (let i = 0; i < SMALL_STREAK_COUNT; i++) {
    // Star rays emanating from the flare centre in 7 directions; the whole
    // star rolls opposite the aircraft bank.
    const angle = rollRad + (i / SMALL_STREAK_COUNT) * Math.PI * 2.0;
    const dx = Math.cos(angle) * length;
    const dy = Math.sin(angle) * length;
    streaks.push({
      start: { x: center.x, y: center.y },
      end: { x: center.x + dx, y: center.y + dy },
      thickness,
      glowRadius,
      colour: SMALL_STREAK_COLOURS[i % SMALL_STREAK_COLOURS.length]!,
      index: i,
    });
  }
  return streaks;
}

/** Pixel-space geometry helper (legacy drawing/tests): sizes come from
 *  the fixed angular constants × the screen's focal scale only, never
 *  from strength/brightness/exposure. */
export function lensFlareGeometry(
  mode: LensFlare,
  sunX: number,
  sunY: number,
  width: number,
  height: number,
  _strength: number = 1.0,
  sizeScale: number = 1.0,
  focal?: number,
  centerY: number = height * 0.5,
  rollRad: number = 0.0,
): LensFlareGeometry | null {
  if (mode === "none") {
    return null;
  }
  const angular = FLARE_ANGULAR[mode];
  const sun = { x: sunX, y: sunY };
  const center = { x: width * 0.5, y: centerY };
  const scale = (focal ?? height / 0.375) * Math.max(0.0, sizeScale);
  const outerRingRadius = FLARE_ANGULAR.michaelbay.ringRadius * scale;
  const centralGlowRadius = mode === "panavision"
    ? angular.haloRadius * scale : angular.coreRadius * scale;
  const smallStreaks = smallFlareStreaks(sun, outerRingRadius, scale, rollRad,
    centralGlowRadius);
  if (mode === "panavision") {
    return {
      mode,
      sun,
      center,
      horizontal: screenStreak(sun, angular.horizontalHalf * scale,
        Math.max(1.5, angular.horizontalThickness * scale), "horizontal"),
      vertical: screenStreak(sun, angular.verticalHalf * scale,
        Math.max(1.0, angular.verticalThickness * scale), "vertical"),
      haloRadius: angular.haloRadius * scale,
      coreRadius: 0,
      ringRadius: 0,
      ringThickness: 0,
      ghosts: [],
      smallStreaks,
    };
  }
  return {
    mode,
    sun,
    center,
    horizontal: screenStreak(sun, angular.horizontalHalf * scale,
      Math.max(2.0, angular.horizontalThickness * scale), "horizontal"),
    vertical: screenStreak(sun, angular.verticalHalf * scale,
      Math.max(2.0, angular.verticalThickness * scale), "vertical"),
    haloRadius: 0,
    coreRadius: angular.coreRadius * scale,
    ringRadius: angular.ringRadius * scale,
    ringThickness: Math.max(1.0, angular.ringThickness * scale),
    ghosts: screenGhosts(sun, center, height, angular.ghostStep, scale),
    smallStreaks,
  };
}

function clamp01(value: number): number {
  return Math.max(0.0, Math.min(1.0, value));
}

function normalize3(v: FlareVec3): FlareVec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  return len > 1e-12 ? [v[0] / len, v[1] / len, v[2] / len] : [1, 0, 0];
}

function dot3(a: FlareVec3, b: FlareVec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a: FlareVec3, b: FlareVec3): FlareVec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function lift(tint: FlareVec3, amount: number): FlareVec3 {
  return [
    tint[0] + (1.0 - tint[0]) * amount,
    tint[1] + (1.0 - tint[1]) * amount,
    tint[2] + (1.0 - tint[2]) * amount,
  ];
}

function mix3(a: FlareVec3, b: FlareVec3, t: number): FlareVec3 {
  return [
    a[0] * (1 - t) + b[0] * t,
    a[1] * (1 - t) + b[1] * t,
    a[2] * (1 - t) + b[2] * t,
  ];
}

/** Evaluate the continuous eye-polar flare field for one eye ray.
 *  `rayEye` and `sunEye` are unit directions in the shared eye frame
 *  (x forward, y right, z up); `tint` is normalised RGB; `intensity` is
 *  the alpha/gain scalar (geometry never changes with it). */
export function eyePolarFlare(
  rayEye: FlareVec3,
  sunEye: FlareVec3,
  mode: LensFlare,
  intensity: number,
  tint: FlareVec3,
  sizeScale: number = 1.0,
): FlareVec3 {
  const geometry = flareAngularGeometry(mode);
  if (geometry === null || intensity <= 0.0 || sizeScale <= 0.0) {
    return [0, 0, 0];
  }
  const ray = normalize3(rayEye);
  const sun = normalize3(sunEye);
  const theta = Math.acos(Math.max(-1.0, Math.min(1.0, dot3(ray, sun))))
    / sizeScale;
  // Fixed eye reference tangent: the eye's right axis (fallback up when
  // the sun is exactly on the right axis). Independent of pane yaw/roll.
  const reference: FlareVec3 = Math.abs(sun[1]) > 0.999
    ? [0, 0, 1] : [0, 1, 0];
  let tangent: FlareVec3 = [
    reference[0] - sun[0] * dot3(reference, sun),
    reference[1] - sun[1] * dot3(reference, sun),
    reference[2] - sun[2] * dot3(reference, sun),
  ];
  tangent = normalize3(tangent);
  const bitangent = normalize3(cross3(sun, tangent));
  const rel = [
    ray[0] - sun[0] * dot3(ray, sun),
    ray[1] - sun[1] * dot3(ray, sun),
    ray[2] - sun[2] * dot3(ray, sun),
  ] as const;
  const phi = Math.atan2(dot3(rel, bitangent), dot3(rel, tangent));
  const u = theta * Math.cos(phi);
  const v = theta * Math.sin(phi);

  const add = (base: FlareVec3, c: FlareVec3, scale: number): FlareVec3 => [
    base[0] + c[0] * scale,
    base[1] + c[1] * scale,
    base[2] + c[2] * scale,
  ];
  let colour: FlareVec3 = [0, 0, 0];
  if (mode === "panavision") {
    const along = Math.max(1.0 - Math.abs(u) / geometry.horizontalHalf, 0.0);
    const crossV = Math.exp(-(v * v)
      / Math.max(geometry.horizontalThickness ** 2, 1e-10));
    colour = add(colour, lift(tint, 0.30),
      Math.pow(along, 1.6) * crossV * 0.55 * intensity);
    const haloR = Math.exp(-(theta * theta)
      / Math.max(geometry.haloRadius ** 2, 1e-10));
    colour = add(colour, lift(tint, 0.30), haloR * 0.22 * intensity);
    const valong = Math.max(1.0 - Math.abs(v) / geometry.verticalHalf, 0.0);
    const ucross = Math.exp(-(u * u)
      / Math.max(geometry.verticalThickness ** 2, 1e-10));
    colour = add(colour, lift(tint, 0.50),
      Math.pow(valong, 1.6) * ucross * 0.18 * intensity);
    return colour;
  }
  // MichaelNerd family.
  const coreR = Math.exp(-(theta * theta)
    / Math.max(geometry.coreRadius ** 2, 1e-10));
  colour = add(colour, [1, 1, 1], coreR * 0.50 * intensity);
  const halong = Math.max(1.0 - Math.abs(u) / geometry.horizontalHalf, 0.0);
  const hcross = Math.exp(-(v * v)
    / Math.max(geometry.horizontalThickness ** 2, 1e-10));
  colour = add(colour, lift(tint, 0.25),
    Math.pow(halong, 1.4) * hcross * 0.50 * intensity);
  const valong = Math.max(1.0 - Math.abs(v) / geometry.verticalHalf, 0.0);
  const vcross = Math.exp(-(u * u)
    / Math.max(geometry.verticalThickness ** 2, 1e-10));
  colour = add(colour, lift(tint, 0.25),
    Math.pow(valong, 1.4) * vcross * 0.30 * intensity);
  const ringD = (theta - geometry.ringRadius)
    / Math.max(geometry.ringThickness, 1e-6);
  const ring = Math.exp(-(ringD * ringD));
  colour = add(colour, lift(tint, 0.30), ring * 0.10 * intensity);

  const forward: FlareVec3 = [1, 0, 0];
  const forwardDot = dot3(forward, sun);
  const forwardTheta = Math.acos(Math.max(-1.0, Math.min(1.0, forwardDot)));
  let uc = 0.0;
  let vc = 0.0;
  if (Math.abs(forwardDot) < 0.999999) {
    const relF = [
      forward[0] - sun[0] * forwardDot,
      forward[1] - sun[1] * forwardDot,
      forward[2] - sun[2] * forwardDot,
    ] as const;
    const phiF = Math.atan2(dot3(relF, bitangent), dot3(relF, tangent));
    uc = forwardTheta * Math.cos(phiF) / sizeScale;
    vc = forwardTheta * Math.sin(phiF) / sizeScale;
  }
  const ghostCols: readonly FlareVec3[] = [
    lift(tint, 0.10),
    mix3(tint, [120 / 255, 190 / 255, 255 / 255], 0.45),
    mix3(tint, [200 / 255, 140 / 255, 255 / 255], 0.45),
  ];
  for (let index = 1; index <= 5; index++) {
    for (const side of [-1, 1] as const) {
      const offset = side * geometry.ghostStep * index;
      const gu = uc * (1.0 + offset);
      const gv = vc * (1.0 + offset);
      const d2 = (u - gu) * (u - gu) + (v - gv) * (v - gv);
      const g = Math.exp(-d2 / Math.max(geometry.ghostRadius ** 2, 1e-10));
      const col = ghostCols[(index + (side === 1 ? 0 : 1)) % 3]!;
      colour = add(colour, col, g * 0.10 * intensity);
    }
  }
  void clamp01;
  return colour;
}
