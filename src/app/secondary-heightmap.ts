/**
 * Secondary (low-resolution) heightmap: a 256×256 2D vector field (vx, vy),
 * mostly southward (-X) with east/west deviations.
 *
 * The erosion toggle uses the field only when sampling the heightmap:
 *   (x1, y1) = (x - k * weight(slope) * vx, y - k * weight(slope) * vy)
 * and samples the heightmap at that shifted point instead of pushing mesh
 * vertices or modifying the baked height arrays. Steep walls erode fully;
 * gentle slopes erode next to none.
 */

export const SECONDARY_TEX = 256;
/** Erosion sample-coordinate offset k: two near-field terrain quads
 *  (NEAR_CELL = 12 m), so a unit vector displaces by 24 m. */
export const EROSION_K = 24.0;
/** Slope (rise/run) where erosion starts / reaches full displacement. */
export const EROSION_SLOPE_MIN = 0.15;
export const EROSION_SLOPE_MAX = 0.55;
/** Elevation gain (m) at full erosion push. */
export const EROSION_LIFT_M = 2.0;

/** Smoothstep steepness weight: 0 on gentle ground, 1 on steep walls. */
export function steepnessWeight(slope: number): number {
  const t = Math.max(0.0, Math.min(1.0,
    (slope - EROSION_SLOPE_MIN) / (EROSION_SLOPE_MAX - EROSION_SLOPE_MIN)));
  return t * t * (3.0 - 2.0 * t);
}

/** Strong pushes lift elevation; quadratic so gentle slopes get none. */
export function erosionLift(weight: number): number {
  return EROSION_LIFT_M * weight * weight;
}

export interface SecondaryVector {
  readonly vx: number;
  readonly vy: number;
}

export interface MapPoint {
  readonly x: number;
  readonly y: number;
}

/** Bilinear sample of a low-resolution interleaved (vx,vy) grid at world
 *  coordinates; grid texel centers sit at (index + 0.5) * texel. */
export function sampleSecondaryGrid(
  field: Float32Array,
  size: number,
  texel: number,
  x: number,
  y: number,
): SecondaryVector {
  const gx = x / texel - 0.5;
  const gy = y / texel - 0.5;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const sx = gx - ix;
  const sy = gy - iy;
  const wrap = (value: number): number => ((value % size) + size) % size;
  const x0 = wrap(ix);
  const y0 = wrap(iy);
  const x1 = wrap(ix + 1);
  const y1 = wrap(iy + 1);
  const at = (xx: number, yy: number, c: number): number =>
    field[(yy * size + xx) * 2 + c]!;
  const sample = (c: number): number => {
    const a = at(x0, y0, c) + (at(x1, y0, c) - at(x0, y0, c)) * sx;
    const b = at(x0, y1, c) + (at(x1, y1, c) - at(x0, y1, c)) * sx;
    return a + (b - a) * sy;
  };
  const vx = sample(0);
  const vy = sample(1);
  const length = Math.hypot(vx, vy);
  return length > 1e-9
    ? { vx: vx / length, vy: vy / length }
    : { vx: -1.0, vy: 0.0 };
}

/** Shifted heightmap sample point for a vector field sample. */
export function erosionSamplePoint(
  x: number,
  y: number,
  vector: SecondaryVector,
  k: number = EROSION_K,
): MapPoint {
  return { x: x - k * vector.vx, y: y - k * vector.vy };
}
