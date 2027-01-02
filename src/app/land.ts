/**
 * The landscape's land-use plan — a PROCEDURAL, TILEABLE high-level
 * texture over the world.
 *
 * The LOW-level texture is the terrain palette texture (src/app/ground.ts); this
 * module is the HIGH-level texture — a multidimensional ground
 * MATERIAL: every texel carries not just its colour class but its
 * HEIGHT. The 512x512 map of 16 m texels (repeating every 8192 m,
 * generated at load from PERIODIC value noise — quintic-interpolated
 * lattice hashes; deterministic: the same lake sits in the same place
 * in every flight, every frame, on every machine) decides what each
 * square IS — grass, dry, rocky, forest, WATER — and how HIGH it
 * stands: rivers and lakes at LEVEL 0, land rising from the waterline,
 * rocky highlands rising to
 * ~1000 ft. The AIRFIELD is carved to a flat plateau at 95 ft (the
 * runway — the physics world's AIRFIELD, one shared shape), rimmed
 * by a smooth blend into the natural terrain.
 *
 * The classifier reads three noise fields:
 *   h — land height (3 octaves): the lowlands hold the LAKES, the
 *       highlands are ROCKY scree;
 *   m — moisture (2 octaves): moist midlands grow FOREST, dry uplands
 *       turn the yellow-brown DRY grass;
 *   r — the river field: where r crosses its midline a RIVER band
 *       meanders, kept to the lowlands.
 * Every water body wears a DRY shore ring (sandy banks).
 *
 * The AIRFIELD is carved: an ellipse of plain grass under and around
 * the runway, so the field never lands in a lake or on a scree.
 *
 * The ROADS are a separate analytic grid (two families, 4 km apart)
 * with a hamlet of houses at each crossing — kept off the water and
 * out of the airfield. The Flora plants trees from the same map:
 * dense in the forests, lone specimens on the grass and the dry, none
 * on rock or water.
 */

import { AIRFIELD, RUNWAY, TAXIWAYS, APRONS } from "../core/world.js";
import {
  EROSION_K, SECONDARY_TEX, erosionLift, erosionSamplePoint,
  sampleSecondaryGrid, steepnessWeight, type SecondaryVector,
} from "./secondary-heightmap.js";
export {
  EROSION_K, EROSION_LIFT_M, EROSION_SLOPE_MAX, EROSION_SLOPE_MIN,
  SECONDARY_TEX, erosionLift, steepnessWeight,
} from "./secondary-heightmap.js";
export { RUNWAY, TAXIWAYS, APRONS, isOnRunway, isOnTaxiway, isOnApron, isOnPaved } from "../core/world.js";
export type { Apron, Taxiway } from "../core/world.js";

/** The landscape's biomes: the base palettes the terrain texture paints in. */
export enum Biome {
  Grass = 0,
  Dry = 1,
  Rocky = 2,
  Forest = 3,
  Water = 4,
  Bog = 5,
}

/** The world's light direction — the one sun the whole landscape obeys
 *  (the terrain's relief shading, the objects' face shades, the
 *  shadows, the glare): noon sun in the south, elevation ~20°, unit length. */
export const SUN_DIR: readonly [number, number, number] = (() => {
  const v = [-0.88, 0.0, 0.35];
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
})();

/** The terrain's tallest hill, metres (~1000 ft). */
export const TERRAIN_MAX = 305.0;
/** The airfield's flat carve: the ellipse of plateau ground the runway
 *  lives on (the shape shared with the physics world's AIRFIELD),
 *  rimmed by a smooth roll into the natural terrain. */
export const FIELD = { cx: AIRFIELD.cx, rx: AIRFIELD.rx, ry: AIRFIELD.ry, rim: 4.0 };
/** The plateau's height: 95 ft — the runway's flat ground. The
 *  aircraft's 100 ft takeoff datum is this plus 5 ft of landing gear,
 *  so standing on the runway the instruments read 100 ft. */
export const FIELD_ELEV = AIRFIELD.elev;

/** A tree, in world metres. */
export interface TreeSpot {
  x: number;        // trunk base
  y: number;
  h: number;        // total height
  r: number;        // canopy radius
  conifer: boolean; // cone or round canopy
  shade: number;     // canopy tint variation
}

/** A boulder on the rocky terrain, in world metres. */
export interface BoulderSpot {
  x: number;
  y: number;
  h: number;
  r: number;
  shade: number;
  kind: number;
  pad: number;
}

/** A cloud, in world metres: the centre of its puff cluster. */
export interface CloudSpot {
  x: number;
  y: number;
  alt: number;        // the cluster's base altitude
  r: number;          // the cluster's horizontal radius
  seedX: number;      // the lattice cell — the cluster's dice
  seedY: number;
}

/** A house, in world metres. */
export interface HouseSpot {
  x: number;
  y: number;
  w: number;             // wall width
  d: number;             // wall depth
  wallH: number;         // wall height
  roofH: number;         // ridge height above the walls
  along: "x" | "y";      // the ridge axis
}

/** Deterministic [0, 1) hash of two integers and a salt — the whole
 *  landscape, noise and flora alike, grows from this one function. */
export function hash01(ix: number, iy: number, salt: number): number {
  let h = (ix * 374761393 + iy * 668265263 + salt * 2246822519) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

// --- the procedural map -----------------------------------------------------

/** The high-level texture: 512x512 texels of 16 m, tiling every 8 km. */
const TEX = 512;
const TEX_MASK = TEX - 1;                    // 512 is a power of two: wrapping is a mask
const TEXEL = 16.0;
const PERIOD = TEX * TEXEL;               // 8192 m — the map's period

/** Periodic value noise: a lattice of freq x freq hashed points per map
 *  period, quintic-interpolated. Integer freq keeps the noise — and so
 *  the whole map — seamlessly tileable. */
function vnoise(u: number, v: number, freq: number, salt: number): number {
  const gx = u * freq;
  const gy = v * freq;
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const smooth = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10);
  const fx = smooth(gx - x0);
  const fy = smooth(gy - y0);
  const wrap = (i: number): number => i - Math.floor(i / freq) * freq;
  const n00 = hash01(wrap(x0), wrap(y0), salt);
  const n10 = hash01(wrap(x0 + 1), wrap(y0), salt);
  const n01 = hash01(wrap(x0), wrap(y0 + 1), salt);
  const n11 = hash01(wrap(x0 + 1), wrap(y0 + 1), salt);
  const a = n00 + (n10 - n00) * fx;
  const b = n01 + (n11 - n01) * fx;
  return a + (b - a) * fy;
}

/** The classifier's thresholds on the noise fields. */
const WATER_LEVEL = 0.32;      // h below: lakes and seas
/** Fixed deep-water margins: anything this far below the waterline is
 *  fully deep (capped, not normalized to the deepest point). Water
 *  close to the coastline stays shallow; away from the coast is deep. */
const WATER_DEEP_MARGIN = 1.0 / 31.0;
const ROCK_LEVEL = 0.71;       // h above: rocky highlands
const FOREST_M = 0.63;         // moist midlands grow forest
const DRY_M = 0.40;            // dry uplands turn yellow
const DRY_H = 0.52;
const RIVER_W = 0.030;         // the river band, in the r field
/** Maximum river carve depth (metres) subtracted from the terrain height
 *  at the river centre, plus a wider shallow shoulder. Rivers are purely
 *  heightmap modification: height = terrain - river carve; water fills
 *  wherever the resulting height is below the sea plane. */
const RIVER_DEPTH_M = 6.0;
const RIVER_SHOULDER_M = 2.0;
const WATER_MAX_DEPTH_M = 10.0;
/** The LAND's floor: land starts at the waterline (0 m). */
const LAND_MIN = 0.0;
/** Wet bog/mud terrain bands by HEIGHTMAP elevation: below 2 m the
 *  shoreline is high-probability bog or mud; inland bog patches can
 *  also appear in low/mid elevations. */
const BOG_SHORE_LOW = 0.5;
const BOG_SHORE_HIGH = 2.0;
const BOG_INLAND_LOW = 140.0;
const BOG_INLAND_HIGH = 240.0;

/** Smoothstep helper for the continuous render weights. */
function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** Land-biome blend half-widths in noise units. The raw noise gradient is
 *  ~0.002/m, so these give ~35-45 m curved transitions across several 16 m
 *  texels instead of contour-like bands narrower than one texel. The water
 *  edge stays crisp because the height field uses the water weight directly. */
const ROCK_BLEND = 0.045;
const DRY_MOIST_BLEND = 0.045;
const DRY_HEIGHT_BLEND = 0.035;
const FOREST_BLEND = 0.045;

/** The land height noise field at normalized (u, v). */
function landHeight(u: number, v: number): number {
  return 0.55 * vnoise(u, v, 6, 21)
       + 0.28 * vnoise(u, v, 13, 22)
       + 0.17 * vnoise(u, v, 27, 23);
}

/** Low-resolution 256×256 secondary heightmap: a world-space 2D vector
 *  field (vx, vy), mostly southward (-X) with east/west deviations. */
export const SECONDARY_TEXEL = PERIOD / SECONDARY_TEX;
const SECONDARY_VECTOR: Float32Array =
  new Float32Array(SECONDARY_TEX * SECONDARY_TEX * 2);

function secondaryFieldAt(wxRaw: number, wyRaw: number): SecondaryVector {
  const u = wxRaw / PERIOD;
  const v = wyRaw / PERIOD;
  const deviation = Math.max(-0.75, Math.min(0.75,
    (vnoise(u, v, 2, 61) - 0.5) * 1.2
    + (vnoise(u, v, 4, 62) - 0.5) * 0.45));
  return { vx: -Math.cos(deviation), vy: Math.sin(deviation) };
}

for (let ty = 0; ty < SECONDARY_TEX; ty++) {
  for (let tx = 0; tx < SECONDARY_TEX; tx++) {
    const wx = (tx + 0.5) * SECONDARY_TEXEL;
    const wy = (ty + 0.5) * SECONDARY_TEXEL;
    const vector = secondaryFieldAt(wx, wy);
    const si = (ty * SECONDARY_TEX + tx) * 2;
    SECONDARY_VECTOR[si] = vector.vx;
    SECONDARY_VECTOR[si + 1] = vector.vy;
  }
}

function sampleSecondaryVectorAt(x: number, y: number): SecondaryVector {
  return sampleSecondaryGrid(
    SECONDARY_VECTOR, SECONDARY_TEX, SECONDARY_TEXEL, x, y);
}

/** The world's tileable ground plan, one Biome per texel. */
const MAP: Uint8Array = new Uint8Array(TEX * TEX);
/** The same map's HEIGHT channel, metres above level 0. */
const HEIGHT: Float32Array = new Float32Array(TEX * TEX);
/** Normalized water depth per texel (0 shallow shore, 1 deepest). */
const WATER_DEPTH: Uint8Array = new Uint8Array(TEX * TEX);
/** Smooth render weights per texel: RGBA = water, dry, rocky, forest;
 *  grass is the remainder. The GPU and CPU ground shaders blend the
 *  biome palettes continuously from these instead of snapping at hard
 *  texel borders (SyndiNERD's smooth terrain colours). */
const SMOOTH: Uint8Array = new Uint8Array(TEX * TEX * 4);
/** Smooth bog terrain weight per texel (0..1). */
const BOG: Uint8Array = new Uint8Array(TEX * TEX);

/** T43 rotated near-field copies of the same continuous field.
 *  768² at 16 m covers the rotated world square (±5592 m) inside
 *  ±6144 m, centred on the global origin (0, 0). */
export const ROT_TEX = 768;
export const ROT_PERIOD = ROT_TEX * TEXEL;
const SMOOTH_60: Uint8Array = new Uint8Array(ROT_TEX * ROT_TEX * 4);
const SMOOTH_120: Uint8Array = new Uint8Array(ROT_TEX * ROT_TEX * 4);
const BOG_60: Uint8Array = new Uint8Array(ROT_TEX * ROT_TEX);
const BOG_120: Uint8Array = new Uint8Array(ROT_TEX * ROT_TEX);
const WATER_DEPTH_60: Uint8Array = new Uint8Array(ROT_TEX * ROT_TEX);
const WATER_DEPTH_120: Uint8Array = new Uint8Array(ROT_TEX * ROT_TEX);
const HEIGHT_60: Float32Array = new Float32Array(ROT_TEX * ROT_TEX);
const HEIGHT_120: Float32Array = new Float32Array(ROT_TEX * ROT_TEX);
let erosionEnabled = true;

/** Runtime toggle for secondary-heightmap wall erosion. */
export function setErosionEnabled(enabled: boolean): void {
  erosionEnabled = enabled;
}

export function erosionEnabledOf(): boolean {
  return erosionEnabled;
}

/** Near-field hex sampling window (world metres from the camera). */
export const HEX_NEAR_RADIUS_M = 960.0;
export const HEX_FAR_FADE_M = 1280.0;

function wrapWorld(value: number): number {
  return value - Math.floor((value + PERIOD / 2) / PERIOD) * PERIOD;
}

const ROAD_SPACING_M = 4096.0;
const ROAD_LINE_M = 2560.0;
const ROAD_HALF_M = 4.0;
const ROAD_SMOOTH_SHOULDER_M = 64.0;

function foldRoadDistance(value: number): number {
  const d = value - ROAD_SPACING_M * Math.floor(value / ROAD_SPACING_M);
  return d > ROAD_SPACING_M / 2 ? d - ROAD_SPACING_M : d;
}

/** 1 on a road carriageway, fading smoothly to 0 at the shoulder. */
function roadSmoothMask(wx: number, wy: number): number {
  const dx = Math.abs(foldRoadDistance(wx - ROAD_LINE_M));
  const dy = Math.abs(foldRoadDistance(wy - ROAD_LINE_M));
  const distance = Math.min(dx, dy);
  return 1.0 - smoothstep(ROAD_HALF_M,
    ROAD_HALF_M + ROAD_SMOOTH_SHOULDER_M, distance);
}

interface FieldSample {
  readonly elev: number;
  readonly biome: Biome;
  readonly smooth: readonly [number, number, number, number];
  readonly bogOut: number;
  readonly waterDepthNorm: number;
}

/** Evaluate the continuous land-use field at a world point (metres). */
function fieldAt(wxRaw: number, wyRaw: number,
                 jagX: number, jagY: number): FieldSample {
  const u = wxRaw / PERIOD;
  const v = wyRaw / PERIOD;
  const h = landHeight(u, v);
  const riverMargin = Math.abs(vnoise(u, v, 5, 26) - 0.5) / RIVER_W;
  const m = 0.70 * vnoise(u, v, 9, 24)
          + 0.30 * vnoise(u, v, 21, 25);
  const wx = wrapWorld(wxRaw);
  const wy = wrapWorld(wyRaw);
  const t = Math.min(1.0, Math.max(0.0, (h - WATER_LEVEL) / 0.55));
  const ramp = LAND_MIN + (TERRAIN_MAX - LAND_MIN) * t ** 1.6;
  const below = Math.max(0.0, Math.min(1.0,
    (WATER_LEVEL - h) / WATER_DEEP_MARGIN));
  const baseElev = h < WATER_LEVEL
    ? -below * WATER_MAX_DEPTH_M : ramp;
  const riverBand = 1.0 - smoothstep(0.65, 1.25, riverMargin);
  const riverShoulder = 1.0 - smoothstep(0.9, 3.0, riverMargin);
  const riverCarve = RIVER_DEPTH_M * riverBand
    + RIVER_SHOULDER_M * riverShoulder;
  let elev = baseElev - riverCarve;
  let biome: Biome;
  if (elev <= 0.0) {
    biome = Biome.Water;
  } else if (h > ROCK_LEVEL) {
    biome = Biome.Rocky;
  } else {
    biome = m > FOREST_M ? Biome.Forest
      : m < DRY_M && h > DRY_H ? Biome.Dry
      : Biome.Grass;
  }
  const roadMask = roadSmoothMask(wx, wy);
  const rockMask = smoothstep(ROCK_LEVEL - 0.03, ROCK_LEVEL + 0.07, h);
  if (rockMask > 0.0 && elev > 0.0) {
    const r1 = 1.0 - Math.abs(2.0 * vnoise(u, v, 47, 31) - 1.0);
    const r2 = 1.0 - Math.abs(2.0 * vnoise(u, v, 89, 32) - 1.0);
    const r3 = 1.0 - Math.abs(2.0 * vnoise(u, v, 151, 33) - 1.0);
    const r4 = 1.0 - Math.abs(2.0 * vnoise(u, v, 197, 34) - 1.0);
    const r5 = vnoise(u, v, 251, 35);
    const jag = hash01(jagX, jagY, 36) - 0.5;
    const peakWeight = rockMask * (0.4 + 0.6 * t) * (1.0 - roadMask);
    elev += peakWeight * (18.0 * (r1 - 0.5) + 10.0 * (r2 - 0.5)
                        + 5.0 * (r3 - 0.5) + 8.0 * (r4 - 0.5)
                        + 22.0 * r1 * r1 + 18.0 * r5 * r5
                        + 12.0 * jag);
    elev = Math.max(LAND_MIN, Math.min(TERRAIN_MAX, elev));
  }
  const dx = (wx - FIELD.cx) / FIELD.rx;
  const dy = wy / FIELD.ry;
  const w = dx * dx + dy * dy;
  if (w < FIELD.rim) {
    if (w < 1.0) {
      elev = FIELD_ELEV;
      biome = Biome.Grass;
    } else {
      const r = (w - 1.0) / (FIELD.rim - 1.0);
      const s = r * r * (3.0 - 2.0 * r);
      const target = Math.max(elev, LAND_MIN);
      elev = FIELD_ELEV + (target - FIELD_ELEV) * s;
      biome = elev <= 0.0 ? Biome.Water : Biome.Grass;
    }
  }
  const bogNoise = 0.65 * vnoise(u, v, 7, 41)
    + 0.35 * vnoise(u, v, 19, 42);
  const shoreBand = 1.0 - smoothstep(BOG_SHORE_LOW, BOG_SHORE_HIGH,
                                     Math.max(0.0, elev));
  const bogProb = smoothstep(0.30, 0.48, bogNoise);
  const shoreBog = shoreBand * bogProb;
  const shoreMud = shoreBand * (1.0 - bogProb);
  const inlandBand = (1.0 - smoothstep(BOG_INLAND_LOW,
                                       BOG_INLAND_HIGH, Math.max(0.0, elev)))
    * (1.0 - shoreBand);
  const inlandBog = inlandBand * smoothstep(0.55, 0.72, bogNoise);
  const bogFraction = Math.max(shoreBog, inlandBog);
  const mudFraction = Math.min(shoreMud, 1.0 - bogFraction);
  if (w >= 1.0 && elev > 0.0 && biome !== Biome.Water) {
    if (bogFraction > 0.5) {
      biome = Biome.Bog;
    } else if (mudFraction > 0.5) {
      biome = Biome.Dry;
    }
  }
  const waterTexel = elev <= 0.0;
  const waterH = 1.0 - smoothstep(0.0, 0.2, elev);
  const wWater = waterTexel ? 1.0 : waterH;
  const land = 1.0 - wWater;
  const wRock = smoothstep(ROCK_LEVEL - ROCK_BLEND,
                           ROCK_LEVEL + ROCK_BLEND, h) * land
    * (1.0 - roadMask);
  const rem = land * (1.0 - wRock);
  const wBog = rem * bogFraction;
  const wMud = rem * mudFraction;
  const rem3 = Math.max(0.0, rem - wBog - wMud);
  const dryUp = (1.0 - smoothstep(DRY_M - DRY_MOIST_BLEND,
                                  DRY_M + DRY_MOIST_BLEND, m))
    * smoothstep(DRY_H - DRY_HEIGHT_BLEND,
                 DRY_H + DRY_HEIGHT_BLEND, h);
  const wDry = dryUp * rem3 + wMud;
  const wForest = smoothstep(FOREST_M - FOREST_BLEND,
                             FOREST_M + FOREST_BLEND, m)
    * rem3 * (1.0 - dryUp);
  const fieldMask = 1.0 - smoothstep(1.0, FIELD.rim, w);
  const keep = 1.0 - fieldMask;
  const wWaterOut = wWater * keep;
  const waterDepth = Math.max(0.0, -elev);
  const wRockOut = wRock * keep;
  const wDryOut = wDry * keep;
  const wForestOut = wForest * keep;
  const wBogOut = wBog * keep;
  const underwaterBog = 0.25 + 0.65 * (
    0.50 * vnoise(u, v, 7, 41)
    + 0.30 * vnoise(u, v, 19, 42)
    + 0.20 * vnoise(u, v, 47, 43));
  const bogOut = waterTexel ? underwaterBog * keep : wBogOut;
  return {
    elev,
    biome,
    smooth: [wWaterOut, wDryOut, wRockOut, wForestOut],
    bogOut,
    waterDepthNorm: Math.min(1.0, waterDepth / WATER_MAX_DEPTH_M),
  };
}

const STEEP_SLOPE = Math.tan(27 * Math.PI / 180);

function applySteepSlopes(height: Float32Array, smooth: Uint8Array,
                          bog: Uint8Array, map: Uint8Array | null,
                          n: number): void {
  for (let ty = 0; ty < n; ty++) {
    for (let tx = 0; tx < n; tx++) {
      const index = ty * n + tx;
      const si = index * 4;
      const water = smooth[si]! / 255;
      if (water >= 0.5) {
        continue;
      }
      const xL = (tx - 1 + n) % n;
      const xR = (tx + 1) % n;
      const yU = (ty - 1 + n) % n;
      const yD = (ty + 1) % n;
      const hL = height[ty * n + xL]!;
      const hR = height[ty * n + xR]!;
      const hU = height[yU * n + tx]!;
      const hD = height[yD * n + tx]!;
      const slope = Math.hypot((hR - hL) / (2 * TEXEL),
                               (hD - hU) / (2 * TEXEL));
      if (slope > STEEP_SLOPE) {
        const landW = 1 - water;
        const half = Math.round(landW * 127.5);
        smooth[si + 1] = half;
        smooth[si + 2] = half;
        smooth[si + 3] = 0;
        bog[index] = 0;
        if (map !== null) {
          map[index] = Biome.Rocky;
        }
      }
    }
  }
}

function generateMap(angleRad: number, n: number,
                     smooth: Uint8Array, bog: Uint8Array,
                     depth: Uint8Array, height: Float32Array,
                     map: Uint8Array | null): void {
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  const centered = n !== TEX;
  const half = n / 2;
  for (let ty = 0; ty < n; ty++) {
    const ly = centered
      ? (ty - half + 0.5) * TEXEL
      : (ty + 0.5) * TEXEL;
    for (let tx = 0; tx < n; tx++) {
      const lx = centered
        ? (tx - half + 0.5) * TEXEL
        : (tx + 0.5) * TEXEL;
      const wxRaw = c * lx - s * ly;
      const wyRaw = s * lx + c * ly;
      const cwX = wrapWorld(wxRaw);
      const cwY = wrapWorld(wyRaw);
      const jagX = Math.floor(cwX / TEXEL) & TEX_MASK;
      const jagY = Math.floor(cwY / TEXEL) & TEX_MASK;
      const sample = fieldAt(cwX, cwY, jagX, jagY);
      const index = ty * n + tx;
      const si = index * 4;
      smooth[si] = Math.round(Math.min(1, Math.max(0, sample.smooth[0])) * 255);
      smooth[si + 1] = Math.round(Math.min(1, Math.max(0, sample.smooth[1])) * 255);
      smooth[si + 2] = Math.round(Math.min(1, Math.max(0, sample.smooth[2])) * 255);
      smooth[si + 3] = Math.round(Math.min(1, Math.max(0, sample.smooth[3])) * 255);
      bog[index] = Math.round(
        Math.min(1, Math.max(0, sample.bogOut)) * 255);
      depth[index] = Math.round(sample.waterDepthNorm * 255);
      if (map !== null) {
        map[index] = sample.biome;
      }
      height[index] = Math.max(0.0, sample.elev);
    }
  }
  applySteepSlopes(height, smooth, bog, map, n);
}

generateMap(0, TEX, SMOOTH, BOG, WATER_DEPTH, HEIGHT, MAP);
generateMap(Math.PI / 3, ROT_TEX, SMOOTH_60, BOG_60,
  WATER_DEPTH_60, HEIGHT_60, null);
generateMap(2 * Math.PI / 3, ROT_TEX, SMOOTH_120, BOG_120,
  WATER_DEPTH_120, HEIGHT_120, null);

// The coarse-max pyramid over HEIGHT: each level's block carries the
// tallest height of its texels plus a one-texel ring (hermite
// heightAt's bilinear window reaches one texel over), so a ray
// provably above a block's max is above the terrain through it.
// Level l blocks are 2^l texels wide: 32 m to 2048 m at l = 1..7.
export const MAXMIP_LEVELS = 7;
const MAXMIP: Float32Array[] = [];
{
  let prev: Float32Array = HEIGHT;
  let prevSize = TEX;
  for (let lvl = 1; lvl <= MAXMIP_LEVELS; lvl++) {
    const size = TEX >> lvl;
    const cur = new Float32Array(size * size);
    for (let by = 0; by < size; by++) {
      for (let bx = 0; bx < size; bx++) {
        let m = 0.0;
        // the 2x2 children plus the ring of children around them
        for (let cy = 2 * by - 1; cy <= 2 * by + 2; cy++) {
          const wy = ((cy % prevSize) + prevSize) % prevSize;
          for (let cx = 2 * bx - 1; cx <= 2 * bx + 2; cx++) {
            const wx = ((cx % prevSize) + prevSize) % prevSize;
            const v = prev[wy * prevSize + wx];
            if (v > m) {
              m = v;
            }
          }
        }
        cur[by * size + bx] = m;
      }
    }
    MAXMIP.push(cur);
    prev = cur;
    prevSize = size;
  }
}

// --- the plan ----------------------------------------------------------------

/** The hamlet layout at each road crossing: offsets from the crossing
 *  and the ridge axis — twelve houses flanking the two roads. */
export const HAMLET: readonly (readonly [number, number, "x" | "y"])[] = [
  [34, 34, "x"], [34, 62, "y"], [62, 34, "y"], [62, 62, "x"],
  [34, -34, "y"], [62, -34, "x"], [34, -62, "x"], [-62, 34, "x"],
  [-34, 34, "y"], [-34, 62, "x"], [-34, -34, "x"], [-62, -34, "y"],
];

/** The world's tileable ground plan. */
export class LandUse {
  readonly period = PERIOD;      // the map repeats every 8 km
  readonly texel = TEXEL;        // one map texel, metres
  readonly roadHalf = 4.0;       // road carriageway halfwidth, m
  private readonly roadSpacing = 4096.0;  // one road per 4 km, each family
  private readonly roadLine = 2560.0;     // centrelines ≡ 2560 mod 4096

  /** The biome that owns the ground point. */
  biomeAt(x: number, y: number): Biome {
    const ix = Math.floor(x / TEXEL) & TEX_MASK;
    const iy = Math.floor(y / TEXEL) & TEX_MASK;
    return MAP[iy * TEX + ix] as Biome;
  }
  /** Whether (x, y) lies inside the airfield's flat carve — through
   *  the whole ellipse the terrain is exactly level 0. */
  inField(x: number, y: number): boolean {
    const fx = (x - FIELD.cx) / FIELD.rx;
    const fy = y / FIELD.ry;
    return fx * fx + fy * fy < 1.0;
  }

  /** The height channel, raw — the GPU pipeline's terrain texture
   *  (uploaded once at renderer creation). */
  heightsOf(): Float32Array {
    return HEIGHT;
  }

  /** The biome map, raw — the GPU pipeline's biome texture. */
  biomesOf(): Uint8Array {
    return MAP;
  }

  /** The smooth render-weight map, raw — RGBA = water, dry, rocky,
   *  forest; grass is the remainder (GPU's smooth colour texture). */
  smoothWeightsOf(): Uint8Array {
    return SMOOTH;
  }

  /** The smooth bog terrain-weight map, raw (GPU's bog texture). */
  bogsOf(): Uint8Array {
    return BOG;
  }

  /** Normalized water-depth map, raw (0 shallow, 1 deep). */
  waterDepthsOf(): Uint8Array {
    return WATER_DEPTH;
  }

  /** Low-resolution 256×256 secondary heightmap: interleaved (vx, vy)
   *  world-space vector field, mostly southward with east/west deviations. */
  secondaryHeightmapOf(): Float32Array {
    return SECONDARY_VECTOR;
  }

  /** Alias for secondaryHeightmapOf(). */
  secondaryMapOf(): Float32Array {
    return SECONDARY_VECTOR;
  }

  /** Bilinear secondary vector at a world point. */
  secondaryHeightmapAt(x: number, y: number): SecondaryVector {
    return sampleSecondaryVectorAt(x, y);
  }

  smoothWeights60Of(): Uint8Array { return SMOOTH_60; }
  smoothWeights120Of(): Uint8Array { return SMOOTH_120; }
  bogs60Of(): Uint8Array { return BOG_60; }
  bogs120Of(): Uint8Array { return BOG_120; }
  waterDepths60Of(): Uint8Array { return WATER_DEPTH_60; }
  waterDepths120Of(): Uint8Array { return WATER_DEPTH_120; }
  heights60Of(): Float32Array { return HEIGHT_60; }
  heights120Of(): Float32Array { return HEIGHT_120; }

  /** Near-field hex blend weight: 1 near, 0 far (smooth crossfade). */
  nearWeightAtDistance(distanceM: number): number {
    return 1.0 - smoothstep(HEX_NEAR_RADIUS_M, HEX_FAR_FADE_M, distanceM);
  }

  private static rotateLocal(x: number, y: number,
                             angle: number): [number, number] {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [c * x + s * y, -s * x + c * y];
  }

  private static sampleScalar(map: Uint8Array, x: number, y: number): number {
    const gx = x / TEXEL - 0.5;
    const gy = y / TEXEL - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const x0 = ix & TEX_MASK;
    const y0 = iy & TEX_MASK;
    const x1 = (x0 + 1) & TEX_MASK;
    const y1 = (y0 + 1) & TEX_MASK;
    const sample = (xx: number, yy: number): number =>
      map[yy * TEX + xx]! / 255;
    const a = sample(x0, y0) + (sample(x1, y0) - sample(x0, y0)) * sx;
    const b = sample(x0, y1) + (sample(x1, y1) - sample(x0, y1)) * sx;
    return a + (b - a) * sy;
  }

  private static sampleSmooth(map: Uint8Array, x: number, y: number):
      [number, number, number, number] {
    const gx = x / TEXEL - 0.5;
    const gy = y / TEXEL - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const x0 = ix & TEX_MASK;
    const y0 = iy & TEX_MASK;
    const x1 = (x0 + 1) & TEX_MASK;
    const y1 = (y0 + 1) & TEX_MASK;
    const sample = (xx: number, yy: number, c: number): number =>
      map[(yy * TEX + xx) * 4 + c]! / 255;
    const out: [number, number, number, number] = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      const a = sample(x0, y0, c)
        + (sample(x1, y0, c) - sample(x0, y0, c)) * sx;
      const b = sample(x0, y1, c)
        + (sample(x1, y1, c) - sample(x0, y1, c)) * sx;
      out[c] = a + (b - a) * sy;
    }
    return out;
  }

  private static sampleHeightMap(map: Float32Array,
                                 x: number, y: number): number {
    const gx = x / TEXEL - 0.5;
    const gy = y / TEXEL - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const fx = sx * sx * (3.0 - 2.0 * sx);
    const fy = sy * sy * (3.0 - 2.0 * sy);
    const x0 = ix & TEX_MASK;
    const y0 = iy & TEX_MASK;
    const x1 = (x0 + 1) & TEX_MASK;
    const y1 = (y0 + 1) & TEX_MASK;
    const h00 = map[y0 * TEX + x0]!;
    const h10 = map[y0 * TEX + x1]!;
    const h01 = map[y1 * TEX + x0]!;
    const h11 = map[y1 * TEX + x1]!;
    const a = h00 + (h10 - h00) * fx;
    const b = h01 + (h11 - h01) * fx;
    return a + (b - a) * fy;
  }

  private static sampleRotatedScalar(map: Uint8Array,
                                     lx: number, ly: number): number {
    const gx = lx / TEXEL + ROT_TEX / 2 - 0.5;
    const gy = ly / TEXEL + ROT_TEX / 2 - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const x0 = Math.max(0, Math.min(ROT_TEX - 1, ix));
    const y0 = Math.max(0, Math.min(ROT_TEX - 1, iy));
    const x1 = Math.max(0, Math.min(ROT_TEX - 1, ix + 1));
    const y1 = Math.max(0, Math.min(ROT_TEX - 1, iy + 1));
    const sample = (xx: number, yy: number): number =>
      map[yy * ROT_TEX + xx]! / 255;
    const a = sample(x0, y0) + (sample(x1, y0) - sample(x0, y0)) * sx;
    const b = sample(x0, y1) + (sample(x1, y1) - sample(x0, y1)) * sx;
    return a + (b - a) * sy;
  }

  private static sampleRotatedSmooth(map: Uint8Array, lx: number, ly: number):
      [number, number, number, number] {
    const gx = lx / TEXEL + ROT_TEX / 2 - 0.5;
    const gy = ly / TEXEL + ROT_TEX / 2 - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const x0 = Math.max(0, Math.min(ROT_TEX - 1, ix));
    const y0 = Math.max(0, Math.min(ROT_TEX - 1, iy));
    const x1 = Math.max(0, Math.min(ROT_TEX - 1, ix + 1));
    const y1 = Math.max(0, Math.min(ROT_TEX - 1, iy + 1));
    const sample = (xx: number, yy: number, c: number): number =>
      map[(yy * ROT_TEX + xx) * 4 + c]! / 255;
    const out: [number, number, number, number] = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      const a = sample(x0, y0, c)
        + (sample(x1, y0, c) - sample(x0, y0, c)) * sx;
      const b = sample(x0, y1, c)
        + (sample(x1, y1, c) - sample(x0, y1, c)) * sx;
      out[c] = a + (b - a) * sy;
    }
    return out;
  }

  private static sampleRotatedHeight(map: Float32Array,
                                     lx: number, ly: number): number {
    const gx = lx / TEXEL + ROT_TEX / 2 - 0.5;
    const gy = ly / TEXEL + ROT_TEX / 2 - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const sx = gx - ix;
    const sy = gy - iy;
    const fx = sx * sx * (3.0 - 2.0 * sx);
    const fy = sy * sy * (3.0 - 2.0 * sy);
    const x0 = Math.max(0, Math.min(ROT_TEX - 1, ix));
    const y0 = Math.max(0, Math.min(ROT_TEX - 1, iy));
    const x1 = Math.max(0, Math.min(ROT_TEX - 1, ix + 1));
    const y1 = Math.max(0, Math.min(ROT_TEX - 1, iy + 1));
    const h00 = map[y0 * ROT_TEX + x0]!;
    const h10 = map[y0 * ROT_TEX + x1]!;
    const h01 = map[y1 * ROT_TEX + x0]!;
    const h11 = map[y1 * ROT_TEX + x1]!;
    const a = h00 + (h10 - h00) * fx;
    const b = h01 + (h11 - h01) * fx;
    return a + (b - a) * fy;
  }

  /** Bilinear normalized water depth at a world point. */
  waterDepthAt(x: number, y: number, nearWeight: number = 0): number {
    const base = LandUse.sampleScalar(WATER_DEPTH, x, y);
    const n = Math.max(0, Math.min(1, nearWeight));
    if (n <= 0) {
      return base;
    }
    const wx = wrapWorld(x);
    const wy = wrapWorld(y);
    const p60 = LandUse.rotateLocal(wx, wy, Math.PI / 3);
    const p120 = LandUse.rotateLocal(wx, wy, 2 * Math.PI / 3);
    const d60 = LandUse.sampleRotatedScalar(WATER_DEPTH_60, p60[0], p60[1]);
    const d120 = LandUse.sampleRotatedScalar(WATER_DEPTH_120, p120[0], p120[1]);
    return base * (1 - 2 * n / 3) + (d60 + d120) * (n / 3);
  }

  /** Bilinear smooth render weights at a world point (CPU twin of the
   *  GPU's linear smoothTex + bogTex sample): water, dry, rocky, forest,
   *  bog; grass is the remainder. */
  smoothWeightsAt(x: number, y: number, nearWeight: number = 0):
      [number, number, number, number, number] {
    const n = Math.max(0, Math.min(1, nearWeight));
    const raw = LandUse.sampleSmooth(SMOOTH, x, y);
    let bogRaw = LandUse.sampleScalar(BOG, x, y);
    if (n > 0) {
      const wx = wrapWorld(x);
      const wy = wrapWorld(y);
      const p60 = LandUse.rotateLocal(wx, wy, Math.PI / 3);
      const p120 = LandUse.rotateLocal(wx, wy, 2 * Math.PI / 3);
      const s60 = LandUse.sampleRotatedSmooth(SMOOTH_60, p60[0], p60[1]);
      const s120 = LandUse.sampleRotatedSmooth(SMOOTH_120, p120[0], p120[1]);
      const b60 = LandUse.sampleRotatedScalar(BOG_60, p60[0], p60[1]);
      const b120 = LandUse.sampleRotatedScalar(BOG_120, p120[0], p120[1]);
      const w0 = 1 - 2 * n / 3;
      for (let c = 0; c < 4; c++) {
        raw[c] = raw[c]! * w0 + (s60[c]! + s120[c]!) * (n / 3);
      }
      bogRaw = bogRaw * w0 + (b60 + b120) * (n / 3);
    }
    const out: [number, number, number, number, number] = [
      raw[0], raw[1], raw[2], raw[3],
      bogRaw * (1 - raw[0]),
    ];
    const grass = Math.max(0, 1 - out[0] - out[1] - out[2] - out[3] - out[4]);
    const curve = (v: number): number => v * v * (3 - 2 * v);
    const p0 = curve(out[0]);
    const p1 = curve(out[1]);
    const p2 = curve(out[2]);
    const p3 = curve(out[3]);
    const p4 = curve(out[4]);
    const pg = curve(grass);
    const total = Math.max(p0 + p1 + p2 + p3 + p4 + pg, 1e-6);
    return [p0 / total, p1 / total, p2 / total, p3 / total, p4 / total];
  }

  /** The tallest terrain within the 2^lvl-texel block containing
   *  (x, y), ring included — the marching ray's skip-ahead bound. */
  maxHeightAt(x: number, y: number, lvl: number): number {
    const ix = Math.floor(x / TEXEL) & TEX_MASK;
    const iy = Math.floor(y / TEXEL) & TEX_MASK;
    const size = TEX >> lvl;
    return MAXMIP[lvl - 1][(iy >> lvl) * size + (ix >> lvl)];
  }

  /** Bilinear water weight at a world point (channel 0 of SMOOTH),
   *  with the same border sharpening as smoothWeightsAt. */
  waterWeightAt(x: number, y: number, nearWeight: number = 0): number {
    return this.smoothWeightsAt(x, y, nearWeight)[0];
  }

  /** Bog terrain weight 0..1 at a world point (the fifth smooth weight). */
  bogWeightAt(x: number, y: number, nearWeight: number = 0): number {
    return this.smoothWeightsAt(x, y, nearWeight)[4];
  }

  /** Bilinear bog texture channel: underwater mud/bog mix on water texels
   *  and bog terrain weight on land texels. */
  bogTextureAt(x: number, y: number, nearWeight: number = 0): number {
    const base = LandUse.sampleScalar(BOG, x, y);
    const n = Math.max(0, Math.min(1, nearWeight));
    if (n <= 0) {
      return base;
    }
    const wx = wrapWorld(x);
    const wy = wrapWorld(y);
    const p60 = LandUse.rotateLocal(wx, wy, Math.PI / 3);
    const p120 = LandUse.rotateLocal(wx, wy, 2 * Math.PI / 3);
    const b60 = LandUse.sampleRotatedScalar(BOG_60, p60[0], p60[1]);
    const b120 = LandUse.sampleRotatedScalar(BOG_120, p120[0], p120[1]);
    return base * (1 - 2 * n / 3) + (b60 + b120) * (n / 3);
  }

  /** The terrain's height at a world point, metres above level 0 —
   *  hermite-interpolated off the height channel (smooth normals, no
   *  grid faceting), seamlessly tileable with the map. Terrain stays
   *  continuous through the waterline; water is rendered on top where
   *  the terrain is at/below the sea plane, never by snapping height. */
  /** Un-eroded base heightmap slope magnitude (rise/run) at a world point. */
  private static baseSlopeAt(x: number, y: number): number {
    const hx = LandUse.sampleHeightMap(HEIGHT, x + TEXEL, y)
      - LandUse.sampleHeightMap(HEIGHT, x - TEXEL, y);
    const hy = LandUse.sampleHeightMap(HEIGHT, x, y + TEXEL)
      - LandUse.sampleHeightMap(HEIGHT, x, y - TEXEL);
    return Math.hypot(hx, hy) / (2.0 * TEXEL);
  }

  heightAt(x: number, y: number, nearWeight: number = 0): number {
    // Erosion samples the heightmap at a shifted point along the secondary
    // vector field: (x1, y1) = (x - k*vx, y - k*vy), k = EROSION_K scaled
    // by the local wall steepness (steep walls erode, gentle slopes barely).
    const weight = steepnessWeight(LandUse.baseSlopeAt(x, y));
    const lift = erosionEnabled ? erosionLift(weight) : 0.0;
    const sample = erosionEnabled
      ? erosionSamplePoint(x, y, sampleSecondaryVectorAt(x, y),
          EROSION_K * weight)
      : { x, y };
    const base = LandUse.sampleHeightMap(HEIGHT, sample.x, sample.y);
    const n = Math.max(0, Math.min(1, nearWeight));
    if (n <= 0) {
      return base + lift;
    }
    const wx = wrapWorld(sample.x);
    const wy = wrapWorld(sample.y);
    const p60 = LandUse.rotateLocal(wx, wy, Math.PI / 3);
    const p120 = LandUse.rotateLocal(wx, wy, 2 * Math.PI / 3);
    const h60 = LandUse.sampleRotatedHeight(HEIGHT_60, p60[0], p60[1]);
    const h120 = LandUse.sampleRotatedHeight(HEIGHT_120, p120[0], p120[1]);
    return base * (1 - 2 * n / 3) + (h60 + h120) * (n / 3) + lift;
  }

  /** The terrain's surface normal at a world point (unit length) —
   *  central differences at one texel's spacing. Flat ground reads
   *  (0, 0, 1); the hills lean with their slopes. */
  normalAt(x: number, y: number,
           nearWeight: number = 0): [number, number, number] {
    const hx = this.heightAt(x + TEXEL, y, nearWeight)
      - this.heightAt(x - TEXEL, y, nearWeight);
    const hy = this.heightAt(x, y + TEXEL, nearWeight)
      - this.heightAt(x, y - TEXEL, nearWeight);
    const d = 2.0 * TEXEL;
    const nx = -hx / d;
    const ny = -hy / d;
    const l = Math.hypot(nx, ny, 1.0);
    return [nx / l, ny / l, 1.0 / l];
  }

  /** Signed distances to the nearest road centreline of each family
   *  ([x-family, y-family], metres — the x-family roads run along y). */
  roadDistances(x: number, y: number): [number, number] {
    return [LandUse.fold(x - this.roadLine, this.roadSpacing),
            LandUse.fold(y - this.roadLine, this.roadSpacing)];
  }

  /** Fold to the nearest line of a spacing family. */
  private static fold(v: number, spacing: number): number {
    const d = v - spacing * Math.floor(v / spacing);   // [0, spacing)
    return d > spacing / 2 ? d - spacing : d;
  }
}

export { Flora } from "./flora.js";
