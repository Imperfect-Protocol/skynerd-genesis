/**
 * The landscape's land-use plan — a PROCEDURAL, TILEABLE high-level
 * texture over the world.
 *
 * The LOW-level texture is the checkerboard (src/app/ground.ts); this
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

import { AIRFIELD, RUNWAY } from "../core/world.js";
export { RUNWAY } from "../core/world.js";

/** The landscape's biomes: the base palettes the checker paints in. */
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
const RIVER_DEEP_MARGIN = 1.0 / 31.0;
const ROCK_LEVEL = 0.71;       // h above: rocky highlands
const FOREST_M = 0.63;         // moist midlands grow forest
const DRY_M = 0.40;            // dry uplands turn yellow
const DRY_H = 0.52;
const RIVER_W = 0.030;         // the river band, in the r field
const RIVER_MAX_H = 0.60;      // rivers only through the lowlands
const RIVER_VALLEY_W = 0.090;  // the river's valley, 3x the band: wide
                               // gentle banks (the water's own width +
                               // the land's roll down to it)
/** The LAND's floor: land starts just above the waterline (0.1 m). */
const LAND_MIN = 0.1;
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
{
  for (let ty = 0; ty < TEX; ty++) {
    const v = (ty + 0.5) / TEX;
    const wyRaw = (ty + 0.5) * TEXEL;    // the texel centre, wrapped to
    const wy = wyRaw > PERIOD / 2 ? wyRaw - PERIOD : wyRaw;  // +/- period/2
    for (let tx = 0; tx < TEX; tx++) {
      const u = (tx + 0.5) / TEX;
      // the land's height: broad swells + medium relief + fine detail
      const h = landHeight(u, v);
      // the river field: its midline crossings are the river's course;
      // the margin (0 at the midline, 1 at the band's edge) shapes the
      // valley — the water's width and its banks' gentle roll
      const riverMargin = Math.abs(vnoise(u, v, 5, 26) - 0.5) / RIVER_W;
      const river = riverMargin < 1.0;
      const m = 0.70 * vnoise(u, v, 9, 24)
              + 0.30 * vnoise(u, v, 21, 25);
      let biome: Biome;
      if (h < WATER_LEVEL || (river && h < RIVER_MAX_H)) {
        biome = Biome.Water;
      } else if (h > ROCK_LEVEL) {
        biome = Biome.Rocky;
      } else {
        biome = m > FOREST_M ? Biome.Forest
          : m < DRY_M && h > DRY_H ? Biome.Dry
          : Biome.Grass;
      }
      const wxRaw = (tx + 0.5) * TEXEL;
      const wx = wxRaw > PERIOD / 2 ? wxRaw - PERIOD : wxRaw;
      // THE HEIGHT CHANNEL: WATER FLAT AT LEVEL 0 — lakes and rivers
      // alike, the whole water plane; the LAND ramping from its floor
      // (LAND_MIN, just above the waterline)
      // through the low ground (t^1.6) to the rocky highlands at the
      // cap
      const t = Math.min(1.0, Math.max(0.0, (h - WATER_LEVEL) / 0.55));
      const ramp = LAND_MIN + (TERRAIN_MAX - LAND_MIN) * t ** 1.6;
      let elev = 0.0;
      if (biome !== Biome.Water) {
        elev = ramp;
        // THE RIVER'S VALLEY: the land rolls gently down around the
        // river's water — from the plain to the floor across a valley
        // 3x the band's width (wide banks, no shimmer), shallowing to
        // nothing before the RIVER_MAX_H cutoff so a river's source
        // never cliffs
        const valleyMargin = riverMargin * RIVER_W / RIVER_VALLEY_W;
        const valleyEnd = RIVER_MAX_H + 0.12;
        if (valleyMargin < 1.0 && h < valleyEnd) {
          const inner = RIVER_W / RIVER_VALLEY_W;
          const wall = Math.max(0.0, (valleyMargin - inner)
            / (1.0 - inner)) ** 1.5;
          // Keep the valley carved at the river's source cutoff and fade
          // it out gradually above it; otherwise the ramp jumps from the
          // valley floor to a highland cliff where the river ends.
          const headFade = 1.0 - smoothstep(RIVER_MAX_H, valleyEnd, h);
          const dip = 1.0 - (1.0 - wall) * headFade;
          elev = LAND_MIN + (ramp - LAND_MIN) * dip;
        }
      }
      // ROCKY PEAKS: ridged procedural detail + random extra height and
      // per-texel jaggedness so the mountains read as sharp, craggy,
      // unsmooth rock rather than smooth hills.
      const rockMask = smoothstep(ROCK_LEVEL - 0.03, ROCK_LEVEL + 0.07, h);
      if (rockMask > 0.0) {
        const r1 = 1.0 - Math.abs(2.0 * vnoise(u, v, 47, 31) - 1.0);
        const r2 = 1.0 - Math.abs(2.0 * vnoise(u, v, 89, 32) - 1.0);
        const r3 = 1.0 - Math.abs(2.0 * vnoise(u, v, 151, 33) - 1.0);
        const r4 = 1.0 - Math.abs(2.0 * vnoise(u, v, 197, 34) - 1.0);
        const r5 = vnoise(u, v, 251, 35);
        const jag = hash01(tx, ty, 36) - 0.5;
        const peakWeight = rockMask * (0.4 + 0.6 * t);
        elev += peakWeight * (18.0 * (r1 - 0.5) + 10.0 * (r2 - 0.5)
                            + 5.0 * (r3 - 0.5) + 8.0 * (r4 - 0.5)
                            + 22.0 * r1 * r1 + 18.0 * r5 * r5
                            + 12.0 * jag);
        elev = Math.max(LAND_MIN, Math.min(TERRAIN_MAX, elev));
      }
      // the field's carve: the plateau at FIELD_ELEV (95 ft — the
      // runway's flat ground, the physics world's AIRFIELD), rimmed by
      // a smooth roll into the natural terrain
      const dx = (wx - FIELD.cx) / FIELD.rx;
      const dy = wy / FIELD.ry;
      const w = dx * dx + dy * dy;
      if (w < FIELD.rim) {
        if (w < 1.0) {
          elev = FIELD_ELEV;
        } else {
          const r = (w - 1.0) / (FIELD.rim - 1.0);
          const s = r * r * (3.0 - 2.0 * r);
          // the rim rolls toward the natural terrain but never below
          // the land's floor — where the rim reaches water, the apron
          // banks at LAND_MIN like every other waterline
          const target = Math.max(elev, LAND_MIN);
          elev = FIELD_ELEV + (target - FIELD_ELEV) * s;
        }
        biome = Biome.Grass;             // the airfield's clearing + apron
      }
      // Wet bog/mud are terrain textures, not shader overlays:
      // below 2 m the shore is high-probability bog or mud; inland,
      // noise patches can also raise bog in low/mid elevations.
      const bogNoise = 0.65 * vnoise(u, v, 7, 41)
        + 0.35 * vnoise(u, v, 19, 42);
      const shoreBand = 1.0 - smoothstep(BOG_SHORE_LOW, BOG_SHORE_HIGH,
                                         elev);
      const bogProb = smoothstep(0.30, 0.48, bogNoise);
      const shoreBog = shoreBand * bogProb;
      const shoreMud = shoreBand * (1.0 - bogProb);
      const inlandBand = (1.0 - smoothstep(BOG_INLAND_LOW,
                                           BOG_INLAND_HIGH, elev))
        * (1.0 - shoreBand);
      const inlandBog = inlandBand * smoothstep(0.55, 0.72, bogNoise);
      const bogFraction = Math.max(shoreBog, inlandBog);
      const mudFraction = Math.min(shoreMud, 1.0 - bogFraction);
      if (w >= 1.0 && biome !== Biome.Water) {
        if (bogFraction > 0.5) {
          biome = Biome.Bog;
        } else if (mudFraction > 0.5) {
          biome = Biome.Dry;             // mud
        }
      }
      // Smooth render weights: continuous thresholds on the same
      // noise fields (SyndiNERD's smoothstep colour transitions).
      const waterH = 1.0 - smoothstep(WATER_LEVEL - 0.006,
                                      WATER_LEVEL + 0.006, h);
      const riverBand = 1.0 - smoothstep(0.90, 1.05, riverMargin);
      const riverGate = 1.0 - smoothstep(RIVER_MAX_H - 0.015,
                                         RIVER_MAX_H + 0.015, h);
      const waterTexel = biome === Biome.Water;
      const wWater = waterTexel ? 1.0 : Math.min(1.0, Math.max(0.0,
        Math.max(waterH, riverBand * riverGate)));
      const land = 1.0 - wWater;
      let wRock = smoothstep(ROCK_LEVEL - ROCK_BLEND,
                             ROCK_LEVEL + ROCK_BLEND, h) * land;
      const rem = land * (1.0 - wRock);
      const wBog = rem * bogFraction;
      const wMud = rem * mudFraction;
      const rem3 = Math.max(0.0, rem - wBog - wMud);
      const dryUp = (1.0 - smoothstep(DRY_M - DRY_MOIST_BLEND,
                                      DRY_M + DRY_MOIST_BLEND, m))
        * smoothstep(DRY_H - DRY_HEIGHT_BLEND,
                     DRY_H + DRY_HEIGHT_BLEND, h);
      let wDry = dryUp * rem3 + wMud;
      let wForest = smoothstep(FOREST_M - FOREST_BLEND,
                               FOREST_M + FOREST_BLEND, m)
        * rem3 * (1.0 - dryUp);
      // the airfield clearing: its smooth plateau apron is grass
      const fieldMask = 1.0 - smoothstep(1.0, FIELD.rim, w);
      const keep = 1.0 - fieldMask;
      const wWaterOut = wWater * keep;
      // Water is a flat plane at level 0 — every water-weighted texel
      // sits exactly at z = 0 so the rendered water never climbs banks.
      let waterDepth = 0.0;
      if (wWaterOut > 0.0) {
        elev = 0.0;
        // Deep = anything below the fixed deep margin (capped), not
        // the deepest point; shallow stays close to the coastline.
        const lakeDepth = Math.max(0.0, Math.min(1.0,
          (WATER_LEVEL - h) / WATER_DEEP_MARGIN));
        const riverDepth = river && h < RIVER_MAX_H
          ? Math.max(0.0, Math.min(1.0,
            (1.0 - riverMargin) * (RIVER_MAX_H - h) / RIVER_DEEP_MARGIN))
          : 0.0;
        waterDepth = Math.max(lakeDepth, riverDepth);
      }
      WATER_DEPTH[ty * TEX + tx] = Math.round(waterDepth * 255);
      const wRockOut = wRock * keep;
      const wDryOut = wDry * keep;
      const wForestOut = wForest * keep;
      const wBogOut = wBog * keep;
      // Water texels carry the procedural underwater mud/bog mix in the
      // bog texture channel (masked out of land weights by the shaders).
      const underwaterBog = 0.25 + 0.65 * (
        0.50 * vnoise(u, v, 7, 41)
        + 0.30 * vnoise(u, v, 19, 42)
        + 0.20 * vnoise(u, v, 47, 43));
      const bogOut = waterTexel ? underwaterBog * keep : wBogOut;
      const si = (ty * TEX + tx) * 4;
      SMOOTH[si] = Math.round(Math.min(1, Math.max(0, wWaterOut)) * 255);
      SMOOTH[si + 1] = Math.round(Math.min(1, Math.max(0, wDryOut)) * 255);
      SMOOTH[si + 2] = Math.round(Math.min(1, Math.max(0, wRockOut)) * 255);
      SMOOTH[si + 3] = Math.round(Math.min(1, Math.max(0, wForestOut)) * 255);
      BOG[ty * TEX + tx] = Math.round(Math.min(1, Math.max(0, bogOut)) * 255);
      MAP[ty * TEX + tx] = biome;
      HEIGHT[ty * TEX + tx] = elev;
    }
  }
}

// STEEP SLOPES: anything steeper than 27 degrees is a mix of rocky
// and mud terrain (half rock, half mud over the land weight).
const STEEP_SLOPE = Math.tan(27 * Math.PI / 180);
for (let ty = 0; ty < TEX; ty++) {
  for (let tx = 0; tx < TEX; tx++) {
    const si = (ty * TEX + tx) * 4;
    const water = SMOOTH[si]! / 255;
    if (water >= 0.5) {
      continue;                          // water texel
    }
    const hL = HEIGHT[ty * TEX + ((tx - 1) & TEX_MASK)]!;
    const hR = HEIGHT[ty * TEX + ((tx + 1) & TEX_MASK)]!;
    const hU = HEIGHT[((ty - 1) & TEX_MASK) * TEX + tx]!;
    const hD = HEIGHT[((ty + 1) & TEX_MASK) * TEX + tx]!;
    const slope = Math.hypot((hR - hL) / (2 * TEXEL),
                             (hD - hU) / (2 * TEXEL));
    if (slope > STEEP_SLOPE) {
      const landW = 1 - water;
      const half = Math.round(landW * 127.5);
      SMOOTH[si + 1] = half;             // mud half
      SMOOTH[si + 2] = half;             // rock half
      SMOOTH[si + 3] = 0;                // forest off
      BOG[ty * TEX + tx] = 0;            // bog off on steep cliffs
      MAP[ty * TEX + tx] = Biome.Rocky;
    }
  }
}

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

  /** Bilinear normalized water depth at a world point. */
  waterDepthAt(x: number, y: number): number {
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
      WATER_DEPTH[yy * TEX + xx]! / 255;
    const a = sample(x0, y0) + (sample(x1, y0) - sample(x0, y0)) * sx;
    const b = sample(x0, y1) + (sample(x1, y1) - sample(x0, y1)) * sx;
    return a + (b - a) * sy;
  }

  /** Bilinear smooth render weights at a world point (CPU twin of the
   *  GPU's linear smoothTex + bogTex sample): water, dry, rocky, forest,
   *  bog; grass is the remainder. */
  smoothWeightsAt(x: number, y: number):
      [number, number, number, number, number] {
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
      SMOOTH[(yy * TEX + xx) * 4 + c]! / 255;
    const sampleBog = (xx: number, yy: number): number =>
      BOG[yy * TEX + xx]! / 255;
    const out: [number, number, number, number, number] = [0, 0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      const a = sample(x0, y0, c) + (sample(x1, y0, c) - sample(x0, y0, c)) * sx;
      const b = sample(x0, y1, c) + (sample(x1, y1, c) - sample(x0, y1, c)) * sx;
      out[c] = a + (b - a) * sy;
    }
    const ba = sampleBog(x0, y0) + (sampleBog(x1, y0) - sampleBog(x0, y0)) * sx;
    const bb = sampleBog(x0, y1) + (sampleBog(x1, y1) - sampleBog(x0, y1)) * sx;
    out[4] = (ba + (bb - ba) * sy) * (1 - out[0]);
    // Smooth each biome weight with an S-curve and renormalize, so
    // borders curve gently across texels instead of snapping or banding.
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
  waterWeightAt(x: number, y: number): number {
    return this.smoothWeightsAt(x, y)[0];
  }

  /** Bog terrain weight 0..1 at a world point (the fifth smooth weight). */
  bogWeightAt(x: number, y: number): number {
    return this.smoothWeightsAt(x, y)[4];
  }

  /** Bilinear bog texture channel: underwater mud/bog mix on water texels
   *  and bog terrain weight on land texels. */
  bogTextureAt(x: number, y: number): number {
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
      BOG[yy * TEX + xx]! / 255;
    const a = sample(x0, y0) + (sample(x1, y0) - sample(x0, y0)) * sx;
    const b = sample(x0, y1) + (sample(x1, y1) - sample(x0, y1)) * sx;
    return a + (b - a) * sy;
  }

  /** The terrain's height at a world point, metres above level 0 —
   *  hermite-interpolated off the height channel (smooth normals, no
   *  grid faceting), seamlessly tileable with the map. Terrain stays
   *  continuous through the waterline; water is rendered on top where
   *  the terrain is at/below the sea plane, never by snapping height. */
  heightAt(x: number, y: number): number {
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
    const h00 = HEIGHT[y0 * TEX + x0];
    const h10 = HEIGHT[y0 * TEX + x1];
    const h01 = HEIGHT[y1 * TEX + x0];
    const h11 = HEIGHT[y1 * TEX + x1];
    const a = h00 + (h10 - h00) * fx;
    const b = h01 + (h11 - h01) * fx;
    return a + (b - a) * fy;
  }

  /** The terrain's surface normal at a world point (unit length) —
   *  central differences at one texel's spacing. Flat ground reads
   *  (0, 0, 1); the hills lean with their slopes. */
  normalAt(x: number, y: number): [number, number, number] {
    const hx = this.heightAt(x + TEXEL, y) - this.heightAt(x - TEXEL, y);
    const hy = this.heightAt(x, y + TEXEL) - this.heightAt(x, y - TEXEL);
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
