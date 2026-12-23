/**
 * The world's ground, for the cockpit's 3D pipeline.
 *
 * The ground is an INFINITE STREAM of textured squares: a world-fixed
 * CHECKERBOARD sampled PER PIXEL (never filled as polygons), streaming
 * under the aircraft as it flies. Cells render only within K distance
 * (drawDistance) of the camera; beyond K the world fades into sky haze.
 *
 * THE MIP PYRAMID is defined MANUALLY: 6 levels, each level literally a
 * COPY of the base map, brightened a bit (x1.12 per level — gentle
 * steps) — same pattern, and each level's cells are twice the size, so
 * one square at the top level covers a bigger world area than one at
 * the bottom.
 *
 * THE LEVEL IS CHOSEN BY ALTITUDE — one map per doubling of eye height,
 * the base rung at ~125 ft. On the ground the aircraft sees the dark
 * base map; climbing cross-fades to the brighter copies, and TRILINEAR
 * blends the two bracketing maps, so mid-climb the smaller checker is
 * seen blended with the bigger brighter one. Because the cells double
 * with the rungs, the checker HOLDS ITS APPARENT SIZE as the aircraft
 * climbs — same size, brighter. NO level is ever an averaged blur: each
 * map is sampled crisp with EDGE ANTIALIASING ONLY (the box filter
 * never exceeds one cell), so the pattern never dissolves into a flat
 * colour — the pixel footprint drives only the edge antialiasing and
 * the ANISOTROPIC taps (up to 16 along the footprint's major axis,
 * each filtered at the minor width).
 *
 * THE LANDSCAPE: the LandUse layer (src/app/land.ts) plans the world —
 * a procedural 512x512 land-use texture (16 m texels, tiling every 8 km)
 * that decides what each square IS: grass, dry, rock, forest, or WATER
 * (lakes and rivers). Each biome owns its own base palette pair (cloned
 * up the pyramid with the same x1.12 brightening), the FOREST and ROCK
 * texels carry a mottled detail overlay (the canopy and scree texture)
 * that fades out with the pixel footprint, the ROADS are painted as
 * asphalt strips along the map's grid lines (ending at every shore),
 * and the runway is painted over everything with its markings, slab
 * edges box-filtered by coverage.
 *
 * Flat for now: the surface is the z = 0 plane, so the ray intersection
 * is analytic. The query surface — heightAt, intersectRay, sample — is
 * deliberately the stable contract: mountains and valleys arrive later
 * as a height field (heightAt) with a marching intersectRay, and the
 * cockpit pipeline does not change.
 */
import { Biome, FIELD, FIELD_ELEV, LandUse, MAXMIP_LEVELS, RUNWAY, SUN_DIR, TERRAIN_MAX } from "./land.js";
import { groundRender } from "./ground-render.js";

type RGB = readonly [number, number, number];

/** The base checker pair per biome — SUBTLE contrasts around each biome's
 *  mean: the grassy green default, the dry yellow-brown, the grey rock,
 *  the deep forest, the lake water. */
const PAIRS: Readonly<Record<Biome, readonly [RGB, RGB]>> = {
  [Biome.Grass]: [[38, 58, 30], [54, 82, 42]],
  [Biome.Dry]: [[52, 40, 28], [72, 56, 38]],
  [Biome.Rocky]: [[96, 96, 90], [112, 112, 104]],
  [Biome.Forest]: [[40, 66, 34], [52, 82, 42]],
  [Biome.Water]: [[30, 62, 92], [42, 84, 122]],
};

/** The manual mip pyramid: 6 levels, each a copy of the base map,
 *  brightened a bit per level (x1.12) — gentle steps. */
const MIP_LEVELS = 6;
const MIP_BRIGHTEN = 1.12;

/** The altitude rung for level 1, metres (~125 ft): one map per doubling
 *  of eye height above this. On the ground and below it: the base map. */
const ALT_PER_LEVEL = 125.0 * 0.3048;

/** One checkerboard cell at level 0, metres. */
const CELL = 12.0;

/** The mottled detail overlay on the FOREST (canopy) and ROCKY (scree)
 *  tiles: a second, finer checker that only DARKENS, fading out as the
 *  pixel footprint grows (the texture detail from altitude). */
const MOTTLE_CELL = 15.0;
const MOTTLE_AMOUNT = 0.45;
const MOTTLE_FADE_NEAR = 8.0;      // footprint, m — full detail below
const MOTTLE_FADE_FAR = 58.0;      // footprint, m — fully faded beyond
const MOTTLE_DARK: Readonly<Partial<Record<Biome, RGB>>> = {
  [Biome.Forest]: [26, 48, 24],
  [Biome.Rocky]: [78, 78, 74],
};

/** The roads: asphalt strips along the land-use grid lines, with faint
 *  length patches and a white centre dash that fades with distance. */
const ROAD_COLOUR: RGB = [74, 78, 84];
const ROAD_PATCH: RGB = [78, 82, 88];
const ROAD_DASH: RGB = [200, 205, 214];
const ROAD_DASH_HALF = 0.35;       // centre dash halfwidth, m
const ROAD_DASH_LEN = 3.0;         // dash, m
const ROAD_GAP_LEN = 4.0;          // gap, m
const ROAD_PATCH_LEN = 40.0;       // length patches, m
const ROAD_FADE_NEAR = 300.0;      // dash fully painted below, m
const ROAD_FADE_FAR = 800.0;       // dash fully faded beyond, m

/** Runway markings fade out with distance (they are thin paint). */
const MARK_FADE_NEAR = 1000.0;
const MARK_FADE_FAR = 2000.0;

/** The runway box filter's footprint clamp: how far a pixel's coverage
 *  interval may stretch before it stops softening the slab's edges. */
const RUNWAY_FILTER_MAX = 300.0;

/** Anisotropic filtering's tap cap, as on GPUs (16x). */
const ANISO_MAX = 16;

/** The terrain's RELIEF SHADING: the surface normal against the sun,
 *  NORMALISED so flat ground keeps exactly its palette colour (factor
 *  1.0) — sun-facing slopes brighten a little, shaded slopes darken a
 *  little, the approved look untouched on the plain. */
const SHADE_AMBIENT = 0.78;
const SHADE_SUN = 0.22;
const SHADE_FLAT = SHADE_AMBIENT + SHADE_SUN * SUN_DIR[2];

/** One mip level's palette: the same checker, at its own scale and
 *  brightness. */
interface MipLevel {
  cell: number;                    // cell side, metres
  dark: RGB;
  bright: RGB;
  mean: RGB;
}

/** Clone one biome's base pair up the pyramid: each level is the same
 *  map at twice the cells, brightened a bit. */
function pyramidFor(dark: RGB, bright: RGB): readonly MipLevel[] {
  return Array.from({ length: MIP_LEVELS }, (_, level) => {
    const gain = MIP_BRIGHTEN ** level;
    const d: RGB = [Math.min(255, dark[0] * gain),
                    Math.min(255, dark[1] * gain),
                    Math.min(255, dark[2] * gain)];
    const b: RGB = [Math.min(255, bright[0] * gain),
                    Math.min(255, bright[1] * gain),
                    Math.min(255, bright[2] * gain)];
    return {
      cell: CELL * 2 ** level,
      dark: d, bright: b,
      mean: [(d[0] + b[0]) / 2, (d[1] + b[1]) / 2, (d[2] + b[2]) / 2],
    };
  });
}

const PYRAMIDS: Readonly<Record<Biome, readonly MipLevel[]>> = {
  [Biome.Grass]: pyramidFor(PAIRS[Biome.Grass][0], PAIRS[Biome.Grass][1]),
  [Biome.Dry]: pyramidFor(PAIRS[Biome.Dry][0], PAIRS[Biome.Dry][1]),
  [Biome.Rocky]: pyramidFor(PAIRS[Biome.Rocky][0], PAIRS[Biome.Rocky][1]),
  [Biome.Forest]: pyramidFor(PAIRS[Biome.Forest][0], PAIRS[Biome.Forest][1]),
  [Biome.Water]: pyramidFor(PAIRS[Biome.Water][0], PAIRS[Biome.Water][1]),
};

/** The world's ground surface: the land-use map's height field, walked
 *  by a marching ray — water and the airfield plain at level 0, hills
 *  to ~1000 ft, all shaded by the one sun. */
export class Ground {
  /** The land-use plan this texture paints (shared with the flora). */
  readonly land = new LandUse();
  private readonly shadowCache = new Map<number, {
    sunKey: string; size: number; values: Float32Array;
  }>();
  /** Render distance K: cells beyond this are not drawn (haze takes over). */
  readonly drawDistance = 24000.0;

  /** Surface height at a world point — the land-use map's height
   *  channel: water and the airfield at level 0, hills to TERRAIN_MAX. */
  heightAt(x: number, y: number): number {
    return this.land.heightAt(x, y);
  }

  /** The first intersection of the ray (origin, direction) with the
   *  terrain, as distance along the (unit) direction, or null when the
   *  ray departs. THE MARCHING RAY: the terrain lives in the band
   *  z \u2208 [0, TERRAIN_MAX], so the march starts where the ray enters
   *  the band (or at the eye, when already inside it) and steps with a
   *  RELATIVE stride (~9% of distance \u2014 near pixels step metres, horizon
   *  pixels step hundreds of metres, each staying inside its pixel's
   *  footprint), leaping whole provably-empty blocks where the height
   *  map's coarse max allows, and refining the crossing by bisection
   *  once found. Rays that cross ground level inside the airfield's
   *  flat carve are answered analytically — no march at all. */
  intersectRay(ox: number, oy: number, oz: number,
               dx: number, dy: number, dz: number): number | null {
    const K = this.drawDistance;
    let t = 0.0;
    if (oz > TERRAIN_MAX) {
      if (dz >= -1e-9) {
        return null;                        // above the band, departing
      }
      t = (TERRAIN_MAX - oz) / dz;         // enter the band here
    }
    // THE PLATEAU'S ANALYTIC HIT: through the airfield's ellipse the
    // terrain is exactly FIELD_ELEV, so a descending ray that crosses
    // the plateau's plane inside it — with its whole in-band prefix
    // inside too (the ellipse is convex) — hits at the plane crossing
    // itself: no march. The school's home views ride this path.
    if (dz < -1e-9 && oz + dz * t > FIELD_ELEV) {
      const tPlane = (FIELD_ELEV - oz) / dz;
      if (tPlane <= K
          && this.land.inField(ox + dx * t, oy + dy * t)
          && this.land.inField(ox + dx * tPlane, oy + dy * tPlane)) {
        return tPlane;
      }
    }    // the march's end: the z = 0 crossing, the band's ceiling, or K
    let end = K;
    if (dz < -1e-9) {
      const t0 = -oz / dz;
      if (t0 < end) {
        end = t0;
      }
    } else if (dz > 1e-9 && oz < TERRAIN_MAX) {
      const tUp = (TERRAIN_MAX - oz) / dz;  // rising out of the band
      if (tUp <= 0.0) {
        return null;
      }
      if (tUp < end) {
        end = tUp;
      }
    }
    let prev = t;
    while (true) {
      const z = oz + dz * t;
      const h = this.land.heightAt(ox + dx * t, oy + dy * t);
      if (z <= h) {
        // crossed into the hill: refine the crossing between prev..t
        // by FALSE POSITION — the gap to the surface is near-linear,
        // so the interpolated probes land close within a few tries
        if (prev === t) {
          return t;                         // the first probe hit
        }
        let lo = prev;
        let hi = t;
        let flo = (oz + dz * lo) - this.land.heightAt(ox + dx * lo, oy + dy * lo);
        let fhi = z - h;
        const close = Math.max(0.25, 0.001 * t);
        for (let i = 0; i < 6 && hi - lo > close; i++) {
          const mid = lo + (hi - lo) * (flo / (flo - fhi));
          const fm = (oz + dz * mid) - this.land.heightAt(ox + dx * mid, oy + dy * mid);
          if (fm <= 0.0) {
            hi = mid;
            fhi = fm;
          } else {
            lo = mid;
            flo = fm;
          }
        }
        return hi;
      }
      if (t >= end) {
        return null;                        // the band held no ground
      }
      // THE SKIP-AHEAD: when the ray flies provably above the tallest
      // terrain of the block it crosses (the height map's coarse max,
      // one ring wide for hermite's window), it may leap to that
      // block's far edge — or to where it would sink to that max — in
      // one step: no probe between can hit. The levels cascade from
      // the coarsest block down: the first whose max the ray clears
      // gives the longest provable leap; near the ground the cascade
      // bottoms out at the fine stride.
      const fine = Math.max(6.0, 0.09 * t);
      let step = fine;
      const px = ox + dx * t;
      const py = oy + dy * t;
      // THE FIELD EXIT: inside the airfield's flat carve the terrain
      // is exactly level 0 and the ray rides above it — the whole
      // in-field stretch is provably hit-free, so cross it in one
      // step to where the track leaves the ellipse.
      const fx = (px - FIELD.cx) / FIELD.rx;
      const fy = py / FIELD.ry;
      const rr = fx * fx + fy * fy;
      if (rr < 1.0) {
        const a = (dx * dx) / (FIELD.rx * FIELD.rx)
                + (dy * dy) / (FIELD.ry * FIELD.ry);
        if (a > 1e-18) {
          const b = 2.0 * (fx * dx / FIELD.rx + fy * dy / FIELD.ry);
          const exit = (-b + Math.sqrt(b * b - 4.0 * a * (rr - 1.0))) / (2.0 * a);
          if (exit > fine) {
            step = exit;
            prev = t;
            t = Math.min(t + step, end);
            continue;
          }
        }
      }
      const lvlFine = Math.min(MAXMIP_LEVELS,
        Math.max(1, Math.ceil(Math.log2(fine / this.land.texel))));
      for (let lvl = MAXMIP_LEVELS; lvl >= lvlFine; lvl--) {
        const blockMax = this.land.maxHeightAt(px, py, lvl);
        if (z <= blockMax) {
          continue;                       // this block holds taller ground
        }
        const B = this.land.texel * (1 << lvl);
        let edge = Infinity;
        if (dx > 1e-12) {
          edge = Math.min(edge, (Math.floor(px / B) * B + B - px) / dx);
        } else if (dx < -1e-12) {
          edge = Math.min(edge, (px - Math.floor(px / B) * B) / -dx);
        }
        if (dy > 1e-12) {
          edge = Math.min(edge, (Math.floor(py / B) * B + B - py) / dy);
        } else if (dy < -1e-12) {
          edge = Math.min(edge, (py - Math.floor(py / B) * B) / -dy);
        }
        let drop = Infinity;
        if (dz < -1e-12) {
          drop = (z - blockMax) / -dz;
        }
        const skip = Math.min(edge, drop);
        if (skip > fine) {
          step = skip;
        }
        break;
      }
      prev = t;
      t = Math.min(t + step, end);
    }
  }

  /** The mip level for an eye height: one map per doubling above the
   *  base rung, clamped to the pyramid's ends. */
  private static levelOf(eyeHeight: number): number {
    return Math.max(0.0, Math.min(MIP_LEVELS - 1.0,
      Math.log2(Math.max(eyeHeight, 1e-6) / ALT_PER_LEVEL)));
  }

  /** The unit square wave's triangle-wave antiderivative, period 2·cell. */
  private static ramp(x: number, cell: number): number {
    const period = 2.0 * cell;
    const r = x - period * Math.floor(x / period);
    return r <= cell ? r : period - r;
  }

  /** The square wave's mean over [a, b], in [-1, 1]. */
  private static squareMean(a: number, b: number, cell: number): number {
    const w = b - a;
    if (w < 1e-9) {
      return 0.0;
    }
    return (Ground.ramp(b, cell) - Ground.ramp(a, cell)) / w;
  }

  /** One map's EXACT box filter: the checker (the product of two unit
   *  square waves) filtered over an axis-aligned square footprint of
   *  side w, centred at (u, v). Returns the filtered value in [-1, 1]:
   *  +1 deep inside a bright cell, -1 inside a dark one, 0 dissolved. */
  private static checkerMip(u: number, v: number, w: number,
                            cell: number): number {
    const half = Math.max(w, 1e-6) / 2.0;
    return Ground.squareMean(u - half, u + half, cell)
         * Ground.squareMean(v - half, v + half, cell);
  }

  /** One level's colour for a filtered checker value. */
  private static levelColour(level: MipLevel, value: number): RGB {
    return [
      level.mean[0] + value * (level.bright[0] - level.mean[0]),
      level.mean[1] + value * (level.bright[1] - level.mean[1]),
      level.mean[2] + value * (level.bright[2] - level.mean[2]),
    ];
  }

  /** One TRILINEAR tap of the manual pyramid at a fixed level, in the
   *  biome's palette: both bracketing maps are sampled and blended by
   *  the fractional level. Each map is a LITERAL COPY of the base
   *  checker — the box filter is CLAMPED at one cell of the map (edge
   *  antialiasing only), so the squares stay full contrast at any
   *  distance and altitude: the pattern NEVER averages into a flat
   *  colour. */
  private checkerTap(u: number, v: number, w: number, level: number,
                     biome: Biome): RGB {
    const pyramid = PYRAMIDS[biome];
    const lo = Math.min(Math.floor(level), MIP_LEVELS - 2);
    const frac = level - lo;
    // the checker's OFF state (the toolbar toggle): each level's flat
    // mean — the same pyramid, no phase; the GPU uniform's extras.x
    const value = (wU: number, cell: number): number =>
      groundRender.checker
        ? Ground.checkerMip(u, v, Math.min(wU, cell), cell)
        : 0.5;
    const a = Ground.levelColour(pyramid[lo],
      value(w, pyramid[lo].cell));
    if (frac <= 0.0) {
      return a;
    }
    const hi = pyramid[lo + 1];
    const b = Ground.levelColour(hi, value(w, hi.cell));
    return [
      a[0] + (b[0] - a[0]) * frac,
      a[1] + (b[1] - a[1]) * frac,
      a[2] + (b[2] - a[2]) * frac,
    ];
  }

  /** The mottled detail overlay (forest canopy, rocky scree): the
   *  finer checker only DARKENS, and fades out as the pixel footprint
   *  grows — full detail beside the aircraft, the mean texture from
   *  altitude. */
  private mottleOver(colour: RGB, u: number, v: number, w: number,
                     biome: Biome): RGB {
    const dark = MOTTLE_DARK[biome];
    if (dark === undefined) {
      return colour;
    }
    const fade = (w - MOTTLE_FADE_NEAR) / (MOTTLE_FADE_FAR - MOTTLE_FADE_NEAR);
    if (fade >= 1.0) {
      return colour;                        // fully faded: the plain checker
    }
    const m = Ground.checkerMip(u, v, Math.min(w, MOTTLE_CELL), MOTTLE_CELL);
    if (m >= 0.0) {
      return colour;                        // only the dark mottling
    }
    const amount = -m * MOTTLE_AMOUNT * (1.0 - Math.max(0.0, fade));
    if (amount <= 0.0) {
      return colour;
    }
    return [
      colour[0] + (dark[0] - colour[0]) * amount,
      colour[1] + (dark[1] - colour[1]) * amount,
      colour[2] + (dark[2] - colour[2]) * amount,
    ];
  }

  /** One smooth-colour tap: blend the biome palettes by the continuous
   *  render weights (the GPU smoothTex law). */
  private smoothTap(u: number, v: number, w: number,
                    level: number, timeSeconds: number,
                    distance: number, footprint: number): RGB {
    const weights = this.land.smoothWeightsAt(u, v);
    const wWater = weights[0];
    const wDry = weights[1];
    const wRocky = weights[2];
    const wForest = weights[3];
    const wGrass = Math.max(0, 1 - wWater - wDry - wRocky - wForest);
    const list: readonly (readonly [Biome, number])[] = [
      [Biome.Grass, wGrass], [Biome.Dry, wDry],
      [Biome.Rocky, wRocky], [Biome.Forest, wForest],
    ];
    let r = 0.0, g = 0.0, b = 0.0;
    for (const [biome, weight] of list) {
      if (weight <= 0.0001) {
        continue;
      }
      let tap = this.checkerTap(u, v, w, level, biome);
      if (biome === Biome.Forest || biome === Biome.Rocky) {
        tap = this.mottleOver(tap, u, v, w, biome);
      } else if (biome === Biome.Grass) {
        const m = Ground.landMottle(u, v, distance);
        tap = [tap[0] * m, tap[1] * m, tap[2] * m];
      } else if (biome === Biome.Dry) {
        const m = Ground.landMottle(u + 13, v + 17, distance);
        tap = [tap[0] * m, tap[1] * m, tap[2] * m];
      }
      r += tap[0] * weight;
      g += tap[1] * weight;
      b += tap[2] * weight;
    }
    if (wWater > 0.0001) {
      const tap = Ground.waterColour(u, v, timeSeconds,
        this.land.waterDepthAt(u, v) * 10.0, distance, footprint);
      r += tap[0] * wWater;
      g += tap[1] * wWater;
      b += tap[2] * wWater;
    }
    return [r, g, b];
  }

  /** The ANISOTROPIC field sample: the pixel's ground footprint is a
   *  parallelogram spanned by the two per-pixel steps; up to ANISO_MAX
   *  taps march along its MAJOR axis, each tap filtered at the MINOR
   *  axis width and blending the continuous biome weights — so region
   *  boundaries stay smooth at the tap scale. */
  private fieldTaps(u: number, v: number, stepXU: number, stepXV: number,
                    stepYU: number, stepYV: number,
                    level: number, timeSeconds: number,
                    distance: number): RGB {
    const ex = Math.hypot(stepXU, stepXV);
    const ey = Math.hypot(stepYU, stepYV);
    if (!Number.isFinite(ex) || !Number.isFinite(ey) || ex < 1e-9 || ey < 1e-9) {
      // the horizon rim: no footprint — the current map, crisp
      return this.smoothTap(u, v, CELL * 2 ** (MIP_LEVELS - 1), level,
        timeSeconds, distance, Math.max(ex, ey));
    }
    let dirU: number;
    let dirV: number;
    let major: number;
    let minor: number;
    if (ex >= ey) {
      major = ex; minor = ey;
      dirU = stepXU / ex; dirV = stepXV / ex;
    } else {
      major = ey; minor = ex;
      dirU = stepYU / ey; dirV = stepYV / ey;
    }
    const aniso = Math.min(ANISO_MAX, Math.max(1, Math.ceil(major / minor)));
    let r = 0.0;
    let g = 0.0;
    let b = 0.0;
    for (let j = 0; j < aniso; j++) {
      const off = ((j + 0.5) / aniso - 0.5) * major;
      const tu = u + dirU * off;
      const tv = v + dirV * off;
      const tap = this.smoothTap(tu, tv, minor, level, timeSeconds,
        distance, Math.max(ex, ey));
      r += tap[0];
      g += tap[1];
      b += tap[2];
    }
    return [r / aniso, g / aniso, b / aniso];
  }

  /** The road overlay: asphalt strips on the land-use grid lines, box-
   *  filtered by footprint coverage (soft edges at range), with faint
   *  length patches and a centre dash faded by distance. */
  private roadOverlay(u: number, v: number, wU: number, wV: number,
                      field: RGB, distance: number): RGB {
    const [dx, dy] = this.land.roadDistances(u, v);
    const wUf = Math.min(wU, 200.0);
    const wVf = Math.min(wV, 200.0);
    const half = this.land.roadHalf;
    const covX = Ground.coverage(u - wUf / 2, u + wUf / 2,
                                 u - dx - half, u - dx + half);
    const covY = Ground.coverage(v - wVf / 2, v + wVf / 2,
                                 v - dy - half, v - dy + half);
    const cov = Math.max(covX, covY);
    if (cov <= 0.0) {
      return field;
    }
    if (this.land.smoothWeightsAt(u, v)[0] > 0.5) {
      return field;          // roads end at the shore — no asphalt on water
    }
    // the nearer road family: its length coordinate and lateral offset
    const alongX = covX >= covY;             // x-family roads run along y
    const along = alongX ? v : u;
    const lateral = alongX ? Math.abs(dx) : Math.abs(dy);
    const patch = along - ROAD_PATCH_LEN * Math.floor(along / ROAD_PATCH_LEN);
    let road: RGB = patch < ROAD_PATCH_LEN / 2 ? ROAD_COLOUR : ROAD_PATCH;
    // the centre dash (thin paint, faded with distance)
    const phase = along - (ROAD_DASH_LEN + ROAD_GAP_LEN)
      * Math.floor(along / (ROAD_DASH_LEN + ROAD_GAP_LEN));
    if (lateral < ROAD_DASH_HALF && phase < ROAD_DASH_LEN) {
      const paint = distance <= ROAD_FADE_NEAR ? 1.0
        : distance >= ROAD_FADE_FAR ? 0.0
          : (ROAD_FADE_FAR - distance) / (ROAD_FADE_FAR - ROAD_FADE_NEAR);
      if (paint > 0.0) {
        road = [
          road[0] + (ROAD_DASH[0] - road[0]) * paint,
          road[1] + (ROAD_DASH[1] - road[1]) * paint,
          road[2] + (ROAD_DASH[2] - road[2]) * paint,
        ];
      }
    }
    return [
      road[0] + (field[0] - road[0]) * (1.0 - cov),
      road[1] + (field[1] - road[1]) * (1.0 - cov),
      road[2] + (field[2] - road[2]) * (1.0 - cov),
    ];
  }

  /** Bilinear corner-ray shadow field for one displayed checker level,
   *  matching the GPU compute pass: ray-trace every grid vertex to the
   *  sun once, cache per level/sun, and sample bilinearly. */
  private shadowVisibility(x: number, y: number,
                           sun: readonly [number, number, number],
                           level: number): number {
    const sunKey = `${sun[0].toFixed(4)},${sun[1].toFixed(4)},${sun[2].toFixed(4)}`;
    let field = this.shadowCache.get(level);
    if (field === undefined || field.sunKey !== sunKey) {
      const cell = 12.0 * 2 ** level;
      const size = Math.max(2, Math.ceil(this.land.period / cell));
      const stepCell = this.land.period / size;
      const values = new Float32Array(size * size);
      const dl = Math.hypot(sun[0], sun[1], sun[2]) || 1;
      const dx = sun[0] / dl, dy = sun[1] / dl, dz = sun[2] / dl;
      if (dz > 0) {
        for (let iy = 0; iy < size; iy++) {
          for (let ix = 0; ix < size; ix++) {
            const px = ix * stepCell;
            const py = iy * stepCell;
            const h = this.land.heightAt(px, py);
            let visibility = 1.0;
            let t = 8.0;
            while (t < 1000.0) {
              const qz = h + 0.25 + dz * t;
              if (qz > TERRAIN_MAX) break;
              if (qz < this.land.heightAt(px + dx * t, py + dy * t)) {
                visibility = 0.0;
                break;
              }
              t += 16.0;
            }
            values[iy * size + ix] = visibility;
          }
        }
      }
      field = { sunKey, size, values };
      this.shadowCache.set(level, field);
    }
    const size = field.size;
    const cell = this.land.period / size;
    const u = x / cell;
    const v = y / cell;
    const iu = Math.floor(u);
    const iv = Math.floor(v);
    const fu = u - iu;
    const fv = v - iv;
    const wrap = (i: number): number => ((i % size) + size) % size;
    const x0 = wrap(iu), y0 = wrap(iv);
    const x1 = wrap(iu + 1), y1 = wrap(iv + 1);
    const s00 = field.values[y0 * size + x0]!;
    const s10 = field.values[y0 * size + x1]!;
    const s01 = field.values[y1 * size + x0]!;
    const s11 = field.values[y1 * size + x1]!;
    const a = s00 + (s10 - s00) * fu;
    const b = s01 + (s11 - s01) * fu;
    return a + (b - a) * fv;
  }

  /** Irregular blotchy texture for grass and mud (GPU landMottle twin).
   *  Rendered up to 1 km from the aircraft, then flat. */
  private static landMottle(u: number, v: number, dist: number): number {
    const qx = u / 19.0;
    const qy = v / 19.0;
    const o1 = Ground.waterPrimeRot(qx, qy, 7);
    const w1 = Ground.waterValue(o1[0] * 7, o1[1] * 7, 821);
    const o2 = Ground.waterPrimeRot(qx, qy, 17);
    const w2 = Ground.waterValue(o2[0] * 17, o2[1] * 17, 823);
    const o3 = Ground.waterPrimeRot(qx, qy, 47);
    const w3 = Ground.waterValue(o3[0] * 47, o3[1] * 47, 827);
    const m = (7 * w1 + 17 * w2 + 47 * w3) / 71;
    const gate = Math.max(0.0, Math.min(1.0, (1000.0 - dist) / 19.0));
    return 1.0 + ((7 / 10) + m * (3 / 5) - 1.0) * gate;
  }

  /** Procedural wavy water normal: prime-frequency travelling waves
   *  (the GPU waterNormal's exact twin), each with its own phase. */
  private static waterNormal(u: number, v: number, t: number,
                             depthM: number, dist: number,
                             footprint: number): RGB {
    // Many prime frequencies spanning 10 m (LF) to 5 cm (HF); every
    // coefficient is a prime number. Frequencies fade with distance and
    // with pixel footprint (Nyquist band-limit), preventing square moire.
    const d = Math.max(0.0, Math.min(1.0, depthM / 10.0));
    const gate = Math.max(0.0, Math.min(1.0, (1000.0 - dist) / 19.0));
    const m1 = Math.hypot(2, 3);
    const ux1 = 2 / m1, uy1 = 3 / m1;
    const k1x = ux1 * (2 / 3), k1y = uy1 * (2 / 3);
    const m2 = Math.hypot(-5, 7);
    const ux2 = -5 / m2, uy2 = 7 / m2;
    const k2x = ux2 * (3 / 3), k2y = uy2 * (3 / 3);
    const m3 = Math.hypot(11, -13);
    const ux3 = 11 / m3, uy3 = -13 / m3;
    const k3x = ux3 * (5 / 3), k3y = uy3 * (5 / 3);
    const m4 = Math.hypot(17, 19);
    const ux4 = 17 / m4, uy4 = 19 / m4;
    const k4x = ux4 * (7 / 3), k4y = uy4 * (7 / 3);
    const m5 = Math.hypot(-23, 29);
    const ux5 = -23 / m5, uy5 = 29 / m5;
    const k5x = ux5 * (11 / 3), k5y = uy5 * (11 / 3);
    const m6 = Math.hypot(31, -37);
    const ux6 = 31 / m6, uy6 = -37 / m6;
    const k6x = ux6 * (17 / 3), k6y = uy6 * (17 / 3);
    const m7 = Math.hypot(41, 43);
    const ux7 = 41 / m7, uy7 = 43 / m7;
    const k7x = ux7 * (29 / 3), k7y = uy7 * (29 / 3);
    const m8 = Math.hypot(-53, 59);
    const ux8 = -53 / m8, uy8 = 59 / m8;
    const k8x = ux8 * (47 / 3), k8y = uy8 * (47 / 3);
    const m9 = Math.hypot(61, -67);
    const ux9 = 61 / m9, uy9 = -67 / m9;
    const k9x = ux9 * (79 / 3), k9y = uy9 * (79 / 3);
    const m10 = Math.hypot(71, 73);
    const ux10 = 71 / m10, uy10 = 73 / m10;
    const k10x = ux10 * (127 / 3), k10y = uy10 * (127 / 3);
    const m11 = Math.hypot(-83, 89);
    const ux11 = -83 / m11, uy11 = 89 / m11;
    const k11x = ux11 * (197 / 3), k11y = uy11 * (197 / 3);
    const m12 = Math.hypot(97, -101);
    const ux12 = 97 / m12, uy12 = -101 / m12;
    const k12x = ux12 * (263 / 3), k12y = uy12 * (263 / 3);
    const m13 = Math.hypot(103, 107);
    const ux13 = 103 / m13, uy13 = 107 / m13;
    const k13x = ux13 * (349 / 3), k13y = uy13 * (349 / 3);
    const m14 = Math.hypot(-109, 113);
    const ux14 = -109 / m14, uy14 = 113 / m14;
    const k14x = ux14 * (379 / 3), k14y = uy14 * (379 / 3);
    const c1 = Math.cos(u * k1x + v * k1y + t * 2 + 3);
    const c2 = Math.cos(u * k2x + v * k2y + t * 3 + 5);
    const c3 = Math.cos(u * k3x + v * k3y + t * 5 + 7);
    const c4 = Math.cos(u * k4x + v * k4y + t * 7 + 11);
    const c5 = Math.cos(u * k5x + v * k5y + t * 11 + 13);
    const c6 = Math.cos(u * k6x + v * k6y + t * 13 + 17);
    const c7 = Math.cos(u * k7x + v * k7y + t * 17 + 19);
    const c8 = Math.cos(u * k8x + v * k8y + t * 19 + 23);
    const c9 = Math.cos(u * k9x + v * k9y + t * 23 + 29);
    const c10 = Math.cos(u * k10x + v * k10y + t * 29 + 31);
    const c11 = Math.cos(u * k11x + v * k11y + t * 31 + 37);
    const c12 = Math.cos(u * k12x + v * k12y + t * 37 + 41);
    const c13 = Math.cos(u * k13x + v * k13y + t * 41 + 43);
    const c14 = Math.cos(u * k14x + v * k14y + t * 43 + 47);
    const h1 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 * 2 / 19));
    const h2 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 3 * 2 / 19));
    const h3 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 5 * 2 / 19));
    const h4 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 7 * 2 / 19));
    const h5 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 11 * 2 / 19));
    const h6 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 17 * 2 / 19));
    const h7 = Math.max(0.0, Math.min(1.0, 1.0 - d * 29 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 29 * 2 / 19));
    const h8 = Math.max(0.0, Math.min(1.0, 1.0 - d * 47 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 47 * 2 / 19));
    const h9 = Math.max(0.0, Math.min(1.0, 1.0 - d * 79 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 79 * 2 / 19));
    const h10 = Math.max(0.0, Math.min(1.0, 1.0 - d * 127 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 127 * 2 / 19));
    const h11 = Math.max(0.0, Math.min(1.0, 1.0 - d * 197 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 197 * 2 / 19));
    const h12 = Math.max(0.0, Math.min(1.0, 1.0 - d * 263 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 263 * 2 / 19));
    const h13 = Math.max(0.0, Math.min(1.0, 1.0 - d * 349 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 349 * 2 / 19));
    const h14 = Math.max(0.0, Math.min(1.0, 1.0 - d * 379 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 379 * 2 / 19));
    const dx = ux1 * c1 * 53 * h1
      + ux2 * c2 * 47 * h2
      + ux3 * c3 * 43 * h3
      + ux4 * c4 * 41 * h4
      + ux5 * c5 * 37 * h5
      + ux6 * c6 * 31 * h6
      + ux7 * c7 * 29 * h7
      + ux8 * c8 * 23 * h8
      + ux9 * c9 * 19 * h9
      + ux10 * c10 * 17 * h10
      + ux11 * c11 * 13 * h11
      + ux12 * c12 * 11 * h12
      + ux13 * c13 * 7 * h13
      + ux14 * c14 * 2 * h14;
    const dy = uy1 * c1 * 53 * h1
      + uy2 * c2 * 47 * h2
      + uy3 * c3 * 43 * h3
      + uy4 * c4 * 41 * h4
      + uy5 * c5 * 37 * h5
      + uy6 * c6 * 31 * h6
      + uy7 * c7 * 29 * h7
      + uy8 * c8 * 23 * h8
      + uy9 * c9 * 19 * h9
      + uy10 * c10 * 17 * h10
      + uy11 * c11 * 13 * h11
      + uy12 * c12 * 11 * h12
      + uy13 * c13 * 7 * h13
      + uy14 * c14 * 2 * h14;
    const nx = -dx / 373;
    const ny = -dy / 373;
    const inv = 1.0 / Math.hypot(nx, ny, 1.0);
    return [nx * inv, ny * inv, inv];
  }

  private static waterPrimeRot(u: number, v: number,
                               prime: number): [number, number] {
    const angle = prime * 2.0;                 // each prime at its own angle
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [u * c - v * s, u * s + v * c];
  }

  private static waterColour(u: number, v: number, t: number,
                             depthM: number, dist: number,
                             footprint: number): RGB {
    const d = Math.max(0.0, Math.min(1.0, depthM / 10.0));
    const gate = Math.max(0.0, Math.min(1.0, (1000.0 - dist) / 19.0));
    const bu = u / 19.0;
    const bv = v / 19.0;
    const warpX = Ground.waterValue(bu * 3.0 + 2.0 + t / 11.0,
      bv * 3.0 + 3.0 + t / 13.0, 701) - 0.5;
    const warpY = Ground.waterValue(bu * 5.0 + 5.0 - t / 17.0,
      bv * 5.0 + 7.0 + t / 19.0, 709) - 0.5;
    const qu = bu + warpX / 7.0;
    const qv = bv + warpY / 7.0;
    const o1 = Ground.waterPrimeRot(qu, qv, 2);
    const w1 = Ground.waterValue(o1[0] * 2 + 2 + t / 3,
      o1[1] * 2 + 3 + t / 5, 719);
    const o2 = Ground.waterPrimeRot(qu, qv, 3);
    const w2 = Ground.waterValue(o2[0] * 3 + 3 + t / 5,
      o2[1] * 3 + 5 + t / 7, 727);
    const o3 = Ground.waterPrimeRot(qu, qv, 5);
    const w3 = Ground.waterValue(o3[0] * 5 + 5 + t / 7,
      o3[1] * 5 + 7 + t / 11, 733);
    const o4 = Ground.waterPrimeRot(qu, qv, 7);
    const w4 = Ground.waterValue(o4[0] * 7 + 7 + t / 11,
      o4[1] * 7 + 11 + t / 13, 739);
    const o5 = Ground.waterPrimeRot(qu, qv, 11);
    const w5 = Ground.waterValue(o5[0] * 11 + 11 + t / 13,
      o5[1] * 11 + 13 + t / 17, 743);
    const o6 = Ground.waterPrimeRot(qu, qv, 17);
    const w6 = Ground.waterValue(o6[0] * 17 + 13 + t / 17,
      o6[1] * 17 + 17 + t / 19, 751);
    const o7 = Ground.waterPrimeRot(qu, qv, 29);
    const w7 = Ground.waterValue(o7[0] * 29 + 17 + t / 19,
      o7[1] * 29 + 19 + t / 23, 757);
    const o8 = Ground.waterPrimeRot(qu, qv, 47);
    const w8 = Ground.waterValue(o8[0] * 47 + 19 + t / 23,
      o8[1] * 47 + 23 + t / 29, 761);
    const o9 = Ground.waterPrimeRot(qu, qv, 79);
    const w9 = Ground.waterValue(o9[0] * 79 + 23 + t / 29,
      o9[1] * 79 + 29 + t / 31, 769);
    const o10 = Ground.waterPrimeRot(qu, qv, 127);
    const w10 = Ground.waterValue(o10[0] * 127 + 29 + t / 31,
      o10[1] * 127 + 31 + t / 37, 773);
    const o11 = Ground.waterPrimeRot(qu, qv, 197);
    const w11 = Ground.waterValue(o11[0] * 197 + 31 + t / 37,
      o11[1] * 197 + 37 + t / 41, 787);
    const o12 = Ground.waterPrimeRot(qu, qv, 263);
    const w12 = Ground.waterValue(o12[0] * 263 + 37 + t / 41,
      o12[1] * 263 + 41 + t / 43, 797);
    const o13 = Ground.waterPrimeRot(qu, qv, 349);
    const w13 = Ground.waterValue(o13[0] * 349 + 41 + t / 43,
      o13[1] * 349 + 43 + t / 47, 809);
    const o14 = Ground.waterPrimeRot(qu, qv, 379);
    const w14 = Ground.waterValue(o14[0] * 379 + 43 + t / 47,
      o14[1] * 379 + 47 + t / 53, 811);
    const h1 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 * 2 / 19));
    const h2 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 3 * 2 / 19));
    const h3 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 5 * 2 / 19));
    const h4 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 7 * 2 / 19));
    const h5 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 11 * 2 / 19));
    const h6 = gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 17 * 2 / 19));
    const h7 = Math.max(0.0, Math.min(1.0, 1.0 - d * 29 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 29 * 2 / 19));
    const h8 = Math.max(0.0, Math.min(1.0, 1.0 - d * 47 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 47 * 2 / 19));
    const h9 = Math.max(0.0, Math.min(1.0, 1.0 - d * 79 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 79 * 2 / 19));
    const h10 = Math.max(0.0, Math.min(1.0, 1.0 - d * 127 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 127 * 2 / 19));
    const h11 = Math.max(0.0, Math.min(1.0, 1.0 - d * 197 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 197 * 2 / 19));
    const h12 = Math.max(0.0, Math.min(1.0, 1.0 - d * 263 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 263 * 2 / 19));
    const h13 = Math.max(0.0, Math.min(1.0, 1.0 - d * 349 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 349 * 2 / 19));
    const h14 = Math.max(0.0, Math.min(1.0, 1.0 - d * 379 / 31))
      * gate
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 379 * 2 / 19));
    const total = 53 * h1 + 47 * h2 + 43 * h3 + 41 * h4 + 37 * h5 + 31 * h6 + 29 * h7 + 23 * h8 + 19 * h9 + 17 * h10 + 13 * h11 + 11 * h12 + 7 * h13 + 2 * h14;
    const blend = (53 * h1 * w1
      + 47 * h2 * w2
      + 43 * h3 * w3
      + 41 * h4 * w4
      + 37 * h5 * w5
      + 31 * h6 * w6
      + 29 * h7 * w7
      + 23 * h8 * w8
      + 19 * h9 * w9
      + 17 * h10 * w10
      + 13 * h11 * w11
      + 11 * h12 * w12
      + 7 * h13 * w13
      + 2 * h14 * w14) / Math.max(total, 2.0);
    const k = Math.max(0.0, Math.min(1.0, blend));
    const shallowTint: RGB = [23, 53, 89];
    const deepTint: RGB = [13, 31, 59];
    const gain = 2.0 / 3.0 + k / 5.0;
    return [
      (shallowTint[0] + (deepTint[0] - shallowTint[0]) * d) * gain,
      (shallowTint[1] + (deepTint[1] - shallowTint[1]) * d) * gain,
      (shallowTint[2] + (deepTint[2] - shallowTint[2]) * d) * gain,
    ];
  }

  private static waterHash(ix: number, iy: number, salt: number): number {
    let h = (Math.imul(ix >>> 0, 374761393)
      + Math.imul(iy >>> 0, 668265263)
      + Math.imul(salt >>> 0, 2246822519)) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
    h = (h ^ (h >>> 16)) >>> 0;
    return h / 4294967296;
  }

  private static waterValue(u: number, v: number, salt: number): number {
    const ix = Math.floor(u);
    const iy = Math.floor(v);
    const fx = u - ix;
    const fy = v - iy;
    const sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    const sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    const a = Ground.waterHash(ix, iy, salt);
    const b = Ground.waterHash(ix + 1, iy, salt);
    const c = Ground.waterHash(ix, iy + 1, salt);
    const d = Ground.waterHash(ix + 1, iy + 1, salt);
    const ab = a + (b - a) * sx;
    const cd = c + (d - c) * sx;
    return ab + (cd - ab) * sy;
  }

  /** The ground colour for one pixel: (u, v) is the ground point, the
   *  steps are the footprint's per-pixel ground extents (right, down),
   *  eyeHeight picks the mip map, and distance drives the haze, the
   *  road dash and the marking fades. The biome comes from the land-use
   *  map (per tap); the runway is painted last, over everything. */
  sample(u: number, v: number, stepXU: number, stepXV: number,
         stepYU: number, stepYV: number, distance: number,
         eyeHeight: number, camPos?: readonly [number, number, number],
         timeSeconds?: number): RGB {
    const level = Ground.levelOf(eyeHeight);
    let colour = this.fieldTaps(u, v, stepXU, stepXV, stepYU, stepYV, level,
      timeSeconds ?? 0.0, distance);
    colour = this.roadOverlay(u, v, Math.hypot(stepXU, stepXV),
                              Math.hypot(stepYU, stepYV), colour, distance);
    // THE RELIEF: the surface normal against the sun, normalised so the
    // flat plain keeps its exact palette (roads shade with their hill);
    // the mood's sun when set, else the classic constant
    const mood = groundRender.mood;
    const sun = mood === null ? SUN_DIR : mood.sunDir;
    const ambientScale = mood === null ? 1.0 : mood.ambient;
    const flat = SHADE_AMBIENT + SHADE_SUN * sun[2];
    const n = this.land.normalAt(u, v);
    const ndl = Math.max(0.0, n[0] * sun[0] + n[1] * sun[1]
                                + n[2] * sun[2]);
    const f = (SHADE_AMBIENT + SHADE_SUN * ndl) / flat;
    colour = [Math.min(255.0, colour[0] * f),
              Math.min(255.0, colour[1] * f),
              Math.min(255.0, colour[2] * f)];
    if (groundRender.sunShadows) {
      const shadowLevel = Math.max(0, Math.min(5, Math.round(level)));
      const sh = this.shadowVisibility(u, v, sun, shadowLevel);
      const sf = 0.38 + 0.62 * sh;
      colour = [colour[0] * sf, colour[1] * sf, colour[2] * sf];
    }
    // WATER: procedural wavy normal shading + sun specular + sky sheen
    const waterMix = Math.max(0, Math.min(1,
      this.land.smoothWeightsAt(u, v)[0]));
    const waterDetail = waterMix
      * Math.max(0, Math.min(1, (1000.0 - distance) / 19.0));
    if (waterMix > 0.001) {
      const waterDepthM = this.land.waterDepthAt(u, v) * 10.0;
      const footprint = Math.max(Math.hypot(stepXU, stepXV),
        Math.hypot(stepYU, stepYV));
      const wn = Ground.waterNormal(u, v, timeSeconds ?? 0.0,
        waterDepthM, distance, footprint);
      const ndl = Math.max(0,
        wn[0] * sun[0] + wn[1] * sun[1] + wn[2] * sun[2]);
      const waterShade = 0.72 + 0.38 * ndl;
      const shade = 1.0 + (waterShade - 1.0) * waterDetail;
      colour = [colour[0] * shade, colour[1] * shade, colour[2] * shade];
      if (camPos !== undefined) {
        const gz = this.land.heightAt(u, v);
        let vx = camPos[0] - u, vy = camPos[1] - v, vz = camPos[2] - gz;
        const vl = Math.hypot(vx, vy, vz) || 1.0;
        vx /= vl; vy /= vl; vz /= vl;
        const dx = -sun[0], dy = -sun[1], dz = -sun[2];
        const dn = dx * wn[0] + dy * wn[1] + dz * wn[2];
        const rx = dx - 2.0 * dn * wn[0];
        const ry = dy - 2.0 * dn * wn[1];
        const rz = dz - 2.0 * dn * wn[2];
        const rdotv = Math.max(0, rx * vx + ry * vy + rz * vz);
        const spec = Math.pow(rdotv, 61.0) * 3.0
          + Math.pow(rdotv, 7.0) * (1.0 / 2.0);
        const sunGate = Math.max(0, Math.min(1, sun[2] * 3.0 + 1.0 / 3.0))
          * Math.max(0, Math.min(1,
            mood === null ? 1.0 : mood.brightness));
        const disc = mood === null ? [255, 253, 242] : mood.disc;
        const specColour: RGB = [
          1.0 + (disc[0] / 255.0 - 1.0) * (1.0 / 3.0),
          1.0 + (disc[1] / 255.0 - 1.0) * (1.0 / 3.0),
          1.0 + (disc[2] / 255.0 - 1.0) * (1.0 / 3.0),
        ];
        const sk = spec * sunGate * waterDetail * 255.0;
        colour = [
          colour[0] + specColour[0] * sk,
          colour[1] + specColour[1] * sk,
          colour[2] + specColour[2] * sk,
        ];
        const fresnel = Math.pow(
          1.0 - Math.max(0, wn[0] * vx + wn[1] * vy + wn[2] * vz), 4);
        const fog = mood === null ? [184, 200, 214] : mood.fog;
        const zenith = mood === null ? [30, 46, 84] : mood.zenith;
        const fk = fresnel * (1.0 / 5.0) * sunGate * waterDetail * 255.0;
        colour = [
          colour[0] + ((fog[0] + (zenith[0] - fog[0]) * (1.0 / 3.0)) / 255.0) * fk,
          colour[1] + ((fog[1] + (zenith[1] - fog[1]) * (1.0 / 3.0)) / 255.0) * fk,
          colour[2] + ((fog[2] + (zenith[2] - fog[2]) * (1.0 / 3.0)) / 255.0) * fk,
        ];
        // Procedural shore lace: foam only where the heightmap is shallow.
        const shoreGate = Math.max(0, Math.min(1,
          1.0 - waterDepthM / 3.0));
        const laceRot = Ground.waterPrimeRot(u / 13.0, v / 13.0, 17);
        const lace = Ground.waterValue(
          laceRot[0] * 17.0 + (timeSeconds ?? 0.0) / 7.0,
          laceRot[1] * 17.0 - (timeSeconds ?? 0.0) / 11.0, 757);
        const foam = shoreGate
          * Math.max(0, Math.min(1, (lace - 3.0 / 5.0) * 5.0)) * waterDetail;
        colour = [
          colour[0] + 233.0 * foam * (1.0 / 3.0),
          colour[1] + 241.0 * foam * (1.0 / 3.0),
          colour[2] + 251.0 * foam * (1.0 / 3.0),
        ];
      }
    }
    // the mood's ambient: the whole composed ground dims with the hour
    colour = [colour[0] * ambientScale,
              colour[1] * ambientScale,
              colour[2] * ambientScale];
    // the runway's footprint coverage: soft slab edges in both axes
    const wU = Math.min(Math.hypot(stepXU, stepXV), RUNWAY_FILTER_MAX);
    const wV = Math.min(Math.hypot(stepYU, stepYV), RUNWAY_FILTER_MAX);
    const cov = Ground.coverage(u - wU / 2, u + wU / 2, RUNWAY.near, RUNWAY.far)
                * Ground.coverage(v - wV / 2, v + wV / 2, -RUNWAY.half, RUNWAY.half);
    if (cov <= 0.0) {
      return colour;
    }
    const rw = this.runwayShade(u, v, distance);
    if (cov >= 1.0) {
      return rw;
    }
    return [
      rw[0] + (colour[0] - rw[0]) * (1.0 - cov),
      rw[1] + (colour[1] - rw[1]) * (1.0 - cov),
      rw[2] + (colour[2] - rw[2]) * (1.0 - cov),
    ];
  }

  /** Interval coverage in [0, 1]: the fraction of [a, b] inside [lo, hi]. */
  private static coverage(a: number, b: number, lo: number, hi: number): number {
    const inside = Math.min(b, hi) - Math.max(a, lo);
    if (inside <= 0.0) {
      return 0.0;
    }
    return Math.min(1.0, inside / (b - a));
  }

  /** The runway's texture at a ground point on the slab, with the paint
   *  faded by distance. */
  private runwayShade(x: number, y: number,
                      distance: number): RGB {
    const along = x - RUNWAY.near;
    const paint = distance <= MARK_FADE_NEAR ? 1.0
      : distance >= MARK_FADE_FAR ? 0.0
        : (MARK_FADE_FAR - distance) / (MARK_FADE_FAR - MARK_FADE_NEAR);
    // asphalt with alternating repair patches (110 m patches never alias)
    const patch = Math.floor(along / RUNWAY.patch) & 1;
    const base: RGB = patch === 0 ? [77, 85, 95] : [96, 104, 114];
    let colour: RGB = base;
    // threshold stripes: 8 bars across the first 24 m, centre gap kept clear
    if (along <= RUNWAY.threshold) {
      const bar = Math.floor(y / RUNWAY.bar);
      const inBar = y - bar * RUNWAY.bar < RUNWAY.barGap;
      if (inBar && bar !== 0 && bar !== -1) {
        colour = [232, 236, 244];
      }
    }
    // the dashed centre line
    const centre = along - RUNWAY.dashFrom;
    if (colour === base && centre >= 0.0 && x <= RUNWAY.far - RUNWAY.dash
        && centre % (RUNWAY.dash + RUNWAY.dashGap) < RUNWAY.dash
        && Math.abs(y) <= 0.9) {
      colour = [232, 236, 244];
    }
    // the side lines
    if (colour === base && Math.abs(Math.abs(y) - RUNWAY.half) <= 0.4) {
      colour = [232, 236, 244];
    }
    if (colour !== base && paint < 1.0) {
      colour = [
        base[0] + (232 - base[0]) * paint,
        base[1] + (236 - base[1]) * paint,
        base[2] + (244 - base[2]) * paint,
      ];
    }
    return colour;
  }
}
