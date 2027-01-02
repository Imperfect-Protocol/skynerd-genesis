/**
 * The world's ground, for the cockpit's 3D pipeline.
 *
 * The ground is an INFINITE STREAM of textured terrain sampled PER PIXEL
 * (never filled as polygons), streaming under the aircraft as it flies.
 * Cells render only within K distance (drawDistance, scaled by the render
 * range slider) of the camera; beyond K the world fades into sky haze.
 *
 * The terrain colour is the continuous blend of the sampled biome
 * palettes (grass, dry mud, rocky gravel, forest with tree-canopy mix,
 * bog and water) with procedural noise, filtered anisotropically (up to
 * 16 taps along the footprint's major axis, each filtered at the minor
 * width), plus the road and runway paint.
 *
 * THE LANDSCAPE: the LandUse layer (src/app/land.ts) plans the world —
 * a procedural 512x512 land-use texture (16 m texels, tiling every 8 km)
 * that decides what each point IS: grass, dry, rock, forest, bog, or
 * WATER (lakes and rivers). Each biome owns its sampled palette; the
 * ROADS are painted as asphalt strips along the map's grid lines
 * (ending at every shore), and the runway is painted over everything
 * with its markings, slab edges box-filtered by coverage.
 *
 * Flat for now: the surface is the z = 0 plane, so the ray intersection
 * is analytic. The query surface — heightAt, intersectRay, sample — is
 * deliberately the stable contract: mountains and valleys arrive later
 * as a height field (heightAt) with a marching intersectRay, and the
 * cockpit pipeline does not change.
 */
import {
  MAX_GROUND_RAY_MARCH_STEPS, MAX_GROUND_VISIBILITY_RAY_STEPS,
} from "../core/loop-limits.js";
import { APRONS, Biome, FIELD, FIELD_ELEV, LandUse, MAXMIP_LEVELS, RUNWAY, SUN_DIR, TAXIWAYS, TERRAIN_MAX, hash01, type Apron, type Taxiway } from "./land.js";
import { groundRender } from "./ground-render.js";
import {
  FOREST_TREE_MIX, TARMAC_PALETTE, TEXTURE_PALETTES, TREE_PALETTE,
  mixRGB, paletteMean, samplePalette, type RGB,
} from "./texture-palettes.js";

/** The roads: tarmac.jpg sampled colours along the land-use grid lines,
 *  with faint length patches and a white centre dash that fades out. */
/** Shadow-field altitude levels: one cached field per doubling of eye
 *  height above ~125 ft. */
const SHADOW_LEVELS = 6;
const SHADOW_ALT_PER_LEVEL = 125.0 * 0.3048;

const ROAD_COLOUR: RGB = TARMAC_PALETTE[1]!.colour;
const ROAD_PATCH: RGB = TARMAC_PALETTE[2]!.colour;
const ROAD_DASH: RGB = [200, 205, 214];
const ROAD_DASH_HALF = 0.35;       // centre dash halfwidth, m
const ROAD_DASH_LEN = 3.0;         // dash, m
const ROAD_GAP_LEN = 4.0;          // gap, m
const ROAD_PATCH_LEN = 40.0;       // length patches, m
const ROAD_FADE_NEAR = 300.0;      // dash fully painted below, m
const ROAD_FADE_FAR = 800.0;       // dash fully faded beyond, m

/** Taxiway/apron tarmac and markings (mirrored in WGSL_GROUND). */
const TAXI_YELLOW: RGB = [232, 197, 71];
const TAXI_EDGE: RGB = [225, 225, 210];
const APRON_WHITE: RGB = [220, 224, 220];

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
  heightAt(x: number, y: number, nearWeight: number = 0): number {
    return this.land.heightAt(x, y, nearWeight);
  }

  /** CPU near-field hex weight, honoring the toolbar feature flag. */
  private nearWeightAt(distance: number): number {
    return groundRender.hexTerrain
      ? this.land.nearWeightAtDistance(distance)
      : 0;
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
               dx: number, dy: number, dz: number,
               timeSeconds: number = 0): number | null {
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
    for (let guard = 0; guard < MAX_GROUND_RAY_MARCH_STEPS; guard++) {
      const z = oz + dz * t;
      const h = this.surfaceHeightAt(ox + dx * t, oy + dy * t,
        timeSeconds, this.nearWeightAt(t), t, ox, oy);
      if (z <= h) {
        // crossed into the hill: refine the crossing between prev..t
        // by FALSE POSITION — the gap to the surface is near-linear,
        // so the interpolated probes land close within a few tries
        if (prev === t) {
          return t;                         // the first probe hit
        }
        let lo = prev;
        let hi = t;
        let flo = (oz + dz * lo) - this.surfaceHeightAt(ox + dx * lo,
          oy + dy * lo, timeSeconds, this.nearWeightAt(lo), lo, ox, oy);
        let fhi = z - h;
        const close = Math.max(0.25, 0.001 * t);
        for (let i = 0; i < 6 && hi - lo > close; i++) {
          const mid = lo + (hi - lo) * (flo / (flo - fhi));
          const fm = (oz + dz * mid) - this.surfaceHeightAt(ox + dx * mid,
            oy + dy * mid, timeSeconds, this.nearWeightAt(mid), mid, ox, oy);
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
    return null;
  }

  /** Shadow-field altitude level for an eye height: one cached field
   *  per doubling above the base rung, clamped to the pyramid's ends. */
  private static shadowLevelOf(eyeHeight: number): number {
    return Math.max(0.0, Math.min(SHADOW_LEVELS - 1.0,
      Math.log2(Math.max(eyeHeight, 1e-6) / SHADOW_ALT_PER_LEVEL)));
  }

  /** Noise-picked terrain colour within the biome's weighted palette. */
  private static biomeColour(u: number, v: number, biome: Biome,
                             dist: number): RGB {
    const qx = u / 19.0 + biome * 3;
    const qy = v / 19.0 + biome * 5;
    const mul = biome === Biome.Forest ? 1 : 10;
    const o1 = Ground.waterPrimeRot(qx, qy, 3);
    const w1 = Ground.waterValue(o1[0] * 3 * mul, o1[1] * 3 * mul, 901);
    const o2 = Ground.waterPrimeRot(qx, qy, 7);
    const w2 = Ground.waterValue(o2[0] * 7 * mul, o2[1] * 7 * mul, 907);
    const m = (3 * w1 + 7 * w2) / 10;
    const noiseT = Math.max(0, Math.min(1, (m - 0.2) / 0.6));
    // Fast exponential approximation over base rangeDist 200 -> 2000 m
    // (world 480 -> 4800 m at default render range 2.4x): 3 linear segments
    // 1.0 -> 0.335 -> 0.090 -> 0.0, no exp() per pixel.
    const s = Math.max(0, Math.min(3, (dist - 200) / 600));
    const strength = s < 1
      ? 1 + (0.335 - 1) * s
      : s < 2
        ? 0.335 + (0.090 - 0.335) * (s - 1)
        : 0.090 + (0 - 0.090) * (s - 2);
    const base = mixRGB(
      paletteMean(TEXTURE_PALETTES[biome]),
      samplePalette(TEXTURE_PALETTES[biome], noiseT),
      strength);
    if (biome === Biome.Forest) {
      const tree = mixRGB(
        paletteMean(TREE_PALETTE),
        samplePalette(TREE_PALETTE, noiseT),
        strength);
      return mixRGB(base, tree, FOREST_TREE_MIX);
    }
    return base;
  }

  /** One smooth-colour tap: blend the biome palettes by the continuous
   *  render weights (the GPU smoothTex law). */
  private smoothTap(u: number, v: number, timeSeconds: number,
                    distance: number, footprint: number): RGB {
    const nearWeight = this.nearWeightAt(distance);
    const weights = this.land.smoothWeightsAt(u, v, nearWeight);
    const wWater = weights[0];
    const wDry = weights[1];
    const wRocky = weights[2];
    const wForest = weights[3];
    const wBog = weights[4];
    const wGrass = Math.max(0,
      1 - wWater - wDry - wRocky - wForest - wBog);
    const list: readonly (readonly [Biome, number])[] = [
      [Biome.Grass, wGrass], [Biome.Dry, wDry],
      [Biome.Rocky, wRocky], [Biome.Forest, wForest],
      [Biome.Bog, wBog],
    ];
    let r = 0.0, g = 0.0, b = 0.0;
    for (const [biome, weight] of list) {
      if (weight <= 0.0001) {
        continue;
      }
      const tap = Ground.biomeColour(u, v, biome, distance);
      r += tap[0] * weight;
      g += tap[1] * weight;
      b += tap[2] * weight;
    }
    const landWeight = wGrass + wDry + wRocky + wForest + wBog;
    const depthNorm = this.land.waterDepthAt(u, v, nearWeight);
    const depthM = depthNorm * 10.0;
    // Terrain colour bands up to 1 km; beyond 4 km a single colour
    // (the blend of all biome colours); interpolate between.
    const farBlend = Math.max(0, Math.min(1, (1000 - distance) / 3000));
    r += (70.125 * landWeight - r) * farBlend;
    g += (63.25 * landWeight - g) * farBlend;
    b += (21.5 * landWeight - b) * farBlend;
    if (wWater > 0.0001) {
      const tap = Ground.waterColour(u, v, timeSeconds,
        depthM, distance, footprint);
      const opacity = Math.max(0.0, Math.min(1.0, depthM / 5.0));
      const mudBase = Ground.biomeColour(u, v, Biome.Dry, distance);
      const bogBase = Ground.biomeColour(u, v, Biome.Bog, distance);
      const bottomMix = Math.max(0, Math.min(1,
        this.land.bogTextureAt(u, v, nearWeight)));
      const bottom: RGB = [
        mudBase[0] + (bogBase[0] - mudBase[0]) * bottomMix,
        mudBase[1] + (bogBase[1] - mudBase[1]) * bottomMix,
        mudBase[2] + (bogBase[2] - mudBase[2]) * bottomMix,
      ];
      const under = [
        (bottom[0] / 255.0) * tap[0],
        (bottom[1] / 255.0) * tap[1],
        (bottom[2] / 255.0) * tap[2],
      ];
      const waterR = under[0]! + (tap[0] - under[0]!) * opacity;
      const waterG = under[1]! + (tap[1] - under[1]!) * opacity;
      const waterB = under[2]! + (tap[2] - under[2]!) * opacity;
      r += waterR * wWater;
      g += waterG * wWater;
      b += waterB * wWater;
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
                    timeSeconds: number, distance: number): RGB {
    const ex = Math.hypot(stepXU, stepXV);
    const ey = Math.hypot(stepYU, stepYV);
    if (!Number.isFinite(ex) || !Number.isFinite(ey) || ex < 1e-9 || ey < 1e-9) {
      // the horizon rim: no footprint — the current map, crisp
      return this.smoothTap(u, v, timeSeconds, distance,
        Math.max(ex, ey));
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
      const tap = this.smoothTap(tu, tv, timeSeconds,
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

  /** Bilinear corner-ray shadow field for one altitude shadow level,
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
        // orthonormal basis around the sun direction
        const bl = Math.hypot(dy, -dx) || 1;
        const bx = dy / bl, by = -dx / bl, bz = 0;
        const cx = dy * bz - dz * by;
        const cy = dz * bx - dx * bz;
        const cz = dx * by - dy * bx;
        const coneCos = Math.cos(30 * Math.PI / 180);
        for (let iy = 0; iy < size; iy++) {
          for (let ix = 0; ix < size; ix++) {
            const px = ix * stepCell;
            const py = iy * stepCell;
            const h = this.land.heightAt(px, py);
            let visibility = 0.0;
            for (let j = 0; j < 5; j++) {
              let rx = dx, ry = dy, rz = dz;
              let weight = 0.5;
              if (j > 0) {
                const u = (j - 1 + hash01(ix, iy, 101 + j * 2)) / 4;
                const phi = hash01(ix, iy, 102 + j * 2) * 2 * Math.PI;
                const cosTheta = 1 - u * (1 - coneCos);
                const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
                const cp = Math.cos(phi), sp = Math.sin(phi);
                rx = dx * cosTheta + (bx * cp + cx * sp) * sinTheta;
                ry = dy * cosTheta + (by * cp + cy * sp) * sinTheta;
                rz = dz * cosTheta + (bz * cp + cz * sp) * sinTheta;
                const rl = Math.hypot(rx, ry, rz) || 1;
                rx /= rl; ry /= rl; rz /= rl;
                weight = 0.125;
              }
              if (rz <= 0) continue;
              let rayVis = 1.0;
              let t = 8.0;
              for (let guard = 0;
                   guard < MAX_GROUND_VISIBILITY_RAY_STEPS && t < 2000.0;
                   guard++) {
                const qz = h + 0.25 + rz * t;
                if (qz > TERRAIN_MAX) break;
                if (qz < this.land.heightAt(px + rx * t, py + ry * t)) {
                  rayVis = 0.0;
                  break;
                }
                t += 16.0;
              }
              visibility += weight * rayVis;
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

  /** Rotate world coordinates into a wave's own frame. */
  private static waterRot(u: number, v: number,
                          angle: number): [number, number] {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [u * c + v * s, -u * s + v * c];
  }

  /** Irregular blotchy texture for grass and mud (GPU landMottle twin).
   *  Rendered up to 600 m from the aircraft, then flat. */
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
    const gate = Math.max(0.0, Math.min(1.0, (600.0 - dist) / 19.0));
    return 1.0 + ((7 / 10) + m * (3 / 5) - 1.0) * gate;
  }

  private static waterTileWeight(u: number, v: number,
                                  camX: number, camY: number): number {
    const s = Math.max(0.1, Math.min(4, groundRender.renderRange));
    const units = Math.max(1, Math.round((80 * s) / 16));
    const halfCells = Math.min(320, units * 16);
    const nearHalf = halfCells * 12;
    const nx = Math.floor(camX / 12) * 12;
    const ny = Math.floor(camY / 12) * 12;
    const edge = Math.max(Math.abs(u - nx), Math.abs(v - ny));
    const limit = nearHalf + 192;
    if (edge >= limit) {
      return 0;
    }
    const t = Math.max(0, Math.min(1, (edge - nearHalf) / 192));
    return 1 - t * t * (3 - 2 * t);
  }

  private static waterMeshHeight(u: number, v: number, t: number,
                                 depthM: number, dist: number,
                                 camX: number = 0, camY: number = 0): number {
    const ds = dist / Math.max(0.05, groundRender.renderRange);
    const d = Math.max(0.0, Math.min(1.0, depthM / 10.0));
    const depthAmp = 0.35 + (1.0 - 0.35) * (d * d * (3.0 - 2.0 * d));
    const tShore = Math.max(0.0, Math.min(1.0, depthM / 3.0));
    const shoreAmp = 0.25 * (1.0 - tShore * tShore * (3.0 - 2.0 * tShore));
    const tDist = Math.max(0.0, Math.min(1.0, (ds - 120.0) / 1280.0));
    const distAmp = 1.65 + (0.10 - 1.65)
      * (tDist * tDist * (3.0 - 2.0 * tDist));
    const amp = (depthAmp + shoreAmp) * distAmp
      * Ground.waterTileWeight(u, v, camX, camY);
    const DEG = Math.PI / 180;
    const TAU = Math.PI * 2;
    const p1 = (u * Math.cos(11 * DEG) + v * Math.sin(11 * DEG))
      * (TAU / 48.0) + t * 2.0 + 5.0;
    const p2 = (u * Math.cos(23 * DEG) + v * Math.sin(23 * DEG))
      * (TAU / 72.0) + t * 3.0 + 7.0;
    const p3 = (u * Math.cos(35 * DEG) + v * Math.sin(35 * DEG))
      * (TAU / 108.0) + t * 5.0 + 11.0;
    const p4 = (u * Math.cos(47 * DEG) + v * Math.sin(47 * DEG))
      * (TAU / 156.0) + t * 7.0 + 13.0;
    return amp * (0.55 * Math.sin(p1) + 0.32 * Math.sin(p2)
      + 0.20 * Math.sin(p3) + 0.12 * Math.sin(p4));
  }

  private surfaceHeightAt(x: number, y: number, timeSeconds: number,
                          nearWeight: number, dist: number,
                          camX: number, camY: number): number {
    const base = this.land.heightAt(x, y, nearWeight);
    if (base > 0.001) {
      return base;
    }
    const water = this.land.smoothWeightsAt(x, y, nearWeight)[0];
    if (water <= 0.001) {
      return base;
    }
    const depthM = this.land.waterDepthAt(x, y, nearWeight) * 10.0;
    return base + Ground.waterMeshHeight(x, y, timeSeconds, depthM, dist,
      camX, camY) * water;
  }

  private static waterMeshAmp(depthM: number, dist: number): number {
    const ds = dist / Math.max(0.05, groundRender.renderRange);
    const d = Math.max(0.0, Math.min(1.0, depthM / 10.0));
    const depthAmp = 0.35 + (1.0 - 0.35) * (d * d * (3.0 - 2.0 * d));
    const tShore = Math.max(0.0, Math.min(1.0, depthM / 3.0));
    const shoreAmp = 0.25 * (1.0 - tShore * tShore * (3.0 - 2.0 * tShore));
    const tDist = Math.max(0.0, Math.min(1.0, (ds - 120.0) / 1280.0));
    const distAmp = 1.65 + (0.10 - 1.65)
      * (tDist * tDist * (3.0 - 2.0 * tDist));
    return (depthAmp + shoreAmp) * distAmp;
  }

  private static waterMeshSlope(u: number, v: number, t: number,
                                depthM: number, dist: number,
                                camX: number = 0,
                                camY: number = 0): [number, number] {
    const amp = Ground.waterMeshAmp(depthM, dist)
      * Ground.waterTileWeight(u, v, camX, camY);
    const DEG = Math.PI / 180;
    const TAU = Math.PI * 2;
    const d1x = Math.cos(11 * DEG), d1y = Math.sin(11 * DEG);
    const d2x = Math.cos(23 * DEG), d2y = Math.sin(23 * DEG);
    const d3x = Math.cos(35 * DEG), d3y = Math.sin(35 * DEG);
    const d4x = Math.cos(47 * DEG), d4y = Math.sin(47 * DEG);
    const k1 = TAU / 48.0, k2 = TAU / 72.0;
    const k3 = TAU / 108.0, k4 = TAU / 156.0;
    const p1 = (u * d1x + v * d1y) * k1 + t * 2.0 + 5.0;
    const p2 = (u * d2x + v * d2y) * k2 + t * 3.0 + 7.0;
    const p3 = (u * d3x + v * d3y) * k3 + t * 5.0 + 11.0;
    const p4 = (u * d4x + v * d4y) * k4 + t * 7.0 + 13.0;
    const c1 = 0.55 * k1 * Math.cos(p1);
    const c2 = 0.32 * k2 * Math.cos(p2);
    const c3 = 0.20 * k3 * Math.cos(p3);
    const c4 = 0.12 * k4 * Math.cos(p4);
    return [(d1x * c1 + d2x * c2 + d3x * c3 + d4x * c4) * amp,
            (d1y * c1 + d2y * c2 + d3y * c3 + d4y * c4) * amp];
  }

  private static waterEffectiveNormal(u: number, v: number, t: number,
                                      depthM: number, dist: number,
                                      footprint: number,
                                      camX: number = 0,
                                      camY: number = 0): RGB {
    const pn = Ground.waterNormal(u, v, t, depthM, dist, footprint);
    const g = Ground.waterMeshSlope(u, v, t, depthM, dist, camX, camY);
    const nx = pn[0] - g[0] * pn[2];
    const ny = pn[1] - g[1] * pn[2];
    const inv = 1.0 / Math.hypot(nx, ny, pn[2]);
    return [nx * inv, ny * inv, pn[2] * inv];
  }

  private static waterNormal(u: number, v: number, t: number,
                             depthM: number, dist: number,
                             footprint: number): RGB {
    // Exact six water wavelengths, angles and eye-distance ranges:
    // 50cm @50m 0deg, 70cm @70m 11deg, 110cm @110m 23deg,
    // 3m @300m 35deg, 5m @500m 47deg, 7m @700m 61deg.
    const DEG = Math.PI / 180;
    const TAU = Math.PI * 2;
    const d = Math.max(0.0, Math.min(1.0, depthM / 10.0));
    const dx1 = Math.cos(0 * DEG), dy1 = Math.sin(0 * DEG);
    const k1x = dx1 * (TAU / 0.5), k1y = dy1 * (TAU / 0.5);
    const dx2 = Math.cos(11 * DEG), dy2 = Math.sin(11 * DEG);
    const k2x = dx2 * (TAU / 0.7), k2y = dy2 * (TAU / 0.7);
    const dx3 = Math.cos(23 * DEG), dy3 = Math.sin(23 * DEG);
    const k3x = dx3 * (TAU / 1.1), k3y = dy3 * (TAU / 1.1);
    const dx4 = Math.cos(35 * DEG), dy4 = Math.sin(35 * DEG);
    const k4x = dx4 * (TAU / 3.0), k4y = dy4 * (TAU / 3.0);
    const dx5 = Math.cos(47 * DEG), dy5 = Math.sin(47 * DEG);
    const k5x = dx5 * (TAU / 5.0), k5y = dy5 * (TAU / 5.0);
    const dx6 = Math.cos(61 * DEG), dy6 = Math.sin(61 * DEG);
    const k6x = dx6 * (TAU / 7.0), k6y = dy6 * (TAU / 7.0);
    const c1 = Math.cos(u * k1x + v * k1y + t * 2 + 3);
    const c2 = Math.cos(u * k2x + v * k2y + t * 3 + 5);
    const c3 = Math.cos(u * k3x + v * k3y + t * 5 + 7);
    const c4 = Math.cos(u * k4x + v * k4y + t * 7 + 11);
    const c5 = Math.cos(u * k5x + v * k5y + t * 11 + 13);
    const c6 = Math.cos(u * k6x + v * k6y + t * 13 + 17);
    const h1 = Math.max(0.0, Math.min(1.0, (100.0 - dist) / 10.0))
      * Math.max(0.0, Math.min(1.0, 1.0 - d * 1.1 / 0.5))
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 0.5));
    const h2 = Math.max(0.0, Math.min(1.0, (140.0 - dist) / 14.0))
      * Math.max(0.0, Math.min(1.0, 1.0 - d * 1.1 / 0.7))
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 0.7));
    const h3 = Math.max(0.0, Math.min(1.0, (220.0 - dist) / 22.0))
      * Math.max(0.0, Math.min(1.0, 1.0 - d * 1.1 / 1.1))
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 1.1));
    const h4 = Math.max(0.0, Math.min(1.0, (600.0 - dist) / 60.0))
      * 1
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 3.0));
    const h5 = Math.max(0.0, Math.min(1.0, (1000.0 - dist) / 100.0))
      * 1
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 5.0));
    const h6 = Math.max(0.0, Math.min(1.0, (1400.0 - dist) / 140.0))
      * 1
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 7.0));
    const dx = dx1 * c1 * 19 * h1
      + dx2 * c2 * 17 * h2
      + dx3 * c3 * 13 * h3
      + dx4 * c4 * 11 * h4
      + dx5 * c5 * 7 * h5
      + dx6 * c6 * 5 * h6;
    const dy = dy1 * c1 * 19 * h1
      + dy2 * c2 * 17 * h2
      + dy3 * c3 * 13 * h3
      + dy4 * c4 * 11 * h4
      + dy5 * c5 * 7 * h5
      + dy6 * c6 * 5 * h6;
    const nx = -dx / 72;
    const ny = -dy / 72;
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
    const DEG = Math.PI / 180;
    const d = Math.max(0.0, Math.min(1.0, depthM / 10.0));
    const q1 = Ground.waterRot(u, v, 0 * DEG);
    const w1 = Ground.waterValue(q1[0] / 0.5 + 2 + t / 3,
      q1[1] / 0.5 + 3 + t / 5, 719);
    const q2 = Ground.waterRot(u, v, 11 * DEG);
    const w2 = Ground.waterValue(q2[0] / 0.7 + 3 + t / 5,
      q2[1] / 0.7 + 5 + t / 7, 727);
    const q3 = Ground.waterRot(u, v, 23 * DEG);
    const w3 = Ground.waterValue(q3[0] / 1.1 + 5 + t / 7,
      q3[1] / 1.1 + 7 + t / 11, 733);
    const q4 = Ground.waterRot(u, v, 35 * DEG);
    const w4 = Ground.waterValue(q4[0] / 3.0 + 7 + t / 11,
      q4[1] / 3.0 + 11 + t / 13, 739);
    const q5 = Ground.waterRot(u, v, 47 * DEG);
    const w5 = Ground.waterValue(q5[0] / 5.0 + 11 + t / 13,
      q5[1] / 5.0 + 13 + t / 17, 743);
    const q6 = Ground.waterRot(u, v, 61 * DEG);
    const w6 = Ground.waterValue(q6[0] / 7.0 + 13 + t / 17,
      q6[1] / 7.0 + 17 + t / 19, 751);
    const h1 = Math.max(0.0, Math.min(1.0, (100.0 - dist) / 10.0))
      * Math.max(0.0, Math.min(1.0, 1.0 - d * 1.1 / 0.5))
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 0.5));
    const h2 = Math.max(0.0, Math.min(1.0, (140.0 - dist) / 14.0))
      * Math.max(0.0, Math.min(1.0, 1.0 - d * 1.1 / 0.7))
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 0.7));
    const h3 = Math.max(0.0, Math.min(1.0, (220.0 - dist) / 22.0))
      * Math.max(0.0, Math.min(1.0, 1.0 - d * 1.1 / 1.1))
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 1.1));
    const h4 = Math.max(0.0, Math.min(1.0, (600.0 - dist) / 60.0))
      * 1
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 3.0));
    const h5 = Math.max(0.0, Math.min(1.0, (1000.0 - dist) / 100.0))
      * 1
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 5.0));
    const h6 = Math.max(0.0, Math.min(1.0, (1400.0 - dist) / 140.0))
      * 1
      * Math.max(0.0, Math.min(1.0, 1.0 - footprint * 2 / 7.0));
    const total = 19 * h1 + 17 * h2 + 13 * h3 + 11 * h4 + 7 * h5 + 5 * h6;
    const blend = (19 * h1 * w1
      + 17 * h2 * w2
      + 13 * h3 * w3
      + 11 * h4 * w4
      + 7 * h5 * w5
      + 5 * h6 * w6) / Math.max(total, 2);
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
         timeSeconds?: number, surfaceZ?: number): RGB {
    let colour = this.fieldTaps(u, v, stepXU, stepXV, stepYU, stepYV,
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
    const nearWeight = this.nearWeightAt(distance);
    const n = this.land.normalAt(u, v, nearWeight);
    const ndl = Math.max(0.0, n[0] * sun[0] + n[1] * sun[1]
                                + n[2] * sun[2]);
    const f = (SHADE_AMBIENT + SHADE_SUN * ndl) / flat;
    colour = [Math.min(255.0, colour[0] * f),
              Math.min(255.0, colour[1] * f),
              Math.min(255.0, colour[2] * f)];
    if (groundRender.sunShadows) {
      const shadowLevel = Ground.shadowLevelOf(eyeHeight);
      const low = Math.floor(shadowLevel);
      const high = Math.min(5, low + 1);
      const blend = shadowLevel - low;
      const shA = this.shadowVisibility(u, v, sun, low);
      const shB = this.shadowVisibility(u, v, sun, high);
      const sh = shA + (shB - shA) * blend;
      const sf = 0.38 + 0.62 * sh;
      colour = [colour[0] * sf, colour[1] * sf, colour[2] * sf];
    }
    // WATER: procedural wavy normal shading + sun specular + sky sheen
    const waterMix = Math.max(0, Math.min(1,
      this.land.smoothWeightsAt(u, v, nearWeight)[0]));
    const waterDetail = waterMix
      * Math.max(0, Math.min(1, (1400.0 - distance) / 140.0));
    if (waterMix > 0.001) {
      const waterDepthM = this.land.waterDepthAt(u, v, nearWeight) * 10.0;
      const footprint = Math.max(Math.hypot(stepXU, stepXV),
        Math.hypot(stepYU, stepYV));
      const wn = Ground.waterEffectiveNormal(u, v, timeSeconds ?? 0.0,
        waterDepthM, distance, footprint,
        camPos?.[0] ?? 0, camPos?.[1] ?? 0);
      const ndl = Math.max(0,
        wn[0] * sun[0] + wn[1] * sun[1] + wn[2] * sun[2]);
      const waterShade = 0.72 + 0.38 * ndl;
      const shade = 1.0 + (waterShade - 1.0) * waterDetail;
      colour = [colour[0] * shade, colour[1] * shade, colour[2] * shade];
      if (camPos !== undefined) {
        const gz = surfaceZ ?? this.land.heightAt(u, v, nearWeight);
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
    // Paved overlays: taxiways and aprons first, then the runway.
    const wU = Math.min(Math.hypot(stepXU, stepXV), RUNWAY_FILTER_MAX);
    const wV = Math.min(Math.hypot(stepYU, stepYV), RUNWAY_FILTER_MAX);
    const coverRect = (x0: number, x1: number, y0: number, y1: number): number =>
      Ground.coverage(u - wU / 2, u + wU / 2, x0, x1)
      * Ground.coverage(v - wV / 2, v + wV / 2, y0, y1);
    for (const taxiway of TAXIWAYS) {
      const covT = coverRect(taxiway.x0, taxiway.x1,
        taxiway.y0, taxiway.y1);
      if (covT > 0.0) {
        const tc = Ground.taxiwayShade(taxiway, u, v, distance);
        colour = [
          tc[0] + (colour[0] - tc[0]) * (1.0 - covT),
          tc[1] + (colour[1] - tc[1]) * (1.0 - covT),
          tc[2] + (colour[2] - tc[2]) * (1.0 - covT),
        ];
      }
    }
    for (const apron of APRONS) {
      const covA = coverRect(apron.x0, apron.x1, apron.y0, apron.y1);
      if (covA > 0.0) {
        const ac = Ground.apronShade(apron, u, v, distance);
        colour = [
          ac[0] + (colour[0] - ac[0]) * (1.0 - covA),
          ac[1] + (colour[1] - ac[1]) * (1.0 - covA),
          ac[2] + (colour[2] - ac[2]) * (1.0 - covA),
        ];
      }
    }
    const cov = coverRect(RUNWAY.near, RUNWAY.far, -RUNWAY.half, RUNWAY.half);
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

  /** Taxiway tarmac + yellow centreline/edge/hold-short markings. */
  private static taxiwayShade(taxiway: Taxiway, x: number, y: number,
                              distance: number): RGB {
    const patch = Math.floor((x + y) / 30.0) & 1;
    const base: RGB = patch === 0
      ? TARMAC_PALETTE[2]!.colour : TARMAC_PALETTE[1]!.colour;
    let colour: RGB = base;
    const centreX = (taxiway.x0 + taxiway.x1) * 0.5;
    const nearY = taxiway.x0 < 0.0 ? taxiway.y0 : taxiway.y1;
    const dy = Math.abs(y - nearY);
    if (Math.abs(x - centreX) <= 0.45) {
      colour = TAXI_YELLOW;
    } else if (Math.abs(x - (taxiway.x0 + 0.6)) <= 0.3
        || Math.abs(x - (taxiway.x1 - 0.6)) <= 0.3) {
      colour = TAXI_EDGE;
    } else if ((dy >= 8.0 && dy <= 9.2) || (dy >= 11.0 && dy <= 12.2)) {
      colour = TAXI_YELLOW;
    }
    const paint = distance <= MARK_FADE_NEAR ? 1.0
      : distance >= MARK_FADE_FAR ? 0.0
        : (MARK_FADE_FAR - distance) / (MARK_FADE_FAR - MARK_FADE_NEAR);
    return [
      base[0] + (colour[0] - base[0]) * paint,
      base[1] + (colour[1] - base[1]) * paint,
      base[2] + (colour[2] - base[2]) * paint,
    ];
  }

  /** Apron tarmac + yellow lead-in and stand/parking bay markings. */
  private static apronShade(apron: Apron, x: number, y: number,
                            distance: number): RGB {
    const patch = Math.floor((x + y) / 30.0) & 1;
    const base: RGB = patch === 0
      ? TARMAC_PALETTE[2]!.colour : TARMAC_PALETTE[1]!.colour;
    let colour: RGB = base;
    const junctionY = apron.y1 > 0.0 ? apron.y0 : apron.y1;
    const junctionX = apron.x0 < 0.0 ? -28.0 : 780.0;
    const width = apron.x1 - apron.x0;
    const inY = y >= apron.y0 + 10.0 && y <= apron.y1 - 10.0;
    const stand0 = apron.x0 + width * 0.25;
    const stand1 = apron.x0 + width * 0.75;
    const bay0 = apron.x0 + width * 0.375;
    const bay1 = apron.x0 + width * 0.625;
    if (Math.abs(x - junctionX) <= 0.45
        && Math.abs(y - junctionY) <= 25.0) {
      colour = TAXI_YELLOW;
    } else if (inY && (Math.abs(x - stand0) <= 0.3
        || Math.abs(x - stand1) <= 0.3)) {
      colour = APRON_WHITE;
    } else if (inY && (Math.abs(x - bay0) <= 0.25
        || Math.abs(x - bay1) <= 0.25)) {
      colour = TAXI_YELLOW;
    }
    const paint = distance <= MARK_FADE_NEAR ? 1.0
      : distance >= MARK_FADE_FAR ? 0.0
        : (MARK_FADE_FAR - distance) / (MARK_FADE_FAR - MARK_FADE_NEAR);
    return [
      base[0] + (colour[0] - base[0]) * paint,
      base[1] + (colour[1] - base[1]) * paint,
      base[2] + (colour[2] - base[2]) * paint,
    ];
  }

  /** The runway's texture at a ground point on the slab, with the paint
   *  faded by distance. */
  private runwayShade(x: number, y: number,
                      distance: number): RGB {
    const along = x - RUNWAY.near;
    const paint = distance <= MARK_FADE_NEAR ? 1.0
      : distance >= MARK_FADE_FAR ? 0.0
        : (MARK_FADE_FAR - distance) / (MARK_FADE_FAR - MARK_FADE_NEAR);
    // tarmac with alternating repair patches (110 m patches never alias)
    const patch = Math.floor(along / RUNWAY.patch) & 1;
    const base: RGB = patch === 0
      ? TARMAC_PALETTE[3]!.colour : TARMAC_PALETTE[1]!.colour;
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
