/**
 * Flora — the deterministic landscape's plants, hamlet houses, and
 * clouds, placed from the shared land-use plan.
 */
import {
  MAX_FLORA_GRID_CELLS, MAX_FLORA_GRID_ROWS,
} from "../core/loop-limits.js";
import {
  Biome, FIELD, HAMLET, hash01, isOnPaved,
  type BoulderSpot, type CloudSpot, type HouseSpot, type LandUse,
  type TreeSpot,
} from "./land.js";
import {
  boulderLodLevel, floraSeed, grassLodLeaves, treeLodDepth,
} from "../../imperfect-graphics/src/index.js";

/** The landscape's plants, buildings and clouds, deterministic from
 *  the world. */
export class Flora {
  constructor(readonly land: LandUse) {}

  /** CPU parity mirrors of the GPU near-field flora seed and LOD laws. */
  static detailSeed(terrainWeight: number, x: number, y: number,
                    height: number, size: number): number {
    return floraSeed(terrainWeight, x, y, height, size);
  }

  static treeLodDepth(distanceM: number): number {
    return treeLodDepth(distanceM);
  }

  static grassLodLeaves(distanceM: number): number {
    return grassLodLeaves(distanceM);
  }

  static boulderLodLevel(distanceM: number): number {
    return boulderLodLevel(distanceM);
  }

  /** Tree density per biome: forest dense, grass and dry lone specimens,
   *  rock and water bare. */
  private static densityOf(biome: Biome): number {
    switch (biome) {
      case Biome.Forest: return 0.85;
      case Biome.Grass: return 0.02;
      case Biome.Dry: return 0.008;
      case Biome.Bog: return 0.015;
      default: return 0.0;
    }
  }

  /** Finite bounds + capped grid ranges shared by the near queries. */
  private static gridRange(x0: number, y0: number, x1: number, y1: number,
                           spacing: number, margin: number = 0): {
    ix0: number; iy0: number; cols: number; rows: number;
  } | null {
    if (!Number.isFinite(x0) || !Number.isFinite(y0)
        || !Number.isFinite(x1) || !Number.isFinite(y1)
        || x1 < x0 || y1 < y0) {
      return null;
    }
    const ix0 = Math.floor((x0 - margin) / spacing);
    const iy0 = Math.floor((y0 - margin) / spacing);
    const ix1 = Math.floor((x1 + margin) / spacing);
    const iy1 = Math.floor((y1 + margin) / spacing);
    const cols = Math.min(MAX_FLORA_GRID_ROWS, ix1 - ix0 + 1);
    const rows = Math.min(MAX_FLORA_GRID_ROWS, iy1 - iy0 + 1);
    if (cols <= 0 || rows <= 0) {
      return null;
    }
    return { ix0, iy0, cols, rows };
  }

  /** The trees whose trunk stands inside the query rectangle, appended
   *  to `out`. Dense in the forest, lone specimens elsewhere. */
  treesNear(x0: number, y0: number, x1: number, y1: number,
            out: TreeSpot[]): void {
    const SP = 20.0;                        // the planting grid, m
    const range = Flora.gridRange(x0, y0, x1, y1, SP);
    if (range === null) return;
    let cells = 0;
    for (let ry = 0; ry < range.rows; ry++) {
      const iy = range.iy0 + ry;
      for (let rx = 0; rx < range.cols; rx++) {
        if (cells >= MAX_FLORA_GRID_CELLS) return;
        cells += 1;
        const ix = range.ix0 + rx;
        const biome = this.land.biomeAt((ix + 0.5) * SP, (iy + 0.5) * SP);
        const forest = biome === Biome.Forest;
        const tries = forest ? 3 : 1;
        for (let k = 0; k < tries; k++) {
          if (hash01(ix, iy, 1 + k * 16) >= Flora.densityOf(biome)) {
            continue;
          }
          const fx = 0.15 + 0.7 * hash01(ix, iy, 2 + k * 16);
          const fy = 0.15 + 0.7 * hash01(ix, iy, 3 + k * 16);
          const x = (ix + (forest ? (k + fx) / 3.0 : fx)) * SP;
          const y = (iy + fy) * SP;
          if (x < x0 || x > x1 || y < y0 || y > y1 || this.excluded(x, y)) {
            continue;
          }
          if (this.land.biomeAt(x, y) === Biome.Water) {
            continue;                      // never a tree in the water
          }
          out.push({
            x, y,
            h: 7.0 + 4.0 * hash01(ix, iy, 4 + k * 16),
            r: 3.0 + 1.5 * hash01(ix, iy, 5 + k * 16),
            conifer: hash01(ix, iy, 6 + k * 16) < 0.45,
            shade: hash01(ix, iy, 7 + k * 16),
          });
        }
      }
    }
  }

  /** Boulders scattered on rocky terrain, appended to `out`. */
  bouldersNear(x0: number, y0: number, x1: number, y1: number,
               out: BoulderSpot[]): void {
    const SP = 20.0;
    const range = Flora.gridRange(x0, y0, x1, y1, SP);
    if (range === null) return;
    let cells = 0;
    for (let ry = 0; ry < range.rows; ry++) {
      const iy = range.iy0 + ry;
      for (let rx = 0; rx < range.cols; rx++) {
        if (cells >= MAX_FLORA_GRID_CELLS) return;
        cells += 1;
        const ix = range.ix0 + rx;
        const cx = (ix + 0.5) * SP;
        const cy = (iy + 0.5) * SP;
        if (this.land.biomeAt(cx, cy) !== Biome.Rocky) {
          continue;
        }
        if (hash01(ix, iy, 41) >= 0.10) {
          continue;
        }
        const x = (ix + 0.15 + 0.7 * hash01(ix, iy, 42)) * SP;
        const y = (iy + 0.15 + 0.7 * hash01(ix, iy, 43)) * SP;
        if (x < x0 || x > x1 || y < y0 || y > y1 || this.excluded(x, y)) {
          continue;
        }
        if (this.land.biomeAt(x, y) !== Biome.Rocky) {
          continue;
        }
        out.push({
          x, y,
          h: 1.0 + 2.2 * hash01(ix, iy, 45),
          r: 1.2 + 2.4 * hash01(ix, iy, 44),
          shade: hash01(ix, iy, 48),
          kind: hash01(ix, iy, 46),
          pad: hash01(ix, iy, 47),
        });
      }
    }
  }

  /** The hamlet houses whose centre stands inside the query rectangle,
   *  appended to `out`. One hamlet per road crossing. */
  housesNear(x0: number, y0: number, x1: number, y1: number,
             out: HouseSpot[]): void {
    const S = 4096.0;                      // the crossings' spacing, m
    const L = 2560.0;                     // the crossings' phase
    const range = Flora.gridRange(x0 - L, y0 - L, x1 - L, y1 - L, S, 120);
    if (range === null) return;
    let cells = 0;
    for (let rj = 0; rj < range.rows; rj++) {
      const j = range.iy0 + rj;
      for (let ri = 0; ri < range.cols; ri++) {
        if (cells >= MAX_FLORA_GRID_CELLS) return;
        cells += 1;
        const i = range.ix0 + ri;
        for (const [ox, oy, along] of HAMLET) {
          const x = L + i * S + ox;
          const y = L + j * S + oy;
          if (x < x0 || x > x1 || y < y0 || y > y1) {
            continue;
          }
          const hfx = (x - FIELD.cx) / FIELD.rx;
          const hfy = y / FIELD.ry;
          if (isOnPaved(x, y) || hfx * hfx + hfy * hfy < FIELD.rim) {
            continue;                      // no houses on paved/airfield
          }
          if (this.land.biomeAt(x, y) === Biome.Water) {
            continue;                      // no houses in the lakes
          }
          const hx = Math.round(x);
          const hy = Math.round(y);
          out.push({
            x, y, along,
            w: 7.0 + 3.0 * hash01(hx, hy, 11),
            d: 5.0 + 2.0 * hash01(hx, hy, 12),
            wallH: 2.6 + 0.8 * hash01(hx, hy, 13),
            roofH: 1.6 + 0.6 * hash01(hx, hy, 14),
          });
        }
      }
    }
  }

  /** The clouds whose cluster centre stands inside the query rectangle,
   *  appended to `out`: big soft masses on a 1 km lattice, drifting at
   *  1.5-2.6 km altitude — the same cloud over the same place, always. */
  cloudsNear(x0: number, y0: number, x1: number, y1: number,
             out: CloudSpot[]): void {
    const SP = 1024.0;                      // the cloud lattice, m
    const range = Flora.gridRange(x0, y0, x1, y1, SP);
    if (range === null) return;
    let cells = 0;
    for (let ry = 0; ry < range.rows; ry++) {
      const iy = range.iy0 + ry;
      for (let rx = 0; rx < range.cols; rx++) {
        if (cells >= MAX_FLORA_GRID_CELLS) return;
        cells += 1;
        const ix = range.ix0 + rx;
        if (hash01(ix, iy, 31) >= 0.30) {
          continue;                         // most lattice cells stay clear
        }
        const x = (ix + 0.2 + 0.6 * hash01(ix, iy, 32)) * SP;
        const y = (iy + 0.2 + 0.6 * hash01(ix, iy, 33)) * SP;
        if (x < x0 || x > x1 || y < y0 || y > y1) {
          continue;
        }
        out.push({
          x, y,
          alt: 1500.0 + 1100.0 * hash01(ix, iy, 34),
          r: 270.0 + 480.0 * hash01(ix, iy, 35),
          seedX: ix, seedY: iy,
        });
      }
    }
  }

  /** Nothing plants on the airfield, paved surfaces or the roads. */
  private excluded(x: number, y: number): boolean {
    const fx = (x - FIELD.cx) / FIELD.rx;
    const fy = y / FIELD.ry;
    if (fx * fx + fy * fy < FIELD.rim) {
      return true;             // the whole carved apron stays clear
    }
    if (isOnPaved(x, y)) {
      return true;
    }
    const [dx, dy] = this.land.roadDistances(x, y);
    return Math.abs(dx) < 13.0 || Math.abs(dy) < 13.0;
  }
}
