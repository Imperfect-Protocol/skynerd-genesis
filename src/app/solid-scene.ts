/**
 * The solid built world handed to the GPU structure clump: control-tower
 * boxes and glazing, hamlet house walls + ridge roofs, and airport
 * floodlight poles/lamp heads. All coordinates are world metres, matching
 * the CPU painter geometry in cockpit.ts and the collision boxes in
 * landscape-collision.ts.
 */
import type { StructureInstance } from "imperfect-graphics";
import type { Flora } from "./flora.js";
import type { Ground } from "./ground.js";
import type { HouseSpot } from "./land.js";
import {
  AIRPORT_FLOOD_POLES, airportLightLevel,
} from "./airport-lights.js";
import { groundRender } from "./ground-render.js";
import { CONTROL_TOWER_BOXES, CONTROL_TOWER_POSITION } from "./tower.js";

type RGB = readonly [number, number, number];

const TERMINAL_WALL: RGB = [176, 174, 164];
const TERMINAL_ROOF: RGB = [112, 118, 120];
const GLASS: RGB = [86, 124, 148];
const SHAFT_WALL: RGB = [124, 132, 136];
const SHAFT_GLASS: RGB = [66, 98, 118];
const CAB_BASE: RGB = [128, 138, 144];
const CAB_FRAME: RGB = [74, 88, 96];
const CAB_ROOF: RGB = [88, 100, 106];
const CAB_GLASS: RGB = [104, 158, 190];
const METAL: RGB = [146, 154, 160];
const BEACON: RGB = [208, 66, 54];
const HOUSE_WALL: RGB = [178, 170, 152];
const HOUSE_ROOF: RGB = [128, 86, 72];
const POLE: RGB = [150, 158, 166];
const LAMP: RGB = [255, 225, 170];

function solid(x: number, y: number, z: number, w: number, d: number,
               h: number, colour: RGB, kind: 0 | 1 | 2 = 0):
    StructureInstance {
  return {
    x, y, z, w, d, h, kind,
    r: colour[0] / 255, g: colour[1] / 255, b: colour[2] / 255,
  };
}

function terrainZ(ground: Ground, x: number, y: number,
                  px: number, py: number): number {
  const distance = Math.hypot(x - px, y - py);
  const nearWeight = groundRender.hexTerrain
    ? ground.land.nearWeightAtDistance(distance) : 0;
  return ground.heightAt(x, y, nearWeight);
}

function addWindowRows(out: StructureInstance[], x0: number, x1: number,
                       y0: number, y1: number, zLow: number, zHigh: number,
                       colour: RGB): void {
  const width = 2.6, gap = 1.8, step = width + gap;
  const rows: readonly { side: "y-" | "y+" | "x-" | "x+"; at: number;
    aMin: number; aMax: number }[] = [
    { side: "y-", at: y0, aMin: x0 + 1.8, aMax: x1 - 1.8 },
    { side: "y+", at: y1, aMin: x0 + 1.8, aMax: x1 - 1.8 },
    { side: "x-", at: x0, aMin: y0 + 1.8, aMax: y1 - 1.8 },
    { side: "x+", at: x1, aMin: y0 + 1.8, aMax: y1 - 1.8 },
  ];
  for (const row of rows) {
    const span = row.aMax - row.aMin;
    const count = Math.max(1, Math.floor((span - gap) / step));
    const total = count * width + (count - 1) * gap;
    const start = row.aMin + (span - total) / 2;
    for (let i = 0; i < count; i++) {
      const a = start + i * step + width * 0.5;
      const h = zHigh - zLow;
      const o = 0.06;
      if (row.side === "y-") {
        out.push(solid(a, row.at - o, zLow, width, 0.12, h, colour));
      } else if (row.side === "y+") {
        out.push(solid(a, row.at + o, zLow, width, 0.12, h, colour));
      } else if (row.side === "x-") {
        out.push(solid(row.at - o, a, zLow, 0.12, width, h, colour));
      } else {
        out.push(solid(row.at + o, a, zLow, 0.12, width, h, colour));
      }
    }
  }
}

function addTower(out: StructureInstance[], ground: Ground,
                  px: number, py: number): void {
  const terrainHeight = terrainZ(ground, CONTROL_TOWER_POSITION.x,
                                 CONTROL_TOWER_POSITION.y, px, py);
  const base = CONTROL_TOWER_BOXES.find((box) => box.id === "base")!;
  const bx0 = base.x - base.width / 2, bx1 = base.x + base.width / 2;
  const by0 = base.y - base.depth / 2, by1 = base.y + base.depth / 2;
  const bz0 = terrainHeight + base.baseZ;
  const bzTop = bz0 + base.height;
  const roofH = 0.55;
  const bzWallTop = bzTop - roofH;
  out.push(solid(base.x, base.y, bz0, base.width, base.depth,
    bzWallTop - bz0, TERMINAL_WALL));
  addWindowRows(out, bx0, bx1, by0, by1, bz0 + 2.15, bz0 + 5.15, GLASS);
  const bOv = 1.2;
  out.push(solid(base.x, base.y, bzWallTop,
    base.width + 2 * bOv, base.depth + 2 * bOv, roofH, TERMINAL_ROOF));

  const shaft = CONTROL_TOWER_BOXES.find((box) => box.id === "shaft")!;
  const sz0 = terrainHeight + shaft.baseZ, sz1 = sz0 + shaft.height;
  out.push(solid(shaft.x, shaft.y, sz0, shaft.width, shaft.depth,
    shaft.height, SHAFT_WALL));
  const sx0 = shaft.x - shaft.width / 2, sx1 = shaft.x + shaft.width / 2;
  const sy0 = shaft.y - shaft.depth / 2, sy1 = shaft.y + shaft.depth / 2;
  const slitLow = sz0 + 8.0, slitHigh = sz1 - 4.0;
  const slitH = slitHigh - slitLow;
  out.push(solid(shaft.x, sy0 - 0.06, slitLow, 1.1, 0.12, slitH, SHAFT_GLASS));
  out.push(solid(shaft.x, sy1 + 0.06, slitLow, 1.1, 0.12, slitH, SHAFT_GLASS));
  out.push(solid(sx0 - 0.06, shaft.y, slitLow, 0.12, 1.1, slitH, SHAFT_GLASS));
  out.push(solid(sx1 + 0.06, shaft.y, slitLow, 0.12, 1.1, slitH, SHAFT_GLASS));

  const cab = CONTROL_TOWER_BOXES.find((box) => box.id === "cab")!;
  const cx0 = cab.x - cab.width / 2, cx1 = cab.x + cab.width / 2;
  const cy0 = cab.y - cab.depth / 2, cy1 = cab.y + cab.depth / 2;
  const cz0 = terrainHeight + cab.baseZ, cz1 = cz0 + cab.height;
  const glassLow = cz0 + 0.9, glassHigh = cz1 - 0.65;
  out.push(solid(cab.x, cab.y, cz0, cab.width, cab.depth,
    glassLow - cz0, CAB_BASE));
  out.push(solid(cab.x, cab.y, glassLow, cab.width, cab.depth,
    glassHigh - glassLow, CAB_FRAME));
  const gH = glassHigh - glassLow;
  out.push(solid(cab.x, cy0 - 0.06, glassLow, cab.width - 0.4, 0.12,
    gH, CAB_GLASS));
  out.push(solid(cab.x, cy1 + 0.06, glassLow, cab.width - 0.4, 0.12,
    gH, CAB_GLASS));
  out.push(solid(cx0 - 0.06, cab.y, glassLow, 0.12, cab.depth - 0.4,
    gH, CAB_GLASS));
  out.push(solid(cx1 + 0.06, cab.y, glassLow, 0.12, cab.depth - 0.4,
    gH, CAB_GLASS));
  for (let i = 1; i < 4; i++) {
    const fx = cx0 + (cx1 - cx0) * (i / 4);
    const fy = cy0 + (cy1 - cy0) * (i / 4);
    out.push(solid(fx, cy0 - 0.09, glassLow, 0.22, 0.12, gH, CAB_FRAME));
    out.push(solid(fx, cy1 + 0.09, glassLow, 0.22, 0.12, gH, CAB_FRAME));
    out.push(solid(cx0 - 0.09, fy, glassLow, 0.12, 0.22, gH, CAB_FRAME));
    out.push(solid(cx1 + 0.09, fy, glassLow, 0.12, 0.22, gH, CAB_FRAME));
  }
  const cOv = 1.0;
  out.push(solid(cab.x, cab.y, glassHigh,
    cab.width + 2 * cOv, cab.depth + 2 * cOv, cz1 - glassHigh, CAB_ROOF));

  const mast = 0.36, mastH = 3.4;
  const mz0 = cz1, mz1 = mz0 + mastH;
  out.push(solid(cab.x, cab.y, mz0, mast, mast, mastH, METAL));
  out.push(solid(cab.x, cab.y, mz1, mast + 0.32, mast + 0.32, 0.5, BEACON));
}

function addHouses(out: StructureInstance[], flora: Flora, ground: Ground,
                   px: number, py: number): void {
  const houses: HouseSpot[] = [];
  flora.housesNear(px - 2000.0, py - 2000.0,
                   px + 2000.0, py + 2000.0, houses);
  for (const h of houses) {
    const baseZ = terrainZ(ground, h.x, h.y, px, py) - 0.25;
    const wallH = h.wallH + 0.25;
    out.push(solid(h.x, h.y, baseZ, h.w, h.d, wallH, HOUSE_WALL));
    out.push(solid(h.x, h.y, baseZ + wallH, h.w, h.d, h.roofH, HOUSE_ROOF,
      h.along === "x" ? 1 : 2));
  }
}

function addFloodPoles(out: StructureInstance[], ground: Ground,
                       tod: Parameters<typeof airportLightLevel>[0],
                       px: number, py: number): void {
  if (airportLightLevel(tod) <= 0.001) {
    return;
  }
  for (const pole of AIRPORT_FLOOD_POLES) {
    const baseZ = terrainZ(ground, pole.x, pole.y, px, py);
    out.push(solid(pole.x, pole.y, baseZ, 0.24, 0.24, pole.height, POLE));
    out.push(solid(pole.x, pole.y, baseZ + pole.height - 0.18,
      0.8, 0.45, 0.3, LAMP));
  }
}

/** Build one frame's GPU solid instances around the camera eye. */
export function structureInstancesOf(
    flora: Flora, ground: Ground, px: number, py: number,
    tod: Parameters<typeof airportLightLevel>[0]): StructureInstance[] {
  const out: StructureInstance[] = [];
  const towerDistance = Math.hypot(
    CONTROL_TOWER_POSITION.x - px, CONTROL_TOWER_POSITION.y - py);
  if (towerDistance <= 2400.0) {
    addTower(out, ground, px, py);
  }
  addHouses(out, flora, ground, px, py);
  addFloodPoles(out, ground, tod, px, py);
  return out;
}
