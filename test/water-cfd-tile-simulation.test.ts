/**
 * T45 close-range water simulation: static interaction field, lazy water
 * tile seeding/retention/discard/re-entry, deterministic fake-CFD updates,
 * and visual-only GPU wiring.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import { LandUse } from "../src/app/land.js";
import { SharedWaterMapRing } from "../src/app/water-ring.js";
import { SharedSnapshotRing } from "../src/app/shared-ring.js";
import {
  WaterTileSimulation, WATER_CELL_SIZE_M, WATER_MAP_MAX_CELLS,
  WATER_MAP_NORMAL_OFFSET_FLOATS, WATER_MAP_PAYLOAD_BYTES,
  WATER_MAP_PAYLOAD_FLOATS, WATER_MAP_RING_CAPACITY, WATER_MAX_TILES,
  WATER_TILE_CELLS, WATER_TILE_GRID, WATER_TILE_SIZE_M,
  type WaterTerrainData,
} from "imperfect-graphics/kernels/water-tiles";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

const land = new LandUse();
const terrainData: WaterTerrainData = {
  heights: land.heightsOf(),
  smooth: land.smoothWeightsOf(),
  depths: land.waterDepthsOf(),
  size: 512,
  texel: land.texel,
};

function findPoint(minWater: number, maxWater: number,
                   minDepth: number, maxDepth: number): [number, number] {
  for (let y = -4000; y <= 4000; y += 64) {
    for (let x = -4000; x <= 4000; x += 64) {
      const water = land.waterWeightAt(x, y);
      const depth = land.waterDepthAt(x, y);
      if (water >= minWater && water <= maxWater
          && depth >= minDepth && depth <= maxDepth) {
        return [x, y];
      }
    }
  }
  return [192, -4000];
}

const deepPoint = findPoint(0.9, 1.0, 0.5, 1.0);
const shallowPoint = findPoint(0.3, 0.8, 0.0, 0.25);

function tileOf(x: number, y: number): [number, number] {
  return [Math.floor(x / WATER_TILE_SIZE_M),
          Math.floor(y / WATER_TILE_SIZE_M)];
}

function zeroAllStates(sim: WaterTileSimulation): void {
  for (const tile of sim.activeTileCoords()) {
    const state = sim.activeStateAt(tile.tx, tile.ty);
    if (state !== null) state.fill(0);
  }
}

section("Static water interaction field: deterministic and immutable");
{
  const sim = new WaterTileSimulation(terrainData);
  const [tx, ty] = tileOf(deepPoint[0], deepPoint[1]);
  const field = sim.staticTileAt(tx, ty);
  const again = sim.staticTileAt(tx, ty);
  check("static field is cached immutably per tile",
    field !== null && field === again
    && sim.activeTileCount === 0);
  const simB = new WaterTileSimulation(terrainData);
  const fieldB = simB.staticTileAt(tx, ty);
  let deterministic = field !== null && fieldB !== null;
  if (deterministic && field !== null && fieldB !== null) {
    for (const key of [
      "waterMask", "pushX", "pushY", "normalX", "normalY", "contact",
      "damping", "shoal", "seedH", "seedVx", "seedVy", "impulse",
    ] as const) {
      const a = field[key];
      const b = fieldB[key];
      for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) {
          deterministic = false;
          break;
        }
      }
    }
  }
  check("static field is deterministic across simulations", deterministic);

  let finite = true;
  let hasWater = false;
  let validRanges = true;
  if (field !== null) {
    for (let i = 0; i < WATER_TILE_CELLS; i++) {
      const vals = [
        field.waterMask[i]!, field.pushX[i]!, field.pushY[i]!,
        field.normalX[i]!, field.normalY[i]!, field.contact[i]!,
        field.damping[i]!, field.shoal[i]!, field.seedH[i]!,
        field.seedVx[i]!, field.seedVy[i]!, field.impulse[i]!,
      ];
      for (const v of vals) {
        if (!Number.isFinite(v)) finite = false;
      }
      if (field.waterMask[i]! > 0.5) hasWater = true;
      if (field.contact[i]! < 0 || field.contact[i]! > 1
          || field.damping[i]! < 0.9 || field.damping[i]! > 1
          || field.shoal[i]! < 1 || field.shoal[i]! > 2.6
          || field.waterMask[i]! < 0 || field.waterMask[i]! > 1) {
        validRanges = false;
      }
    }
  }
  check("static field channels are finite and in range",
    finite && hasWater && validRanges);
  let seedFinite = field !== null;
  let seedNonZero = false;
  if (field !== null) {
    for (let i = 0; i < WATER_TILE_CELLS; i++) {
      const h = field.seedH[i]!;
      const vx = field.seedVx[i]!;
      const vy = field.seedVy[i]!;
      if (!Number.isFinite(h + vx + vy)) seedFinite = false;
      if (Math.abs(h) > 1e-6 || Math.abs(vx) > 1e-6
          || Math.abs(vy) > 1e-6) {
        seedNonZero = true;
      }
    }
  }
  check("initial procedural state (all frequencies) is finite and non-zero",
    seedFinite && seedNonZero);

  // Push vectors point toward deeper water (away from shallow bottom/shore).
  const [stx, sty] = tileOf(shallowPoint[0], shallowPoint[1]);
  let pushAligned = false;
  let contactCell: { tx: number; ty: number; i: number } | null = null;
  for (let ty2 = sty - 1; ty2 <= sty + 1 && !pushAligned; ty2++) {
    for (let tx2 = stx - 1; tx2 <= stx + 1 && !pushAligned; tx2++) {
      const f = sim.staticTileAt(tx2, ty2);
      if (f === null) continue;
      for (let i = 0; i < WATER_TILE_CELLS; i++) {
        if (f.waterMask[i]! <= 0.002) continue;
        if (contactCell === null && f.contact[i]! >= 0.5
            && Math.hypot(f.normalX[i]!, f.normalY[i]!) > 0.5) {
          contactCell = { tx: tx2, ty: ty2, i };
        }
        const px = f.pushX[i]!;
        const py = f.pushY[i]!;
        if (Math.hypot(px, py) < 0.02) continue;
        const cx = tx2 * WATER_TILE_SIZE_M
          + ((i % WATER_TILE_GRID) + 0.5) * WATER_CELL_SIZE_M;
        const cy = ty2 * WATER_TILE_SIZE_M
          + (Math.floor(i / WATER_TILE_GRID) + 0.5) * WATER_CELL_SIZE_M;
        const gx = land.waterDepthAt(cx + WATER_CELL_SIZE_M, cy)
          - land.waterDepthAt(cx - WATER_CELL_SIZE_M, cy);
        const gy = land.waterDepthAt(cx, cy + WATER_CELL_SIZE_M)
          - land.waterDepthAt(cx, cy - WATER_CELL_SIZE_M);
        if (px * gx + py * gy > 0.0001) {
          pushAligned = true;
          break;
        }
      }
    }
  }
  check("push-away field points toward deeper water and shore contact exists",
    pushAligned && contactCell !== null);
}

section("Lazy water tile cache: seeding, neighbour ring, discard, re-seed");
{
  const sim = new WaterTileSimulation(terrainData);
  const [camX, camY] = deepPoint;
  const [tx, ty] = tileOf(camX, camY);
  const t0 = 10.0;
  check("first update seeds active water tiles",
    sim.update(camX, camY, 0, t0) === true
    && sim.activeTileCount > 0
    && sim.hasActiveTile(tx, ty));
  const initial = sim.activeStateAt(tx, ty);
  const initialCopy = initial !== null ? Float32Array.from(initial) : null;
  check("active tile state is retained while active",
    initial !== null
    && sim.update(camX, camY, 0, t0) === false
    && sim.activeStateAt(tx, ty) === initial);

  // Neighbour ring: a tile adjacent to the camera tile is already seeded
  // while the camera is still over the current tile.
  const coords = sim.activeTileCoords();
  const hasNeighbour = coords.some((t) =>
    (Math.abs(t.tx - tx) === 1 && t.ty === ty)
    || (Math.abs(t.ty - ty) === 1 && t.tx === tx));
  let allWater = true;
  for (const t of coords) {
    const f = sim.staticTileAt(t.tx, t.ty);
    if (f === null) allWater = false;
  }
  check("neighbour-ring water tiles are seeded and only water allocates",
    hasNeighbour && allWater && sim.activeTileCount <= WATER_MAX_TILES);

  // Non-water location allocates nothing.
  const landSim = new WaterTileSimulation(terrainData);
  landSim.update(0, 0, 192, 0);
  check("non-water tiles allocate no state",
    landSim.activeTileCount === 0
    && landSim.staticTileAt(-10, -10) === null);

  // Step to mutate state, then leave the active region and re-enter.
  sim.step(1 / 30);
  let mutated = false;
  const stateAfterStep = sim.activeStateAt(tx, ty);
  if (initialCopy !== null && stateAfterStep !== null) {
    for (let i = 0; i < initialCopy.length; i++) {
      if (initialCopy[i] !== stateAfterStep[i]) {
        mutated = true;
        break;
      }
    }
  }
  check("fake CFD step mutates retained state", mutated);
  const awayX = camX + WATER_TILE_SIZE_M * 30;
  sim.update(awayX, camY, 0, t0);
  check("tile state is discarded when it leaves the neighbour ring",
    !sim.hasActiveTile(tx, ty));
  sim.update(camX, camY, 0, t0);
  const reseeded = sim.activeStateAt(tx, ty);
  const fresh = new WaterTileSimulation(terrainData);
  fresh.update(camX, camY, 0, t0);
  const freshState = fresh.activeStateAt(tx, ty);
  let reseedMatches = reseeded !== null && freshState !== null
    && reseeded !== initial && reseeded.length === freshState.length;
  if (reseedMatches && reseeded !== null && freshState !== null) {
    for (let i = 0; i < reseeded.length; i++) {
      if (reseeded[i] !== freshState[i]) {
        reseedMatches = false;
        break;
      }
    }
  }
  check("re-entry re-seeds fresh state from the immutable static field",
    reseedMatches);
}

section("Fake CFD update: deterministic, bounded, propagates and reflects");
{
  const simA = new WaterTileSimulation(terrainData);
  const simB = new WaterTileSimulation(terrainData);
  const [camX, camY] = deepPoint;
  let time = 20.0;
  simA.update(camX, camY, 192, time);
  simB.update(camX, camY, 192, time);
  for (let i = 0; i < 45; i++) {
    time += 1 / 30;
    simA.update(camX, camY, 192, time);
    simB.update(camX, camY, 192, time);
  }
  const packA = simA.pack();
  const packB = simB.pack();
  let deterministic = packA.cells.length === packB.cells.length;
  let finite = true;
  let bounded = true;
  let changed = false;
  const initialPack = (() => {
    const fresh = new WaterTileSimulation(terrainData);
    fresh.update(camX, camY, 192, 20.0);
    return fresh.pack();
  })();
  for (let i = 0; i < packA.cells.length; i++) {
    if (deterministic && packA.cells[i] !== packB.cells[i]) {
      deterministic = false;
    }
    if (i % 4 === 0) {
      const h = packA.cells[i]!;
      if (!Number.isFinite(h)) finite = false;
      if (Math.abs(h) > 9.01) bounded = false;
      if (initialPack.cells.length === packA.cells.length
          && initialPack.cells[i] !== h) {
        changed = true;
      }
    }
  }
  for (let i = 1; i < packA.cells.length; i += 4) {
    const vx = packA.cells[i]!;
    const vy = packA.cells[i + 1]!;
    if (!Number.isFinite(vx) || !Number.isFinite(vy)) finite = false;
    if (Math.abs(vx) > 18.01 || Math.abs(vy) > 18.01) bounded = false;
  }
  check("fake CFD is deterministic, bounded and evolves state",
    deterministic && finite && bounded && changed
    && packA.cells.length <= WATER_MAX_TILES * WATER_TILE_CELLS * 4);

  // Neighbour propagation: zero state, put one height bump, step, and the
  // adjacent cells gain velocity/height through the wave Laplacian.
  const [dtx, dty] = tileOf(camX, camY);
  const deepField = simA.staticTileAt(dtx, dty);
  let interiorCell = -1;
  if (deepField !== null) {
    for (let cy = 1; cy < WATER_TILE_GRID - 1 && interiorCell < 0; cy++) {
      for (let cx = 1; cx < WATER_TILE_GRID - 1; cx++) {
        let wet = true;
        for (let oy = -1; oy <= 1; oy++) {
          for (let ox = -1; ox <= 1; ox++) {
            const idx = (cy + oy) * WATER_TILE_GRID + (cx + ox);
            if (deepField.waterMask[idx]! <= 0.002) wet = false;
          }
        }
        if (wet) {
          interiorCell = cy * WATER_TILE_GRID + cx;
          break;
        }
      }
    }
  }
  zeroAllStates(simA);
  let propagated = false;
  if (interiorCell >= 0) {
    const state = simA.activeStateAt(dtx, dty);
    if (state !== null) {
      state[interiorCell * 4] = 1.0;
      simA.step(1 / 30);
      const cx = interiorCell % WATER_TILE_GRID;
      const cy = Math.floor(interiorCell / WATER_TILE_GRID);
      const neighbours = [
        cy * WATER_TILE_GRID + (cx - 1),
        cy * WATER_TILE_GRID + (cx + 1),
        (cy - 1) * WATER_TILE_GRID + cx,
        (cy + 1) * WATER_TILE_GRID + cx,
      ];
      propagated = neighbours.some((idx) =>
        Math.abs(state[idx * 4 + 1]!) > 1e-6
        || Math.abs(state[idx * 4 + 2]!) > 1e-6);
    }
  }
  check("height disturbance propagates to neighbouring water cells",
    propagated);

  // Contact reflection: a shore cell moving into the shore reflects.
  const [stx, sty] = tileOf(shallowPoint[0], shallowPoint[1]);
  let contact: { tx: number; ty: number; i: number; nx: number; ny: number } | null = null;
  for (let ty = sty - 1; ty <= sty + 1 && contact === null; ty++) {
    for (let tx = stx - 1; tx <= stx + 1 && contact === null; tx++) {
      const f = simA.staticTileAt(tx, ty);
      if (f === null) continue;
      for (let i = 0; i < WATER_TILE_CELLS; i++) {
        if (f.waterMask[i]! > 0.002 && f.contact[i]! >= 0.6
            && Math.hypot(f.normalX[i]!, f.normalY[i]!) > 0.5) {
          contact = { tx, ty, i, nx: f.normalX[i]!, ny: f.normalY[i]! };
          break;
        }
      }
    }
  }
  let reflected = false;
  if (contact !== null) {
    const simR = new WaterTileSimulation(terrainData);
    simR.update(contact.tx * WATER_TILE_SIZE_M + 1,
      contact.ty * WATER_TILE_SIZE_M + 1, 0, 0);
    zeroAllStates(simR);
    const state = simR.activeStateAt(contact.tx, contact.ty);
    if (state !== null) {
      const si = contact.i * 4;
      state[si + 1] = -contact.nx;
      state[si + 2] = -contact.ny;
      simR.step(1 / 30);
      const vnAfter = state[si + 1]! * contact.nx
        + state[si + 2]! * contact.ny;
      reflected = vnAfter > 0;
    }
  }
  check("incoming wave velocity reflects at shore/bottom contact",
    contact !== null && reflected);

  // Precomputed time-varying wave forcing keeps the surface animating
  // instead of damping to a static seed pattern.
  const animSim = new WaterTileSimulation(terrainData);
  animSim.update(camX, camY, 192, 0);
  for (let i = 0; i < 600; i++) animSim.step(1 / 30);
  const before = animSim.pack().cells.slice();
  for (let i = 0; i < 30; i++) animSim.step(1 / 30);
  const after = animSim.pack().cells;
  let animDiff = 0;
  let animCount = 0;
  for (let i = 0; i < after.length; i += 4) {
    if (before[i] !== 0 || after[i] !== 0) {
      animDiff += Math.abs(after[i]! - before[i]!);
      animCount += 1;
    }
  }
  const meanAnimDiff = animCount > 0 ? animDiff / animCount : 0;
  check("waves keep animating after settling (time-varying forcing)",
    meanAnimDiff > 0.05);
}

section("Water CFD Thread ring buffer and worker wiring");
{
  const ring = SharedWaterMapRing.create();
  const physicsRing = SharedSnapshotRing.create(4, 64);
  const sim = new WaterTileSimulation(terrainData);
  sim.update(deepPoint[0], deepPoint[1], 192, 0);
  const publishedSeq = ring.publishMap(1000, (payload) => {
    sim.packWaterMap(payload, 0);
  });
  const secondSeq = ring.publishMap(1100, (payload) => {
    sim.packWaterMap(payload, 0);
  });
  const read = ring.readNext();
  const read2 = ring.readNext();
  const grid = sim.activeGrid;
  const state = sim.activeStateAt(
    Math.floor(deepPoint[0] / WATER_TILE_SIZE_M),
    Math.floor(deepPoint[1] / WATER_TILE_SIZE_M));
  const firstCell = read.map[4];
  check("separate water ring publishes and reads height+normal maps sequentially",
    ring.sab !== physicsRing.sab
    && ring.sab.byteLength === 64 + WATER_MAP_RING_CAPACITY
      * (16 + WATER_MAP_PAYLOAD_BYTES)
    && read.found
    && read.seq === publishedSeq
    && read2.found && read2.seq === secondSeq
    && read.originX === grid.originX
    && read.originY === grid.originY
    && read.cols === grid.cols
    && read.rows === grid.rows
    && read.map.length === WATER_MAP_PAYLOAD_FLOATS
    && WATER_MAP_PAYLOAD_FLOATS
      === 4 + WATER_MAX_TILES * WATER_TILE_CELLS * 3
    && state !== null && firstCell !== undefined
    && (grid.cols === 0 || Number.isFinite(firstCell)));
  let hasNormal = false;
  let hasHeight = false;
  let normalValid = true;
  const activeCells = Math.max(0,
    Math.round(read.cols) * Math.round(read.rows) * WATER_TILE_CELLS);
  for (let i = 0; i < activeCells; i++) {
    const h = read.map[4 + i]!;
    const nb = WATER_MAP_NORMAL_OFFSET_FLOATS + i * 2;
    const nx = read.map[nb]!;
    const ny = read.map[nb + 1]!;
    if (!Number.isFinite(h + nx + ny)) normalValid = false;
    if (h !== 0) hasHeight = true;
    if (nx !== 0 || ny !== 0) hasNormal = true;
    if (nx * nx + ny * ny > 1.0001) normalValid = false;
  }
  check("Water CFD Worker produces both height and normal maps",
    hasHeight && hasNormal && normalValid
    && WATER_MAP_NORMAL_OFFSET_FLOATS === 4 + WATER_MAP_MAX_CELLS);
  const exhausted = ring.readNext();
  check("water ring has no next map once the published ones are consumed",
    !exhausted.found && exhausted.cols === 0
    && exhausted.map === read2.map
    && WATER_MAP_RING_CAPACITY >= 8);
  ring.publishPumpMs(2.75);
  check("water ring carries the last Water CFD pump duration",
    ring.pumpMs === 2.75);

  const workerSource = source("../../src/app/water-worker.ts");
  const clientSource = source("../../src/app/water-client.ts");
  const mainSource = source("../../src/app/main.ts");
  const rendererSource = source(
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
  const waterTilesSource = source(
    "../../imperfect-graphics/src/kernels/water-tiles.ts");
  check("dedicated Water CFD Thread worker runs the simulation off main",
    workerSource.includes("new WaterTileSimulation(data)")
    && workerSource.includes("new SharedWaterMapRing(message.waterSab)")
    && workerSource.includes("ring.publishMap(nowMs")
    && workerSource.includes("sim!.packWaterMap(payload, 0)")
    && workerSource.includes("setInterval(safePump, WATER_TICK_MS)")
    && workerSource.includes("WATER_STEP_SECONDS * 1000")
    && workerSource.includes("case \"camera\"")
    && !workerSource.includes("Physics")
    && waterTilesSource.includes("export const WATER_STEP_SECONDS = 0.02")
    && clientSource.includes("new Worker(new URL(\"./water-worker.js\"")
    && clientSource.includes("SharedWaterMapRing.create()")
    && clientSource.includes("this.worker.postMessage(command)")
    && clientSource.includes("this.ring.readNext()")
    && workerSource.includes("ring?.publishPumpMs")
    && clientSource.includes("get pumpMs(): number")
    && clientSource.includes("return this.ring.pumpMs"));
  check("main thread only picks/uploads the next ring map at low rate",
    mainSource.includes("new WaterClient(")
    && mainSource.includes("const WATER_MAP_PICK_MS = 20")
    && mainSource.includes("startTime - lastWaterMapPickMs >= WATER_MAP_PICK_MS")
    && mainSource.includes("waterCfd.setCamera(camX, camY,")
    && mainSource.includes("waterCfd.consume()")
    && mainSource.includes("waterCfd.fresh")
    && mainSource.includes("gpuWorld?.setWaterMap(waterMap)")
    && mainSource.includes("side.setWaterMap(waterMap)")
    && mainSource.includes("frameTiming.setWorkerTimings(")
    && mainSource.includes("state.physics?.physicsPumpMs ?? 0")
    && mainSource.includes("waterCfd?.pumpMs ?? 0")
    && !mainSource.includes("WaterTileSimulation"));
  check("water ring pop never blocks and reuses the last map when caught up",
    !clientSource.includes("Atomics.wait(")
    && !clientSource.includes("waitAsync(")
    && !source("../../src/app/water-ring.ts").includes("Atomics.wait(")
    && !source("../../src/app/water-ring.ts").includes("waitAsync(")
    && clientSource.includes("this.lastMap = result.map")
    && clientSource.includes("return this.lastMap")
    && clientSource.includes("get fresh(): boolean")
    && clientSource.includes("if (!result.found)")
    && source("../../src/app/water-ring.ts").includes("overwrites oldest")
    && !workerSource.includes("Atomics.wait(")
    && !workerSource.includes("waitAsync(")
    && WATER_MAP_RING_CAPACITY >= 8);

  const html = source("../../index.html");
  const erosionAt = html.indexOf('id="cbErosion"');
  const wavesAt = html.indexOf('id="cbWaves"');
  const peaksAt = html.indexOf('id="cbPeaks"');
  check("waves checkbox sits between erosion and peaks, checked by default",
    erosionAt >= 0 && wavesAt > erosionAt && peaksAt > wavesAt
    && html.includes('id="cbWaves" checked>waves'));
  check("waves checkbox starts/stops the Water CFD Worker and clears its map",
    mainSource.includes('document.getElementById("cbWaves")')
    && mainSource.includes("applyWavesEnabled(cbWaves.checked)")
    && mainSource.includes("waterCfd.setEnabled(wavesEnabled)")
    && mainSource.includes("gpuWorld?.clearWaterMap()")
    && clientSource.includes("setEnabled(enabled: boolean)")
    && clientSource.includes("start(): void")
    && clientSource.includes("stop(): void")
    && clientSource.includes("worker.terminate()")
    && clientSource.includes("if (!this.running)")
    && rendererSource.includes("clearWaterMap(): void")
    && rendererSource.includes("ZERO_WATER_HEADER"));
}

section("Close-range shader and renderer wiring is visual-only");
{
  const wgsl = source("../../imperfect-graphics/src/core/wgsl.ts");
  const renderer = source(
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
  const terrain = source(
    "../../imperfect-graphics/src/kernels/terrain-quads.ts");
  const ground = source("../../src/app/ground.ts");
  const landSource = source("../../src/app/land.ts");
  const physicsWater = source("../../src/physics/water.ts");
  const physicsWorker = source("../../src/app/physics-worker.ts");
  check("WGSL mixes procedural mid/high normal with worker low normal map",
    wgsl.includes("@binding(17) var<storage, read> waterTiles : array<f32>")
    && wgsl.includes("fn waterTileCellAt(gx : i32, gy : i32) -> vec3f")
    && wgsl.includes("const WATER_MAX_CELLS : u32 = 147456u;")
    && wgsl.includes("let height = waterTiles[4u + cell];")
    && wgsl.includes("let normalBase = 4u + WATER_MAX_CELLS + cell * 2u;")
    && wgsl.includes("fn waterTileSampleAt(p : vec2f) -> WaterTileSample")
    && wgsl.includes("let analytic = amp * (0.55 * sin(p1)")
    && wgsl.includes("let tileMix = waterTileWeight(p) * waterTileReady()")
    && wgsl.includes("return waterTileSampleAt(p).height * tileMix")
    && wgsl.includes("let n = waterTileSampleAt(p).normal")
    && wgsl.includes("return tileSlope * tileMix")
    && !wgsl.includes("waterHighNormal")
    && wgsl.includes("let pn = waterNormal(p, t, depthM, dist, footprint);")
    && wgsl.includes("fn waterEffectiveNormal(p: vec2f, t: f32, depthM: f32, dist: f32,")
    && wgsl.includes("return normalize(vec3f(pn.x - g.x * pn.z, pn.y - g.y * pn.z, pn.z))")
    && terrain.includes("let wn = waterEffectiveNormal(p.xy, frame.glare.w, waterDepthM, t,")
    && terrain.includes("return base + waterMeshHeight(p, frame.glare.w, depthM, dist) * water"));
  check("GPU renderer only uploads ring-buffer water maps",
    !renderer.includes("WaterTileSimulation")
    && renderer.includes("WATER_MAP_PAYLOAD_BYTES")
    && renderer.includes("setWaterMap(map: Float32Array)")
    && renderer.includes("this.gpu.queue.writeBuffer(this.waterTileBuffer.raw, 0, map)")
    && renderer.includes("binding: 17")
    && renderer.includes("{ binding: 17, resource: { buffer: this.waterTileBuffer.raw } }"));
  check("water simulation is visual-only (physics/collision untouched)",
    !landSource.includes("WaterTileSimulation")
    && !ground.includes("WaterTileSimulation")
    && !physicsWater.includes("WaterTileSimulation")
    && !physicsWater.includes("waterTiles")
    && !physicsWorker.includes("WaterTileSimulation")
    && !physicsWorker.includes("waterSab")
    && ground.includes("Ground.waterEffectiveNormal(u, v, timeSeconds ?? 0.0,")
    && ground.includes("Ground.waterTileWeight(u, v, camX, camY)"));
  check("active tile budget is capped to the near-field + neighbour ring",
    WATER_MAX_TILES === 48 * 48
    && WATER_TILE_GRID === 8
    && WATER_CELL_SIZE_M === 24
    && WATER_TILE_SIZE_M === 192);
}

finish("water-cfd-tile-simulation.test");
