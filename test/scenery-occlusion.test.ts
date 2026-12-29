/**
 * T23 Issue 1 — depth-tested solid scenery, GPU/CPU flora exclusion parity
 * and feathered airport-light occlusion.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  GableGeometry,
} from "imperfect-graphics";
import {
  Biome, FIELD, Flora, LandUse, hash01, isOnPaved,
  type BoulderSpot, type TreeSpot,
} from "../src/app/land.js";
import { Ground } from "../src/app/ground.js";
import { structureInstancesOf } from "../src/app/solid-scene.js";
import { buildControlTowerFaces } from "../src/app/cockpit.js";
import {
  AIRPORT_FLOOD_POLES, AIRPORT_LIGHTS, airportLightLevel,
} from "../src/app/airport-lights.js";
import {
  occludedMaskOf, segmentBlockedByCollider, segmentTerrainOccluded,
  type SightVec3,
} from "../src/app/light-occlusion.js";
import {
  boxObstacle, cylinderObstacle, sphereObstacle,
} from "../src/physics/collision.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

const gable = new GableGeometry();
const structuresSource = source(
  "../../imperfect-graphics/src/kernels/structures.ts");
const rendererSource = source(
  "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
const worldRendererSource = source(
  "../../imperfect-graphics/src/renderer/world-renderer.ts");
const floraWgslSource = source(
  "../../imperfect-graphics/src/kernels/flora-instances.ts");
const wgslSource = source("../../imperfect-graphics/src/core/wgsl.ts");
const cockpitSource = source("../../src/app/cockpit.ts");

section("T23.1 GPU solid structures are depth-tested 3D geometry");
{
  check("gable roof geometry is a closed unit prism",
    gable.vertexCount === 18 && gable.indexCount === 24
    && gable.stride === 32);
  check("structure clump draws boxes and gables with depth test/write",
    structuresSource.includes("export interface StructureInstance")
    && structuresSource.includes("depthWriteEnabled: true")
    && structuresSource.includes('depthCompare: "less"')
    && structuresSource.includes("paneProject(out.world)")
    && structuresSource.includes("fn boxVs(")
    && structuresSource.includes("fn gableVs(")
    && structuresSource.includes("GableGeometry")
    && structuresSource.includes("b.z > 1.5")
    && structuresSource.includes("pass.drawIndexed(this.box.indexCount")
    && structuresSource.includes("pass.drawIndexed(this.gable.indexCount"));
  check("world renderer owns a depth-tested structure clump",
    rendererSource.includes("new StructureClump(")
    && rendererSource.includes("this.scene.addClump(this.structures)")
    && rendererSource.includes("this.structures.setInstances(")
    && rendererSource.includes("setStructures(instances:")
    && worldRendererSource.includes("setStructures("));
  check("GPU path no longer paints 2D solid scenery or 2D shadows",
    cockpitSource.includes("if (!gpuWorld) {\n    drawSolidObjects(ctx, cam, true);")
    && cockpitSource.includes("drawAirportLights(glowTarget, cam, !gpuWorld)")
    && cockpitSource.includes("drawAirportLights(ink, cam, false)")
    && !cockpitSource.includes("drawSolidObjects(solidTarget")
    && !cockpitSource.includes("drawSolidObjects(objectCtx ?? ink"));
  const cam = {
    px: 100, py: 0, pz: 10, fx: 1, fy: 0, fz: 0,
    ux: 0, uy: 0, uz: 1, rx: 0, ry: -1, rz: 0,
    f: 300, cx: 400, cy: 300, W: 800, H: 600,
  };
  const faces = buildControlTowerFaces(cam);
  check("tower faces carry world centroids and depth-sort far-to-near",
    faces.length > 30
    && faces.every((face) => face.world.length === 3
      && face.world.every((v) => Number.isFinite(v)))
    && faces.every((face, i) => i === 0
      || faces[i - 1]!.depth >= face.depth));
  check("CPU painter depth-sorts objects and house faces far-to-near",
    cockpitSource.includes("objects.sort((a, b) => b.depth - a.depth)")
    && cockpitSource.includes("faces.sort((a, b) => b.depth - a.depth)"));
  check("CPU fallback solid painter rejects terrain-occluded faces/objects",
    cockpitSource.includes("terrainOccludesPoint")
    && cockpitSource.includes("segmentTerrainOccluded(")
    && cockpitSource.includes("ground.intersectRay(ox, oy, oz, dx, dy, dz)")
    && cockpitSource.includes("!terrainOccludesPoint(cam, face.world[0]")
    && cockpitSource.includes("if (!baseVisible && !canopyVisible)")
    && cockpitSource.includes("terrainOccludesPoint(cam2, sx, sy, shz + 0.1)")
    && cockpitSource.includes("if (terrainOccludesPoint(cam, world[0]"));
}

section("T23.1 solid instance placement matches tower/houses/poles");
{
  const ground = new Ground();
  const flora = new Flora(ground.land);
  const night = structureInstancesOf(flora, ground, 0, 0, "night");
  const noon = structureInstancesOf(flora, ground, 0, 0, "noon");
  const hamletNight = structureInstancesOf(flora, ground, 2560, 2560,
    "night");
  const towerBase = night.find((it) => it.kind === 0
    && Math.abs(it.x - 260) < 1e-6 && Math.abs(it.y + 95) < 1e-6
    && Math.abs(it.w - 42) < 1e-6 && Math.abs(it.d - 17) < 1e-6);
  const gables = hamletNight.filter((it) => it.kind !== 0);
  const poles = night.filter((it) => it.kind === 0
    && Math.abs(it.w - 0.24) < 1e-6 && Math.abs(it.h - 9) < 1e-6);
  check("tower boxes and house ridge roofs are emitted",
    towerBase !== undefined
    && night.filter((it) => Math.abs(it.x - 260) < 30
      && Math.abs(it.y + 95) < 20).length > 20
    && gables.length > 0
    && gables.every((it) => it.kind === 1 || it.kind === 2)
    && gables.every((it) => it.h > 0 && it.w > 0 && it.d > 0));
  check("floodlight poles/lamp heads are solid geometry only when lit",
    poles.length === AIRPORT_FLOOD_POLES.length
    && airportLightLevel("night") > 0.001
    && airportLightLevel("noon") <= 0.001
    && night.length === noon.length + AIRPORT_FLOOD_POLES.length * 2);
  check("all structure instances are finite, positive and in RGB range",
    [...night, ...hamletNight].every((it) =>
      Number.isFinite(it.x) && Number.isFinite(it.y)
      && Number.isFinite(it.z) && it.w > 0 && it.d > 0 && it.h > 0
      && it.r >= 0 && it.r <= 1 && it.g >= 0 && it.g <= 1
      && it.b >= 0 && it.b <= 1));
  check("solid-scene source is deterministic and shared with collision shapes",
    source("../../src/app/solid-scene.ts").includes("CONTROL_TOWER_BOXES")
    && source("../../src/app/solid-scene.ts").includes("AIRPORT_FLOOD_POLES"));
}

section("T23.1 GPU flora exclusion mirrors CPU Flora.excluded()");
{
  const land = new LandUse();
  const flora = new Flora(land);
  const excluded = (x: number, y: number): boolean => {
    const fx = (x - FIELD.cx) / FIELD.rx;
    const fy = y / FIELD.ry;
    if (fx * fx + fy * fy < FIELD.rim) return true;
    if (isOnPaved(x, y)) return true;
    const [dx, dy] = land.roadDistances(x, y);
    return Math.abs(dx) < 13 || Math.abs(dy) < 13;
  };
  // A cell inside the carved ellipse but outside the stale old rectangle.
  const probeX = 1800, probeY = 0;
  const oldRuleExcluded = probeX > -360 && probeX < 1560
    && Math.abs(probeY) < 125;
  const trees: TreeSpot[] = [];
  flora.treesNear(probeX - 40, probeY - 40, probeX + 40, probeY + 40, trees);
  check("CPU excludes the whole airfield ellipse, not just the old rectangle",
    excluded(probeX, probeY) && !oldRuleExcluded
    && trees.every((t) => !excluded(t.x, t.y))
    && isOnPaved(-20, 150) && excluded(-20, 150));
  check("WGSL flora exclusion carries ellipse, paved surfaces and roads",
    wgslSource.includes("const FIELD_CX: f32 = 600.0;")
    && wgslSource.includes("const FIELD_RX: f32 = 1050.0;")
    && wgslSource.includes("const FIELD_RY: f32 = 420.0;")
    && wgslSource.includes("const FIELD_RIM: f32 = 4.0;")
    && floraWgslSource.includes("fn onPaved(p : vec2f) -> bool")
    && floraWgslSource.includes("p.x >= RUN_NEAR && p.x <= RUN_FAR")
    && floraWgslSource.includes("TAXI_T.x && p.x <= TAXI_T.y")
    && floraWgslSource.includes("TAXI_M.x && p.x <= TAXI_M.y")
    && floraWgslSource.includes("APRON_T.x && p.x <= APRON_T.y")
    && floraWgslSource.includes("APRON_M.x && p.x <= APRON_M.y")
    && floraWgslSource.includes("let fx = (x - FIELD_CX) / FIELD_RX;")
    && floraWgslSource.includes("if (fx * fx + fy * fy < FIELD_RIM)")
    && floraWgslSource.includes("if (onPaved(vec2f(x, y)))")
    && floraWgslSource.includes("abs(d.x) < 13.0 || abs(d.y) < 13.0")
    && !floraWgslSource.includes("x > -360.0 && x < 1560.0"));

  // Deterministic CPU mirror of the WGSL generator over a region spanning
  // the airfield rim, paved surfaces and a road crossing.
  const gpuMirror = (x0: number, y0: number, x1: number, y1: number):
      { trees: TreeSpot[]; boulders: BoulderSpot[] } => {
    const SP = 20.0;
    const density = [0.02, 0.008, 0, 0.85, 0, 0.015];
    const outTrees: TreeSpot[] = [];
    const outBoulders: BoulderSpot[] = [];
    for (let iy = Math.floor(y0 / SP); iy <= Math.floor(y1 / SP); iy++) {
      for (let ix = Math.floor(x0 / SP); ix <= Math.floor(x1 / SP); ix++) {
        const cx = (ix + 0.5) * SP;
        const cy = (iy + 0.5) * SP;
        const biome = land.biomeAt(cx, cy);
        if (biome === Biome.Rocky) {
          if (hash01(ix, iy, 41) >= 0.10) continue;
          const x = (ix + 0.15 + 0.7 * hash01(ix, iy, 42)) * SP;
          const y = (iy + 0.15 + 0.7 * hash01(ix, iy, 43)) * SP;
          if (x < x0 || x > x1 || y < y0 || y > y1 || excluded(x, y)
              || land.biomeAt(x, y) !== Biome.Rocky) continue;
          outBoulders.push({
            x, y, h: 1.0 + 2.2 * hash01(ix, iy, 45),
            r: 1.2 + 2.4 * hash01(ix, iy, 44),
            shade: hash01(ix, iy, 48),
            kind: hash01(ix, iy, 46), pad: hash01(ix, iy, 47),
          });
          continue;
        }
        const forest = biome === Biome.Forest;
        const tries = forest ? 3 : 1;
        for (let k = 0; k < tries; k++) {
          if (hash01(ix, iy, 1 + k * 16) >= density[biome]!) continue;
          const fx = 0.15 + 0.7 * hash01(ix, iy, 2 + k * 16);
          const fy = 0.15 + 0.7 * hash01(ix, iy, 3 + k * 16);
          const x = (ix + (forest ? (k + fx) / 3.0 : fx)) * SP;
          const y = (iy + fy) * SP;
          if (x < x0 || x > x1 || y < y0 || y > y1
              || excluded(x, y)) continue;
          if (land.biomeAt(x, y) === Biome.Water) continue;
          outTrees.push({
            x, y, h: 7.0 + 4.0 * hash01(ix, iy, 4 + k * 16),
            r: 3.0 + 1.5 * hash01(ix, iy, 5 + k * 16),
            conifer: hash01(ix, iy, 6 + k * 16) < 0.45,
            shade: hash01(ix, iy, 7 + k * 16),
          });
        }
      }
    }
    return { trees: outTrees, boulders: outBoulders };
  };
  const key = (p: { x: number; y: number; h: number }): string =>
    `${p.x.toFixed(6)}:${p.y.toFixed(6)}:${p.h.toFixed(6)}`;
  const compareRegion = (x0: number, y0: number, x1: number, y1: number):
      boolean => {
    const cpuTrees: TreeSpot[] = [];
    const cpuBoulders: BoulderSpot[] = [];
    flora.treesNear(x0, y0, x1, y1, cpuTrees);
    flora.bouldersNear(x0, y0, x1, y1, cpuBoulders);
    const mirror = gpuMirror(x0, y0, x1, y1);
    const cpuT = cpuTrees.map(key).sort();
    const gpuT = mirror.trees.map(key).sort();
    const cpuB = cpuBoulders.map(key).sort();
    const gpuB = mirror.boulders.map(key).sort();
    return cpuT.length === gpuT.length && cpuT.every((v, i) => v === gpuT[i])
      && cpuB.length === gpuB.length && cpuB.every((v, i) => v === gpuB[i]);
  };
  check("deterministic GPU/CPU flora placement parity (airfield + roads)",
    compareRegion(-500, -500, 1800, 500)
    && compareRegion(2300, -400, 2800, 400));
}

section("T23.1 airport light occlusion and feathered post-effects");
{
  const eye: SightVec3 = [0, 0, 10];
  const target: SightVec3 = [100, 0, 10];
  const none = occludedMaskOf(eye, target, 5, () => false);
  const all = occludedMaskOf(eye, target, 5, () => true);
  const half = occludedMaskOf(eye, target, 5,
    (_o, d) => d[1] > 0.005);
  const masks = [-0.03, -0.01, 0.0, 0.01, 0.03].map((threshold) =>
    occludedMaskOf(eye, target, 5, (_o, d) => d[1] > threshold));
  check("occlusion mask is 1 visible, 0 blocked and partial with feather",
    none === 1 && all === 0
    && half > 0.1 && half < 0.95
    && masks.every((m, i) => i === 0 || Math.abs(m - masks[i - 1]!) < 0.5)
    && masks.some((m) => m > 0.1 && m < 0.9));
  check("terrain segment occlusion compares hit distance with target range",
    !segmentTerrainOccluded(eye, target, () => null)
    && segmentTerrainOccluded(eye, target, () => 50)
    && !segmentTerrainOccluded(eye, target, () => 101)
    && segmentTerrainOccluded(eye, target, () => 99));
  const box = boxObstacle("b", "house", 50, 0, 0, 4, 4, 10);
  const sphere = sphereObstacle("s", "tree", 50, 0, 5, 3);
  const cylinder = cylinderObstacle("c", "tree", 50, 0, 0, 1, 10);
  const hit = (c: typeof box | typeof sphere | typeof cylinder,
               dx = 1, dy = 0, dz = 0): boolean => {
    const len = Math.hypot(dx, dy, dz) || 1;
    return segmentBlockedByCollider(0, 0, 5,
      dx / len, dy / len, dz / len, 100, c);
  };
  check("collider segment tests cover boxes, spheres and cylinders",
    hit(box) && !hit(box, 1, 0.2, 0)
    && hit(sphere) && !hit(sphere, 1, 0.2, 0)
    && hit(cylinder) && !hit(cylinder, 1, 0.2, 0));
  check("airport lights feather glows/pools through terrain + objects",
    cockpitSource.includes("occludedMaskFor(")
    && cockpitSource.includes("blockersAlongSight(")
    && cockpitSource.includes("airportSightBlocked(")
    && cockpitSource.includes("ground.intersectRay(origin[0], origin[1], origin[2]")
    && cockpitSource.includes("segmentBlockedByCollider(")
    && cockpitSource.includes("flora.treesNear(")
    && cockpitSource.includes("flora.bouldersNear(")
    && cockpitSource.includes("flora.housesNear(")
    && cockpitSource.includes("boxObstacle(`tower_")
    && cockpitSource.includes("function drawAirportLights(ctx: CanvasRenderingContext2D, cam: Camera,")
    && cockpitSource.includes("ctx.globalCompositeOperation = \"lighter\"")
    && cockpitSource.includes("0.24 * level * mask")
    && cockpitSource.includes("0.85 * level * mask")
    && cockpitSource.includes("0.65 * level * mask"));
  check("airport pole geometry is solid on GPU and source-over on CPU",
    structuresSource.includes("gableVs")
    && source("../../src/app/solid-scene.ts").includes("AIRPORT_FLOOD_POLES")
    && cockpitSource.includes("if (drawPoles) {")
    && cockpitSource.includes("ctx.globalCompositeOperation = \"source-over\"")
    && cockpitSource.includes("0.55 * level * mask")
    && AIRPORT_LIGHTS.length > 0);
}

section("T24 WGSL entry points and GPU validation fallback");
{
  const graphicsFiles = [
    "../../imperfect-graphics/src/kernels/structures.ts",
    "../../imperfect-graphics/src/kernels/flora-instances.ts",
    "../../imperfect-graphics/src/kernels/terrain-quads.ts",
    "../../imperfect-graphics/src/kernels/tile-index.ts",
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts",
    "../../imperfect-graphics/src/scene/sky-clump.ts",
    "../../imperfect-graphics/src/textures/texture.ts",
    "../../imperfect-graphics/src/bake/light-map-baker.ts",
  ];
  const missing: string[] = [];
  let checked = 0;
  for (const rel of graphicsFiles) {
    const text = source(rel);
    const names = new Set<string>();
    for (const match of text.matchAll(/entryPoint:\s*"([A-Za-z0-9_]+)"/g)) {
      names.add(match[1]!);
    }
    for (const match of text.matchAll(/pipelineOf\("([A-Za-z0-9_]+)"/g)) {
      names.add(match[1]!);
    }
    for (const name of names) {
      checked += 1;
      const stage = new RegExp(
        `@(vertex|fragment|compute)(?:\\s+@workgroup_size\\([^)]*\\))?` +
        `\\s+fn\\s+${name}\\s*\\(`).test(text);
      if (!stage) {
        missing.push(`${rel}:${name}`);
      }
    }
  }
  for (const rel of [
    "../../src/app/boot-brain.ts",
    "../../src/brain/gpu/wgsl.ts",
  ]) {
    const text = source(rel);
    for (const match of text.matchAll(
      /@(vertex|fragment|compute)(?:\s+@workgroup_size\([^)]*\))?\s+fn\s+([A-Za-z0-9_]+)/g)) {
      checked += 1;
      void match;
    }
  }
  check("@fragment is present on the structure solid fragment entry point",
    structuresSource.includes("@fragment\nfn solidFs(v : SolidVOut)"));
  check("all WGSL pipeline entry points carry a stage attribute",
    checked > 20 && missing.length === 0,
    missing.join(", "));
  check("renderer pipeline creation validates and falls back to CPU",
    rendererSource.includes("pushErrorScope!(\"validation\")")
    && rendererSource.includes("popErrorScope!()")
    && rendererSource.includes("WebGPU validation error; falling back to CPU")
    && rendererSource.includes("logRendererError(")
    && source("../../imperfect-graphics/src/types.ts")
      .includes("pushErrorScope?(filter:")
    && source("../../imperfect-graphics/src/types.ts")
      .includes("popErrorScope?(): Promise<"));
}

finish("scenery-occlusion.test");
