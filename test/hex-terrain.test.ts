/**
 * T43 — three-orientation hexagonal near-field terrain sampling.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  HEX_FAR_FADE_M, HEX_NEAR_RADIUS_M, LandUse, ROT_TEX,
} from "../src/app/land.js";
import { DEFAULT_FEATURES } from "imperfect-graphics";
import { FrameRecord } from "imperfect-graphics/core/kernel-queue";
import { Ground } from "../src/app/ground.js";
import { groundRender } from "../src/app/ground-render.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

section("T43 rotated terrain maps and CPU near-field sampling");
{
  const land = new LandUse();
  const baseH = land.heightsOf();
  const h60 = land.heights60Of();
  const h120 = land.heights120Of();
  const s60 = land.smoothWeights60Of();
  const s120 = land.smoothWeights120Of();
  check("rotated map sets are 768² and exist for smooth, bog, depth, height",
    HEX_NEAR_RADIUS_M === 960 && HEX_FAR_FADE_M === 1280
    && ROT_TEX === 768
    && h60.length === ROT_TEX * ROT_TEX && h120.length === ROT_TEX * ROT_TEX
    && land.bogs60Of().length === ROT_TEX * ROT_TEX
    && land.bogs120Of().length === ROT_TEX * ROT_TEX
    && land.waterDepths60Of().length === ROT_TEX * ROT_TEX
    && land.waterDepths120Of().length === ROT_TEX * ROT_TEX
    && s60.length === ROT_TEX * ROT_TEX * 4
    && s120.length === ROT_TEX * ROT_TEX * 4);
  let different = false;
  for (let i = 0; i < baseH.length; i++) {
    if (Math.abs(h60[i]! - baseH[i]!) > 0.01
        || Math.abs(h120[i]! - baseH[i]!) > 0.01) {
      different = true;
      break;
    }
  }
  check("rotated maps are generated from the same field at rotated texels",
    different
    && h60.every((v) => Number.isFinite(v))
    && h120.every((v) => Number.isFinite(v)));
  check("near/far weight is 1 near, 0 far and smooth across the band",
    land.nearWeightAtDistance(0) === 1
    && land.nearWeightAtDistance(HEX_NEAR_RADIUS_M) === 1
    && land.nearWeightAtDistance(HEX_FAR_FADE_M) === 0
    && land.nearWeightAtDistance(4000) === 0
    && land.nearWeightAtDistance(1120) > 0
    && land.nearWeightAtDistance(1120) < 1);

  let maxHeightDiff = 0;
  let maxWeightDiff = 0;
  let maxDepthDiff = 0;
  let maxBogDiff = 0;
  let sumsOk = true;
  let boundsOk = true;
  let periodicOk = true;
  const points: [number, number][] = [
    [-4096, -4096], [4096, -4096], [-4096, 4096], [4096, 4096],
    [4095, 4095], [-4095, 4095], [0, 0], [2048, 2048],
    [-2048, -2048], [4096, 0], [0, 4096], [-4096, 0], [0, -4096],
  ];
  for (let iy = -4096; iy <= 4096; iy += 512) {
    for (let ix = -4096; ix <= 4096; ix += 512) {
      points.push([ix, iy]);
    }
  }
  for (const [x, y] of points) {
    maxHeightDiff = Math.max(maxHeightDiff,
      Math.abs(land.heightAt(x, y, 1) - land.heightAt(x, y, 0)));
    const w0 = land.smoothWeightsAt(x, y, 0);
    const w1 = land.smoothWeightsAt(x, y, 1);
    for (let c = 0; c < 5; c++) {
      maxWeightDiff = Math.max(maxWeightDiff, Math.abs(w0[c]! - w1[c]!));
    }
    maxDepthDiff = Math.max(maxDepthDiff,
      Math.abs(land.waterDepthAt(x, y, 1) - land.waterDepthAt(x, y, 0)));
    maxBogDiff = Math.max(maxBogDiff,
      Math.abs(land.bogTextureAt(x, y, 1) - land.bogTextureAt(x, y, 0)));
    const px = x === 4096 ? -4096 : x;
    const py = y === 4096 ? -4096 : y;
    if (Math.abs(land.heightAt(x + 8192, y, 1)
          - land.heightAt(x, y, 1)) > 1e-4
        || Math.abs(land.heightAt(px, py, 1)
          - land.heightAt(px + 8192, py, 1)) > 1e-4) {
      periodicOk = false;
    }
    for (const n of [0, 0.5, 1]) {
      const w = land.smoothWeightsAt(x, y, n);
      const sum = w[0] + w[1] + w[2] + w[3] + w[4];
      if (sum < 0 || sum > 1 + 1e-9
          || w.some((v) => v < 0 || v > 1)) {
        sumsOk = false;
      }
      const depth = land.waterDepthAt(x, y, n);
      const bog = land.bogTextureAt(x, y, n);
      if (depth < 0 || depth > 1 || bog < 0 || bog > 1) {
        boundsOk = false;
      }
    }
  }
  check("near rotated sampling aligns with the base field everywhere",
    maxHeightDiff < 4.0 && maxWeightDiff < 0.35
    && maxDepthDiff < 0.05 && maxBogDiff < 0.2);
  check("rotated near sampling matches across period boundaries and normalises",
    periodicOk && sumsOk && boundsOk);
}

section("T43 GPU uploads, shader blending and CPU parity wiring");
{
  const wgsl = source("../../imperfect-graphics/src/core/wgsl.ts");
  const renderer = source(
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
  const land = source("../../src/app/land.ts");
  const ground = source("../../src/app/ground.ts");
  const main = source("../../src/app/main.ts");
  check("WGSL binds rotated maps and crossfades near to far",
    wgsl.includes("@group(0) @binding(8) var smooth60Tex")
    && wgsl.includes("@group(0) @binding(15) var height120Tex")
    && wgsl.includes("fn hexNearWeight(p : vec2f) -> f32")
    && wgsl.includes("fn hexSampleSmooth(p : vec2f) -> vec4f")
    && wgsl.includes("fn hexSampleBog(p : vec2f) -> f32")
    && wgsl.includes("fn hexSampleDepth(p : vec2f) -> f32")
    && wgsl.includes("fn heightSampleFrom(tex : texture_2d<f32>")
    && wgsl.includes("fn heightSampleRotatedFrom(tex : texture_2d<f32>")
    && wgsl.includes("fn hexWrapWorld(p : vec2f) -> vec2f")
    && wgsl.includes("ROT_TEX : i32 = 768")
    && wgsl.includes("ROT_PERIOD : f32 = 12288.0")
    && wgsl.includes("HEX_NEAR_RADIUS_M : f32 = 960.0")
    && wgsl.includes("HEX_FAR_FADE_M : f32 = 1280.0")
    && wgsl.includes("smoothstep(HEX_NEAR_RADIUS_M, HEX_FAR_FADE_M, d)"));
  check("renderer uploads and binds all rotated near-field textures",
    renderer.includes("smooth60: Uint8Array")
    && renderer.includes("heights120: Float32Array")
    && renderer.includes("this.upload(height60Texture, world.heights60, 768 * 4, 768, 768)")
    && renderer.includes("this.upload(smooth60Texture, world.smooth60, 768 * 4, 768, 768)")
    && renderer.includes("this.upload(bog120Texture, world.bogs120, 768, 768, 768)")
    && renderer.includes("this.upload(depth120Texture, world.depths120, 768, 768, 768)")
    && renderer.includes("binding: 8")
    && renderer.includes("binding: 15")
    && renderer.includes("smooth60Texture.createView()")
    && renderer.includes("height120Texture.createView()"));
  check("CPU land/ground/main mirror near-field blending",
    land.includes("smoothWeightsAt(x: number, y: number, nearWeight: number = 0)")
    && land.includes("heightAt(x: number, y: number, nearWeight: number = 0)")
    && land.includes("waterDepthAt(x: number, y: number, nearWeight: number = 0)")
    && land.includes("generateMap(Math.PI / 3, ROT_TEX")
    && land.includes("generateMap(2 * Math.PI / 3, ROT_TEX")
    && land.includes("sampleRotatedHeight")
    && land.includes("sampleRotatedSmooth")
    && ground.includes("nearWeightAtDistance(distance)")
    && ground.includes("smoothWeightsAt(u, v, nearWeight)")
    && ground.includes("waterDepthAt(u, v, nearWeight)")
    && main.includes("smooth60: world.smoothWeights60Of()")
    && main.includes("heights120: world.heights120Of()"));
}

section("T43 hex terrain feature toggle");
{
  const html = source("../../index.html");
  const main = source("../../src/app/main.ts");
  const wgsl = source("../../imperfect-graphics/src/core/wgsl.ts");
  const renderer = source(
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
  const shadowsAt = html.indexOf('id="cbSunShadows"');
  const hexAt = html.indexOf('id="cbHexTerrain"');
  const peaksAt = html.indexOf('id="cbPeaks"');
  check("toolbar hex checkbox sits between shadows and peaks",
    shadowsAt >= 0 && hexAt > shadowsAt && peaksAt > hexAt
    && html.includes('id="cbHexTerrain" checked>hex')
    && DEFAULT_FEATURES.hexTerrain === true);
  check("main wires cbHexTerrain to renderFeatures and groundRender",
    main.includes('["cbHexTerrain", "hexTerrain"]')
    && main.includes("groundRender.hexTerrain = el.checked")
    && groundRender.hexTerrain === true);
  const frame = new FrameRecord();
  frame.setHexTerrain(true);
  const enabled = frame.data[116];
  frame.setHexTerrain(false);
  const disabled = frame.data[116];
  check("FrameRecord is 480 bytes with a hex terrain setter",
    FrameRecord.BYTES === 480 && frame.data.length === 120
    && enabled === 1 && disabled === 0
    && wgsl.includes("if (frame.hexTerrain.x < 0.5)")
    && renderer.includes("this.record.setHexTerrain(this.features.hexTerrain)"));
  const ground = new Ground();
  const helper = (ground as unknown as {
    nearWeightAt(distance: number): number;
  }).nearWeightAt.bind(ground);
  groundRender.hexTerrain = true;
  const on = helper(100);
  groundRender.hexTerrain = false;
  const off = helper(100);
  groundRender.hexTerrain = true;
  check("CPU Ground near-weight helper disables hex blending when off",
    on === 1 && off === 0);
}

section("T43 procedural water relief mapping");
{
  const wgsl = source("../../imperfect-graphics/src/core/wgsl.ts");
  const terrain = source("../../imperfect-graphics/src/kernels/terrain-quads.ts");
  const ground = source("../../src/app/ground.ts");
  check("old procedural water normal/colour parameters are restored",
    wgsl.includes("let dx = dir1.x * w1.y * 19.0 * h1")
    && wgsl.includes("let blend = (19.0 * h1 * w1")
    && wgsl.includes("return normalize(vec3f(-dx / 72.0, -dy / 72.0, 1.0))")
    && !wgsl.includes("struct WaterRelief")
    && ground.includes("const dx = dx1 * c1 * 19 * h1")
    && ground.includes("const blend = (19 * h1 * w1")
    && ground.includes("const nx = -dx / 72;"));
  check("animated mesh swell contributes effective water normals",
    wgsl.includes("fn waterMeshHeight(p: vec2f, t: f32, depthM: f32, dist: f32) -> f32")
    && wgsl.includes("fn waterMeshSlope(p: vec2f, t: f32, depthM: f32, dist: f32) -> vec2f")
    && wgsl.includes("fn waterEffectiveNormal(p: vec2f, t: f32, depthM: f32, dist: f32,")
    && wgsl.includes("return normalize(vec3f(pn.x - g.x * pn.z, pn.y - g.y * pn.z, pn.z))")
    && terrain.includes("let wn = waterEffectiveNormal(p.xy, frame.glare.w, waterDepthM, t,")
    && ground.includes("private static waterMeshSlope(")
    && ground.includes("private static waterEffectiveNormal(")
    && ground.includes("Ground.waterEffectiveNormal(u, v, timeSeconds ?? 0.0,"));
  check("3D animated waves are limited to nearest tile and neighbours",
    wgsl.includes("fn waterTileWeight(p: vec2f) -> f32")
    && wgsl.includes("let limit = nearHalf + 192.0")
    && wgsl.includes("return 1.0 - smoothstep(nearHalf, limit, edge)")
    && wgsl.includes("let amp = waterMeshAmp(depthM, dist) * waterTileWeight(p)")
    && ground.includes("private static waterTileWeight(")
    && ground.includes("const limit = nearHalf + 192;")
    && ground.includes("Ground.waterTileWeight(u, v, camX, camY)"));
  check("shore foam keeps the previous procedural lace formula",
    terrain.includes("let foam = shoreGate")
    && !terrain.includes("relief.height * 2.0")
    && ground.includes("const foam = shoreGate")
    && !ground.includes("relief.height * 2.0"));
}

finish("hex-terrain.test");
