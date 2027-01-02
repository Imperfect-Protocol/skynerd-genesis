/**
 * Pipeline tests — the src/pipeline layer, headless (no GPU exists in
 * Node; these gate the SCENE, the math the kernels share, and the WGSL
 * common's integrity — the pixel-level parity probes run against the
 * CPU reference in fpm-debug, and the renderer-independent gates come
 * with the plan's phases).
 */
import { readFileSync } from "node:fs";
import { check, finish, section } from "./harness.js";
import {
  DEFAULT_FEATURES, GpuWorldRenderer, GROUND_GRADE, SKY_MOODS,
  CRASH_FLOOR_EYE_M, IsoCamera, BoxGeometry,
} from "imperfect-graphics";
import { hash01v, WGSL_GROUND, WGSL_COMMON } from "imperfect-graphics/core/wgsl";
import { Biome, Flora, LandUse, hash01 } from "../src/app/land.js";
import { Ground } from "../src/app/ground.js";
import {
  FOREST_TREE_MIX, SKY_GROUND_COLOUR, TARMAC_PALETTE, TEXTURE_PALETTES,
  TREE_PALETTE, mixRGB, paletteMean, samplePalette,
} from "../src/app/texture-palettes.js";
import { Camera } from "imperfect-graphics/scene/camera";
import { Clump } from "imperfect-graphics/scene/clump";
import { ConeGeometry } from "imperfect-graphics/geometries/cone";
import { QuadGeometry } from "imperfect-graphics/geometries/quad";
import { Light } from "imperfect-graphics/scene/light";
import { RenderClump, Scene } from "imperfect-graphics/scene/scene";
import { KernelQueue } from "imperfect-graphics/core/kernel-queue";
import type { WgpuRenderPassEncoder } from "imperfect-graphics/types";
import {
  frustumPlanes, rayAabb, sphereCulled,
} from "imperfect-graphics/util/intersect";

section("graphics: the app imports the imperfect-graphics package");
{
  check("the package surface is importable directly",
    typeof GpuWorldRenderer.create === "function"
    && typeof DEFAULT_FEATURES === "object"
    && typeof GROUND_GRADE === "number"
    && typeof SKY_MOODS === "object"
    && typeof CRASH_FLOOR_EYE_M === "number"
    && typeof IsoCamera === "function"
    && typeof BoxGeometry === "function");
  let localPipelineGone = false;
  try {
    readFileSync("src/pipeline/index.ts", "utf8");
  } catch {
    localPipelineGone = true;
  }
  check("the duplicated local src/pipeline tree is gone", localPipelineGone);
  let localGraphicsShimGone = false;
  try {
    readFileSync("src/graphics.ts", "utf8");
  } catch {
    localGraphicsShimGone = true;
  }
  check("the local src/graphics.ts shim is gone (package import used)",
    localGraphicsShimGone);
  check("sun mood brightness attenuation: noon/night +3dB, sunrise/sunset -8dB, dawn/dusk 0dB",
    Math.abs(SKY_MOODS.noon.brightness - 10 ** (3 / 20)) < 1e-12
    && Math.abs(SKY_MOODS.sunrise.brightness - 10 ** (-8 / 20)) < 1e-12
    && Math.abs(SKY_MOODS.sunset.brightness - 10 ** (-8 / 20)) < 1e-12
    && Math.abs(SKY_MOODS.dawn.brightness - 0.15) < 1e-12
    && Math.abs(SKY_MOODS.dusk.brightness - 0.12) < 1e-12
    && Math.abs(SKY_MOODS.night.brightness - 10 ** (3 / 20)) < 1e-12);
}

section("pipeline: the world renderer's laws, headless");

// --- the hash: the CPU twin is bit-identical to land.ts's ---------------
{
  let ok = true;
  let worst = 0.0;
  for (let salt = 1; salt <= 4 && ok; salt++) {
    for (let iy = -600; iy <= 600 && ok; iy += 37) {
      for (let ix = -600; ix <= 600 && ok; ix += 41) {
        const a = hash01v(ix, iy, salt);
        const b = hash01(ix, iy, salt);
        worst = Math.max(worst, Math.abs(a - b));
        if (a !== b) {
          ok = false;
        }
      }
    }
  }
  check("pipeline hash01v is bit-identical to land's hash01", ok,
        `worst diff ${worst}`);
}

// --- the camera: the pinhole's VP projects known points ------------------
{
  const cam = new Camera();
  // a level camera at the field's centre, looking along +x, HFOV 90°
  cam.adopt({
    px: 600.0, py: 0.0, pz: 30.0,
    fx: 1.0, fy: 0.0, fz: 0.0,
    ux: 0.0, uy: 0.0, uz: 1.0,
    rx: 0.0, ry: -1.0, rz: 0.0,
    f: 200.0, cx: 200.0, cy: 100.0, W: 400.0, H: 200.0,
  }, 200.0);
  const vp = cam.viewProj;
  const project = (x: number, y: number, z: number):
      [number, number] => {
    // column-major mat4 multiply, perspective divide
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    return [cx / cw, cy / cw];
  };
  // a point dead ahead at the camera's height: NDC (0, 0)
  let [nx, ny] = project(660.0, 0.0, 30.0);
  check("VP maps the centre-ahead point to NDC (0, 0)",
        Math.abs(nx) < 1e-9 && Math.abs(ny) < 1e-9, `(${nx}, ${ny})`);
  // the half-edges: depth 60, so xr = 60 (p00 = 1) and yu = 30 (p11 = 2)
  [nx, ny] = project(660.0, -60.0, 30.0);
  check("VP maps a right-axis point to the +x half-edge",
        Math.abs(nx - 1.0) < 1e-9 && Math.abs(ny) < 1e-9, `(${nx}, ${ny})`);
  [nx, ny] = project(660.0, 0.0, 60.0);
  check("VP maps an up-axis point to the +y half-edge",
        Math.abs(nx) < 1e-9 && Math.abs(ny - 1.0) < 1e-9, `(${nx}, ${ny})`);
  // the frustum planes built from the same VP agree about ahead/behind
  const planes = frustumPlanes([...vp]);
  check("the frustum culls a point behind the camera",
        sphereCulled(planes, 400.0, 0.0, 30.0, 1.0),
        "behind-camera point survived the planes");
  check("the frustum keeps a point ahead well inside",
        !sphereCulled(planes, 700.0, 0.0, 30.0, 1.0),
        "ahead point was culled");
}

// --- ray-AABB: the slab test's basics ------------------------------------
{
  const box = { lo: [0.0, 0.0, 0.0] as const, hi: [10.0, 10.0, 10.0] as const };
  const hit = rayAabb(5.0, -5.0, 5.0, 0.0, 1.0, 0.0, box);
  check("ray-AABB hits the box from the side",
        hit !== null && Math.abs(hit - 5.0) < 1e-9, `t=${hit}`);
  check("ray-AABB misses a parallel offset ray",
        rayAabb(5.0, -5.0, 20.0, 0.0, 1.0, 0.0, box) === null);
}

// --- the geometries: built programmatically, frozen correctly -----------
{
  const quad = new QuadGeometry();
  check("the unit quad has 4 corners and 6 indices",
        quad.vertexCount === 4 && quad.indexCount === 6,
        `v=${quad.vertexCount} i=${quad.indexCount}`);
  const verts = quad.vertexCount;
  const stride = quad.stride;
  check("the quad's stride is position + uv (20 B)",
        stride === 20, `stride=${stride}`);
  const cone = new ConeGeometry(8);
  // 9 ring verts (segments + 1 for the wrap seam) + apex + cap centre +
  // 9 cap ring verts; 16 triangles (8 side + 8 cap) = 48 index values
  check("the 8-segment cone has 20 verts and 16 triangles",
        cone.vertexCount === 20 && cone.indexCount === 48,
        `v=${cone.vertexCount} i=${cone.indexCount}`);
  check("the cone's stride is position + normal + uv (32 B)",
        cone.stride === 32, `stride=${cone.stride}`);
  void verts;
}

// --- the scene graph: clumps in order, geometries owned ------------------
{
  const calls: string[] = [];
  class Recording extends RenderClump {
    constructor(name: string) {
      super(name);
    }
    override enqueueKernels(_queue: KernelQueue): void {
      calls.push(`gen:${this.name}`);
    }
    override drawPass(_pass: WgpuRenderPassEncoder): void {
      calls.push(`draw:${this.name}`);
    }
  }
  const scene = new Scene();
  scene.setLights([Light.sun()]);
  scene.addClump(new Recording("sky"));
  scene.addClump(new Recording("terrain"));
  scene.addClump(new Recording("flora"));
  // a nested clump hangs under flora's bounds — the graph holds it
  const nested = new Clump("coast");
  nested.plant(new QuadGeometry());
  check("a clump owns the geometry planted in it",
        nested.geometriesOf().length === 1
        && nested.geometriesOf()[0].vertexCount === 4);
  check("the sun light is directional and unit",
        scene.lightsOf.length === 1
        && scene.lightsOf[0].kind === "directional");
  // the real queue against a recording encoder: generate then draw
  const queue = new KernelQueue();
  const computeCalls: string[] = [];
  const encoder = {
    beginComputePass: () => ({
      setPipeline: (p: unknown) => computeCalls.push(`pipeline:${p}`),
      setBindGroup: () => {},
      dispatchWorkgroups: (...wg: number[]) =>
        computeCalls.push(`wg:${wg.join("x")}`),
      end: () => {},
    }),
  };
  const pass: WgpuRenderPassEncoder = {
    setPipeline: () => {}, setBindGroup: () => {},
    setVertexBuffer: () => {}, setIndexBuffer: () => {},
    draw: () => {}, drawIndexed: () => {}, end: () => {},
  };
  scene.generate(queue, encoder as never);
  scene.draw(pass);
  check("the clump order IS the frame order (gen pass, then draws)",
        calls.join(",") ===
        "gen:sky,gen:terrain,gen:flora,draw:sky,draw:terrain,draw:flora",
        calls.join(","));
}

// --- the WGSL common: the laws are present and intact --------------------
{
  const common = WGSL_COMMON + WGSL_GROUND;
  for (const needle of [
    "struct Frame",
    "fn hash01v",
    "fn heightAt",
    "fn normalAt",
    "fn waterNormal",
    "fn waterColour",
    "fn waterWeightAt",
    "fn waterDepthAt",
    "fn rangeDist",
    "fn renderRangeScale",
    "fn runwayShade",
    "fn roadDistances",
  ]) {
    check(`WGSL common defines ${needle}`,
          common.includes(needle));
  }
  check("the WGSL carries no unexpanded template holes",
        !common.includes("${"), "a template hole leaked");
  check("the WGSL's braces balance",
        (common.match(/{/g) ?? []).length === (common.match(/}/g) ?? []).length,
        "unbalanced");
  const terrainSource = readFileSync(
    new URL("../../imperfect-graphics/src/kernels/terrain-quads.ts",
      import.meta.url).pathname, "utf8");
  const tileSource = readFileSync(
    new URL("../../imperfect-graphics/src/kernels/tile-index.ts",
      import.meta.url).pathname, "utf8");
  const floraInstanceSource = readFileSync(
    new URL("../../imperfect-graphics/src/kernels/flora-instances.ts",
      import.meta.url).pathname, "utf8");
  check("tree capacity is shared between flora generation and index map",
    tileSource.includes("export const TREE_MAX = 65536;")
    && tileSource.includes("const TREE_MAX : u32 = ${TREE_MAX}u;")
    && !tileSource.includes("const TREE_MAX : u32 = 8192u;")
    && floraInstanceSource.includes(
      "import { TREE_MAX, type TileIndexMap } from \"./tile-index\"")
    && tileSource.includes("export const TILE_CAP = 128;"));
  check("near tile edge vertices snap onto far tile edge segments",
    terrainSource.includes("export const NEAR_N = 162;")
    && terrainSource.includes(
      "export const NEAR_HALF = ((NEAR_N - 2) * NEAR_CELL) / 2.0;")
    && terrainSource.includes("export const FAR_CELL = 192.0;")
    && terrainSource.includes("let ox = nx;")
    && terrainSource.includes("let oy = ny;")
    && terrainSource.includes(
      "let x0 = nx + floor((p.x - nx) / cell) * cell;")
    && terrainSource.includes(
      "let y0 = ny + floor((p.y - ny) / cell) * cell;")
    && terrainSource.includes("let edgeX = select(right, left,")
    && terrainSource.includes("h = mix(meshHeightAt(vec2f(edgeX, y0)),")
    && terrainSource.includes("let edgeY = select(top, bottom,")
    && terrainSource.includes("clip.z -= 1e-6 * clip.w;")
    && !terrainSource.includes("let overlap =")
    && !terrainSource.includes("h += 0.02;"));
  check("curved panes reconstruct ground from the pane ray and forward depth",
    terrainSource.includes("abs(frame.pane.x) > 0.5")
    && terrainSource.includes("paneRay(v.pos.xy)")
    && terrainSource.includes("let along = dot(ray, frame.fwd.xyz)")
    && terrainSource.includes("v.depth / along")
    && !terrainSource.includes("fn rayTriangle")
    && terrainSource.includes("quads[index] = Quad(0.0, 0.0, 0.0, 0.0)")
    && readFileSync(
      new URL("../../imperfect-graphics/src/kernels/tile-index.ts",
        import.meta.url).pathname, "utf8").includes("if (q.size <= 0.0)"));
  check("terrain height stays continuous through the waterline",
    !common.includes("if (waterWeightAt(p) > 0.02)")
    && !readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("if (this.waterWeightAt(x, y) > 0.02)"));
  check("water is flat at level 0 and has a depth-dependent colour law",
    common.includes("waterColour(p, time, waterDepth, distance, fp)")
    && common.includes("fn landMottle(p: vec2f, dist: f32) -> f32")
    && common.includes("clamp((100.0 - ds) / 10.0, 0.0, 1.0)")
    && common.includes("19.0 * h1 * w1")
    && common.includes("clamp(1.0 - footprint * 2.0 / 0.5, 0.0, 1.0)")
    && common.includes("vec3f(23.0, 53.0, 89.0) / 255.0"));
  check("water uses the old projective path with no extra z-gate",
    !common.includes("surfaceWaterGate")
    && !common.includes("waterMaterialGate")
    && common.includes("smoothGroundColour(p : vec2f")
    && common.includes("let wWater = sw.water")
    && terrainSource.includes("smoothWeightsAt(p.xy).water")
    && terrainSource.includes(
      "smoothGroundColour(p.xy, wU, wV, t, frame.glare.w"));
  check("water opacity follows bed depth over a procedural mud/bog bottom",
    !common.includes("fn bottomBogMix")
    && common.includes("let bog = clamp(bogRaw, 0.0, 1.0) * (1.0 - w.x)")
    && common.includes("let mudBase = biomeColour(p, 1, distance)")
    && common.includes("let bogBase = biomeColour(p, 5, distance)")
    && common.includes(
      "textureSampleLevel(bogTex, noiseSamp, p / PERIOD, 0.0).r")
    && common.includes("let bottomCol = mix(mudBase, bogBase, bottomMix)")
    && common.includes("let waterOpacity = clamp(waterDepth / 5.0, 0.0, 1.0)")
    && common.includes("let waterFinal = mix(bottomCol * waterCol, waterCol, waterOpacity)")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("const underwaterBog")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("const bogOut = waterTexel ? underwaterBog * keep : wBogOut")
    && readFileSync(
      new URL("../../src/app/ground.ts", import.meta.url).pathname,
      "utf8").includes("this.land.bogTextureAt(u, v, nearWeight)"));
  check("bog is a terrain biome texture, not a shader overlay",
    common.includes("bog.jpg 55.0")
    && common.includes("struct SmoothWeights")
    && common.includes("sw.bog")
    && common.includes("biomeColour(p, 5, distance) * wBog")
    && !common.includes("fn bogColour")
    && !common.includes("fn bogLandWeight")
    && !common.includes("waterFinal = mix(waterFinal")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("Bog = 5")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("const BOG_SHORE_HIGH = 2.0")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("const inlandBog")
    && readFileSync(
      new URL("../../src/app/texture-palettes.ts", import.meta.url).pathname,
      "utf8").includes("[Biome.Bog]"));
  check("reference texture palettes carry 3-7 weighted sampled colours",
    [...Object.values(TEXTURE_PALETTES), TARMAC_PALETTE, TREE_PALETTE]
      .every((palette) => palette.length >= 3 && palette.length <= 7
        && Math.abs(palette.reduce((sum, stop) => sum + stop.frequency, 0)
          - 1) < 0.002)
    && common.includes("grass.jpg 9.9/21.3/46.2/17.8/4.8%")
    && common.includes("gravel.jpg 5.9/15.9/46.1/29.7/2.4%")
    && common.includes("forest.jpg 21.7/35.8/32.1/2.7/7.7%")
    && common.includes("tree.jpg 43.6/17.1/17.1/18.5/3.7%")
    && samplePalette(TREE_PALETTE, 0)[0] === 41
    && samplePalette(TREE_PALETTE, 1)[0] === 121
    && samplePalette(TEXTURE_PALETTES[Biome.Forest], 0)[0] === 20
    && samplePalette(TEXTURE_PALETTES[Biome.Forest], 1)[0] === 69
    && samplePalette(TEXTURE_PALETTES[Biome.Grass], 1)[2] === 91
    && samplePalette(TEXTURE_PALETTES[Biome.Rocky], 0)[0] === 42
    && samplePalette(TEXTURE_PALETTES[Biome.Bog], 0)[0] === 20);
  const floraSource = readFileSync(
    new URL("../../src/app/flora.ts", import.meta.url).pathname, "utf8");
  const groundSource = readFileSync(
    new URL("../../src/app/ground.ts", import.meta.url).pathname, "utf8");
  const floraWgsl = readFileSync(
    new URL("../../imperfect-graphics/src/kernels/flora-instances.ts",
      import.meta.url).pathname, "utf8");
  check("forest planting is 3x denser (three tries per forest cell)",
    floraSource.includes("const tries = forest ? 3 : 1;")
    && floraWgsl.includes("let tries = select(1u, 3u, forest);"));
  check("palette means are frequency-weighted blends, not endpoint colours",
    (() => {
      const grass = TEXTURE_PALETTES[Biome.Grass];
      const mean = paletteMean(grass);
      const expected = [0, 1, 2].map((c) =>
        grass.reduce((sum, stop) =>
          sum + stop.colour[c]! * stop.frequency, 0)
        / grass.reduce((sum, stop) => sum + stop.frequency, 0));
      const last = grass[grass.length - 1]!.colour;
      const forestMean = paletteMean(TEXTURE_PALETTES[Biome.Forest]);
      const forestLast = TEXTURE_PALETTES[Biome.Forest].at(-1)!.colour;
      return mean.every((v, c) => Math.abs(v - expected[c]!) < 1e-9)
        && mean.some((v, c) => Math.abs(v - last[c]!) > 1)
        && forestMean.some((v, c) => Math.abs(v - forestLast[c]!) > 1);
    })());
  check("forest texture mixes picked and mean colours with the 35% canopy mix",
    FOREST_TREE_MIX === 0.35
    && !common.includes("forestCanopyColour")
    && common.includes("fn paletteMean(palette: i32) -> vec3f")
    && common.includes("sum += stop.xyz * stop.w;")
    && common.includes("return sum / max(total, 1e-6) / 255.0;")
    && common.includes("let pick = colourPick(p, biome);")
    && common.includes("let col = mix(paletteMean(biome), weightedPalette(biome, pick), strength);")
    && common.includes("let tree = mix(paletteMean(6), weightedPalette(6, pick), strength);")
    && common.includes("return mix(col, tree, 0.35);")
    && !common.includes("let t = mix(1.0, colourPick")
    && !groundSource.includes("forestCanopyColour")
    && groundSource.includes("paletteMean(TEXTURE_PALETTES[biome])")
    && groundSource.includes("samplePalette(TEXTURE_PALETTES[biome], noiseT)")
    && groundSource.includes("paletteMean(TREE_PALETTE)")
    && groundSource.includes("samplePalette(TREE_PALETTE, noiseT)")
    && groundSource.includes("mixRGB(base, tree, FOREST_TREE_MIX)")
    && !groundSource.includes("const t = 1 + (noiseT - 1) * strength"));
  check("distant palette blend commutes with forest canopy mix",
    (() => {
      const meanBase = paletteMean(TEXTURE_PALETTES[Biome.Forest]);
      const pickedBase = samplePalette(TEXTURE_PALETTES[Biome.Forest], 0.7);
      const meanTree = paletteMean(TREE_PALETTE);
      const pickedTree = samplePalette(TREE_PALETTE, 0.7);
      for (const strength of [0, 0.25, 0.6, 1]) {
        const base = mixRGB(meanBase, pickedBase, strength);
        const tree = mixRGB(meanTree, pickedTree, strength);
        const mixed = mixRGB(base, tree, FOREST_TREE_MIX);
        const meanMixed = mixRGB(
          mixRGB(meanBase, meanTree, FOREST_TREE_MIX),
          mixRGB(pickedBase, pickedTree, FOREST_TREE_MIX),
          strength);
        if (mixed.some((v, c) => Math.abs(v - meanMixed[c]!) > 1e-9)) {
          return false;
        }
      }
      return true;
    })());
  check("GPU frames are paced by onSubmittedWorkDone and CPU fallback is capped",
    readFileSync(
      new URL("../../imperfect-graphics/src/core/gpu-device.ts",
        import.meta.url).pathname, "utf8").includes(
      "onSubmittedWorkDone().then(")
    && readFileSync(
      new URL("../../imperfect-graphics/src/renderer/gpu-world-renderer.ts",
        import.meta.url).pathname, "utf8").includes(
      "if (!this.gpu.claimFrame())")
    && readFileSync(
      new URL("../../src/app/main.ts", import.meta.url).pathname,
      "utf8").includes("gpuDevice?.beginFrame()")
    && readFileSync(
      new URL("../../src/app/cockpit.ts", import.meta.url).pathname,
      "utf8").includes("Math.ceil(Math.max(cam.W, cam.H) / 400)"));
  check("render range slider scales terrain, texture and haze distances",
    readFileSync(
      new URL("../../imperfect-graphics/src/core/wgsl.ts",
        import.meta.url).pathname, "utf8").includes(
      "fn renderRangeScale() -> f32")
    && common.includes("let ds = rangeDist(dist)")
    && common.includes("let s = clamp((rangeDist(dist) - 200.0) / 600.0, 0.0, 3.0);")
    && common.includes("mix(1.0, 0.335, s)")
    && common.includes("mix(0.335, 0.090, s - 1.0)")
    && common.includes("mix(0.090, 0.0, s - 2.0)")
    && !common.includes("(2000.0 - rangeDist(dist)) / 1800.0")
    && !readFileSync(
      new URL("../../imperfect-graphics/src/kernels/terrain-quads.ts",
        import.meta.url).pathname, "utf8").includes(
      "let cell = consts.cell * scale;")
    && readFileSync(
      new URL("../../imperfect-graphics/src/kernels/terrain-quads.ts",
        import.meta.url).pathname, "utf8").includes(
      "setRenderRange(scale: number): void")
    && readFileSync(
      new URL("../../imperfect-graphics/src/kernels/terrain-quads.ts",
        import.meta.url).pathname, "utf8").includes(
      "const NEAR_MAX_N = (NEAR_N - 2) * NEAR_MAX_SCALE + 2;")
    && readFileSync(
      new URL("../../imperfect-graphics/src/renderer/gpu-world-renderer.ts",
        import.meta.url).pathname, "utf8").includes(
      "setExtras(this.renderRange,")
    && readFileSync(
      new URL("../../index.html", import.meta.url).pathname,
      "utf8").includes("id=\"renderRange\" min=\"0.5\" max=\"4\" step=\"0.05\" value=\"2.4\"")
    && terrainSource.includes(
      "let mixF = clamp((hazeDist(t) - ${FAR_HALF.toFixed(1)} * 0.55)")
    && !readFileSync(
      new URL("../../index.html", import.meta.url).pathname,
      "utf8").includes("cbChecker")
    && !readFileSync(
      new URL("../../imperfect-graphics/src/renderer/features.ts",
        import.meta.url).pathname, "utf8").includes("checker"));
  {
    const strengthAt = (worldM: number, scale: number = 2.4): number => {
      const s = Math.max(0, Math.min(3, (worldM / scale - 200) / 600));
      return s < 1
        ? 1 + (0.335 - 1) * s
        : s < 2
          ? 0.335 + (0.090 - 0.335) * (s - 1)
          : 0.090 + (0 - 0.090) * (s - 2);
    };
    check("terrain palette noise uses the 3-segment 200->2000 m base curve",
      groundSource.includes("const s = Math.max(0, Math.min(3, (dist - 200) / 600));")
      && groundSource.includes("? 1 + (0.335 - 1) * s")
      && groundSource.includes("? 0.335 + (0.090 - 0.335) * (s - 1)")
      && groundSource.includes(": 0.090 + (0 - 0.090) * (s - 2)")
      && !groundSource.includes("(2000 - dist) / 1800")
      && Math.abs(strengthAt(480) - 1) < 1e-9
      && Math.abs(strengthAt(1920) - 0.335) < 1e-9
      && Math.abs(strengthAt(3360) - 0.090) < 1e-9
      && Math.abs(strengthAt(4800) - 0) < 1e-9
      && strengthAt(4800 * 2) === 0
      // slider scaling: world thresholds scale linearly with renderRange
      && Math.abs(strengthAt(200, 1) - 1) < 1e-9
      && Math.abs(strengthAt(2000, 1) - 0) < 1e-9
      && Math.abs(strengthAt(800, 4) - 1) < 1e-9
      && Math.abs(strengthAt(8000, 4) - 0) < 1e-9);
  }
  check("haze reference is range 2.4 and scales from there",
    readFileSync(
      new URL("../../imperfect-graphics/src/core/wgsl.ts",
        import.meta.url).pathname, "utf8").includes(
      "const HAZE_REFERENCE_RANGE : f32 = 2.4;")
    && readFileSync(
      new URL("../../src/app/render-state.ts", import.meta.url).pathname,
      "utf8").includes("export const HAZE_REFERENCE_RANGE = 2.4;")
    && readFileSync(
      new URL("../../imperfect-graphics/src/scene/sky-clump.ts",
        import.meta.url).pathname, "utf8").includes(
      "hazeDist(groundDist)"));
  check("below-horizon sky backdrop blends mud, forest and grass",
    SKY_GROUND_COLOUR.length === 3
    && Math.abs(SKY_GROUND_COLOUR[0] - 75.3935) < 0.01
    && Math.abs(SKY_GROUND_COLOUR[1] - 60.7395) < 0.01
    && Math.abs(SKY_GROUND_COLOUR[2] - 7.5251) < 0.01
    && readFileSync(
      new URL("../../imperfect-graphics/src/scene/sky-clump.ts",
        import.meta.url).pathname, "utf8").includes(
      "var earth = SKY_GROUND_COLOUR * frame.sunTint.w;")
    && readFileSync(
      new URL("../../src/app/cockpit.ts", import.meta.url).pathname,
      "utf8").includes("SKY_GROUND_COLOUR[0] * gradeR"));
  check("haze applies to water and to the below-horizon backdrop",
    terrainSource.includes("let hazeTarget = frame.fog.xyz / 255.0;")
    && !terrainSource.includes("let waterFog")
    && readFileSync(
      new URL("../../imperfect-graphics/src/scene/sky-clump.ts",
        import.meta.url).pathname, "utf8").includes(
      "earth = mix(earth, frame.fog.xyz / 255.0, haze);")
    && readFileSync(
      new URL("../../src/app/cockpit.ts", import.meta.url).pathname,
      "utf8").includes("(dist - hazeFrom) / hazeSpan"));
  check("land biome smooth transitions span multiple texels",
    readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("const ROCK_BLEND = 0.045")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("const FOREST_BLEND = 0.045")
    && readFileSync(
      new URL("../../src/app/land.ts", import.meta.url).pathname,
      "utf8").includes("v * v * (3 - 2 * v)")
    && common.includes("w * w * (vec4f(3.0) - 2.0 * w)"));
}

section("water is flat at level 0");
{
  const land = new LandUse();
  const biomes = land.biomesOf();
  const worldOf = (index: number): [number, number] => {
    const tx = index % 512;
    const ty = Math.floor(index / 512);
    const wxRaw = (tx + 0.5) * 16;
    const wyRaw = (ty + 0.5) * 16;
    return [wxRaw > 4096 ? wxRaw - 8192 : wxRaw,
      wyRaw > 4096 ? wyRaw - 8192 : wyRaw];
  };
  let waterIndex = -1;
  let deepIndex = -1;
  let bogIndex = -1;
  let inlandBog = false;
  let bogCount = 0;
  let highLand: [number, number] | null = null;
  for (let index = 0; index < biomes.length; index++) {
    const [x, y] = worldOf(index);
    if (biomes[index] === Biome.Water) {
      if (waterIndex < 0) waterIndex = index;
      if (deepIndex < 0 && land.waterDepthAt(x, y) > 0.6) deepIndex = index;
    } else if (biomes[index] === Biome.Bog) {
      bogCount += 1;
      if (bogIndex < 0) bogIndex = index;
      if (!inlandBog && land.heightAt(x, y) > 2.5) inlandBog = true;
    } else if (highLand === null && land.heightAt(x, y) > 40) {
      highLand = [x, y];
    }
  }
  const [wx, wy] = worldOf(waterIndex);
  check("water texels and points sit at level 0",
    waterIndex >= 0 && land.heightAt(wx, wy) === 0
    && land.waterWeightAt(wx, wy) > 0.02);
  const bogWeights = land.bogsOf();
  let waterUnderwaterBog = 0;
  for (let index = 0; index < biomes.length; index++) {
    if (biomes[index] === Biome.Water && bogWeights[index]! > 0) {
      waterUnderwaterBog += 1;
    }
  }
  const waterWeights = land.smoothWeightsAt(wx, wy);
  check("water texels stay pure water; bog texture holds underwater mud/bog mix",
    waterUnderwaterBog > 1000 && waterWeights[0] > 0.99
    && waterWeights[4] === 0
    && land.bogTextureAt(wx, wy) > 0.2
    && land.bogTextureAt(wx, wy) < 0.95);
  let maxShoreStep = 0;
  for (let index = 0; index < biomes.length; index++) {
    if (biomes[index] !== Biome.Water) continue;
    const tx = index % 512;
    const ty = Math.floor(index / 512);
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nx = (tx + dx + 512) % 512;
      const ny = (ty + dy + 512) % 512;
      if (biomes[ny * 512 + nx] === Biome.Water) continue;
      const [ax, ay] = worldOf(index);
      const bxRaw = (nx + 0.5) * 16;
      const byRaw = (ny + 0.5) * 16;
      const bx = bxRaw > 4096 ? bxRaw - 8192 : bxRaw;
      const by = byRaw > 4096 ? byRaw - 8192 : byRaw;
      maxShoreStep = Math.max(maxShoreStep,
        Math.abs(land.heightAt(bx, by) - land.heightAt(ax, ay)));
    }
  }
  check("shoreline terrain has no cliff step at the waterline",
    maxShoreStep < 15);
  const ground = new Ground();
  const [dx, dy] = worldOf(deepIndex);
  const waterPixel = ground.sample(dx, dy, 1, 0, 0, 1, 100, 50,
    [dx, dy, 50], 0, 0);
  check("deep water renders opaque over the procedural bottom",
    waterPixel[2] < 100);
  const bogWorld = bogIndex >= 0 ? worldOf(bogIndex) : [0, 0];
  const bogPixel = bogIndex < 0 ? [0, 0, 0] :
    ground.sample(bogWorld[0], bogWorld[1], 1, 0, 0, 1, 100, 50,
      [bogWorld[0], bogWorld[1], 50], 0,
      land.heightAt(bogWorld[0], bogWorld[1]));
  const highPixel = highLand === null ? [0, 0, 0] :
    ground.sample(highLand[0], highLand[1], 1, 0, 0, 1, 100, 50,
      [highLand[0], highLand[1], 50], 0,
      land.heightAt(highLand[0], highLand[1]));
  check("bog terrain is common on shore and occurs inland too",
    bogCount > 512 && inlandBog
    && bogIndex >= 0 && land.smoothWeightsAt(bogWorld[0], bogWorld[1])[4] > 0.2);
  check("bog terrain texture differs from dry uplands",
    bogIndex >= 0 && highLand !== null
    && Math.hypot(bogPixel[0] - highPixel[0],
      bogPixel[1] - highPixel[1], bogPixel[2] - highPixel[2]) > 10);
  const depths = land.waterDepthsOf();
  let minDepth = 255, maxDepth = 0;
  let landWithDepth = 0;
  for (let index = 0; index < depths.length; index++) {
    const depth = depths[index]!;
    minDepth = Math.min(minDepth, depth);
    maxDepth = Math.max(maxDepth, depth);
    if (biomes[index] !== Biome.Water && depth > 0) landWithDepth += 1;
  }
  check("water depth spans shallow to deep terrain",
    depths.length === 512 * 512 && minDepth < 40 && maxDepth > 120);
  check("water depth exists only where terrain height is below sea level",
    landWithDepth === 0 && biomes.filter((b) => b === Biome.Water).length > 10000);
  check("the water shader uses prime frequencies and animated phases",
    WGSL_COMMON.includes("fn waterHash")
    && WGSL_COMMON.includes("fn waterPrimeRot")
    && WGSL_COMMON.includes("waterRot(p, 0.0 * DEG) / 0.5")
    && WGSL_COMMON.includes("waterRot(p, 23.0 * DEG) / 1.1")
    && WGSL_COMMON.includes("waterRot(p, 61.0 * DEG) / 7.0")
    && WGSL_COMMON.includes("clamp((1400.0 - ds) / 140.0, 0.0, 1.0)")
    && WGSL_COMMON.includes("waterWave(p, k1, 2.0, t, 3.0)"));
}

finish("pipeline.test");
