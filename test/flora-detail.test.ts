/**
 * T44 — deterministic near-field L-system flora: trees, grass and boulders.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import { DEFAULT_FEATURES } from "imperfect-graphics";
import { FrameRecord } from "imperfect-graphics/core/kernel-queue";
import {
  BOULDER_CHILD_RADIUS_M, BOULDER_DETAIL_RADIUS_M, BRANCH_MAX,
  GRASS_MAX, GRASS_RADIUS_M, LEAF_BALL_LEVEL_GROWTH, LEAF_MAX,
  ROCK_DETAIL_MAX, TREE_BRANCH_RADIUS_M,
  TREE_LSYSTEM_RADIUS_M, TREE_MAX_DEPTH, TREE_SEED_VALUES,
  boulderLodLevel, buildTreeTemplateCache, buildTreeTemplates,
  createFloraDetailCache, floraFieldFromTextures, floraSeed,
  generateFloraDetail, generateTreeBranches, generateTreeLeaves,
  grassLodLeaves, packFloraDetail, treeLodDepth, treeSeedBucket,
  type FloraField,
} from "imperfect-graphics/kernels/flora-detail";
import { BranchGeometry } from "imperfect-graphics/geometries/branch";
import { BallGeometry } from "imperfect-graphics/geometries/ball";
import { BladeGeometry } from "imperfect-graphics/geometries/blade";
import {
  Flora, LandUse, erosionEnabledOf, setErosionEnabled,
} from "../src/app/land.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

const floraDetailSource = source(
  "../../imperfect-graphics/src/kernels/flora-detail.ts");
const floraSource = source(
  "../../imperfect-graphics/src/kernels/flora-instances.ts");
const tileIndexSource = source(
  "../../imperfect-graphics/src/kernels/tile-index.ts");
const rendererSource = source(
  "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
const appFloraSource = source("../../src/app/flora.ts");
const cockpitSource = source("../../src/app/cockpit.ts");

function fieldOf(biome: number, weights: [number, number, number, number, number]):
    FloraField {
  return {
    biomeAt: () => biome,
    heightAt: (x, y) => 100 + x * 0.01 + y * 0.02,
    smoothWeightsAt: () => weights,
  };
}

section("T44 deterministic seed and exponential LOD laws");
{
  const seedA = floraSeed(0.85, 1200.25, 1200.75, 9.5, 3.25);
  const seedB = floraSeed(0.85, 1200.25, 1200.75, 9.5, 3.25);
  check("seed is deterministic from terrain weight, position and size",
    seedA === seedB && seedA >= 0 && seedA < 1
    && floraSeed(0.5, 1200.25, 1200.75, 9.5, 3.25) !== seedA
    && floraSeed(0.85, 1200.3, 1200.75, 9.5, 3.25) !== seedA
    && floraSeed(0.85, 1200.25, 1200.75, 9.6, 3.25) !== seedA
    && floraSeed(0.85, 1200.25, 1200.75, 9.5, 3.3) !== seedA);
  check("seed law lives in shared flora-detail source",
    floraDetailSource.includes("export function floraSeed(")
    && floraDetailSource.includes("quantised world")
    && floraDetailSource.includes("terrain weight"));
  check("tree LOD is exponential and switches to cone at half-patch",
    TREE_MAX_DEPTH === 10
    && TREE_LSYSTEM_RADIUS_M === 640
    && TREE_BRANCH_RADIUS_M > 400 && TREE_BRANCH_RADIUS_M < 500
    && treeLodDepth(0) === 10
    && treeLodDepth(20) > treeLodDepth(120)
    && treeLodDepth(120) >= treeLodDepth(200)
    && treeLodDepth(200) > treeLodDepth(300)
    && treeLodDepth(300) > treeLodDepth(500)
    && treeLodDepth(TREE_BRANCH_RADIUS_M - 1) === 2
    && treeLodDepth(TREE_BRANCH_RADIUS_M + 1) === 1
    && treeLodDepth(TREE_LSYSTEM_RADIUS_M) === 0
    && treeLodDepth(800) === 0
    && floraDetailSource.includes("Math.exp(-distanceM"));
  check("grass LOD drops 3 -> 2 -> 1 -> 0 leaves with distance",
    grassLodLeaves(0) === 3
    && grassLodLeaves(GRASS_RADIUS_M * 0.3) === 2
    && grassLodLeaves(GRASS_RADIUS_M * 0.7) === 1
    && grassLodLeaves(GRASS_RADIUS_M) === 0
    && GRASS_RADIUS_M === 112);
  check("boulder LOD keeps roots farther than child and grandchild rocks",
    BOULDER_DETAIL_RADIUS_M === 240
    && BOULDER_CHILD_RADIUS_M === 80
    && boulderLodLevel(BOULDER_DETAIL_RADIUS_M) === 0
    && boulderLodLevel(BOULDER_CHILD_RADIUS_M) === 1
    && boulderLodLevel(BOULDER_CHILD_RADIUS_M * 0.75) === 2
    && boulderLodLevel(BOULDER_CHILD_RADIUS_M * 0.25) === 3);
  check("CPU Flora mirrors the shared seed and LOD laws",
    Flora.detailSeed(0.85, 1200.25, 1200.75, 9.5, 3.25) === seedA
    && Flora.treeLodDepth(60) === treeLodDepth(60)
    && Flora.grassLodLeaves(20) === grassLodLeaves(20)
    && Flora.boulderLodLevel(10) === boulderLodLevel(10)
    && appFloraSource.includes("detailSeed")
    && appFloraSource.includes("treeLodDepth")
    && appFloraSource.includes("grassLodLeaves")
    && appFloraSource.includes("boulderLodLevel")
    && cockpitSource.includes("CPU\n *  fallback stays a 2D painter"));
}

section("T44 L-system trees, grass and boulder hierarchies");
{
  const tree = {
    x: 1200, y: 1200, z: 100, h: 10, r: 3.5,
    conifer: false, shade: 0.4, seed: floraSeed(0.85, 1200, 1200, 10, 3.5),
  };
  const deep = generateTreeBranches(tree, TREE_MAX_DEPTH);
  const deep2 = generateTreeBranches(tree, TREE_MAX_DEPTH);
  const mid = generateTreeBranches(tree, 2);
  const shallow = generateTreeBranches(tree, 1);
  check("tree branches are deterministic seeded segments",
    deep.length > mid.length && mid.length > shallow.length
    && shallow.length === 1
    && JSON.stringify(deep) === JSON.stringify(deep2)
    && deep.every((b) => b.length > 0 && b.r0 > 0
      && Number.isFinite(b.ax) && Number.isFinite(b.ay)
      && Number.isFinite(b.az) && Number.isFinite(b.dx)
      && Number.isFinite(b.dy) && Number.isFinite(b.dz))
    && deep.every((b) => Math.abs(Math.hypot(b.dx, b.dy, b.dz) - 1) < 1e-6)
    && deep[0]!.r0 >= 0.5
    && deep.slice(1).every((b) => b.r0 > 0.12));
  const mid3 = generateTreeBranches(tree, 3);
  const leaves = generateTreeLeaves(tree, deep);
  const leavesAgain = generateTreeLeaves(tree, deep);
  const mid3Leaves = generateTreeLeaves(tree, mid3, 3);
  const midLeaves = generateTreeLeaves(tree, mid, 2);
  const shallowLeaves = generateTreeLeaves(tree, shallow);
  const trunkTipZ = tree.z + tree.h * 0.52;
  const leafAtTerminal = (leaf: { x: number; y: number; z: number;
    h: number; r: number }, list: readonly { ax: number; ay: number;
    az: number; dx: number; dy: number; dz: number; length: number }[]):
    boolean => {
    const cz = leaf.z + leaf.h * 0.5;
    return list.some((b) => {
      const tipZ = b.az + b.dz * b.length;
      return Math.abs(b.ax + b.dx * b.length - leaf.x) < 1e-6
        && Math.abs(b.ay + b.dy * b.length - leaf.y) < 1e-6
        && cz >= tipZ - 1e-6 && cz <= tipZ + leaf.r + 1e-6;
    });
  };
  const avgR = (list: readonly { r: number }[]): number =>
    list.reduce((sum, l) => sum + l.r, 0) / Math.max(1, list.length);
  check("tree leaves are deterministic forest-coloured ball instances",
    leaves.length > 0
    && leaves.length <= LEAF_MAX
    && JSON.stringify(leaves) === JSON.stringify(leavesAgain)
    && leaves.every((l) => l.h > 0 && l.r > 0
      && Math.abs(l.h - l.r * 2) < 1e-9
      && Number.isFinite(l.x) && Number.isFinite(l.y)
      && Number.isFinite(l.z) && l.shade >= 0 && l.shade < 1)
    && leaves.some((l) => l.kind === 0)
    && leaves.every((l) => leafAtTerminal(l, deep))
    && mid3Leaves.every((l) => leafAtTerminal(l, mid3))
    && midLeaves.every((l) => leafAtTerminal(l, mid)));
  check("final LOD level is cone-with-trunk (trunk branch, no balls)",
    shallow.length === 1 && shallow[0]!.length > 0
    && shallow[0]!.ax === tree.x && shallow[0]!.ay === tree.y
    && shallow[0]!.az === tree.z
    && shallowLeaves.length === 0
    && trunkTipZ > tree.z
    && JSON.stringify(leaves) === JSON.stringify(
      generateTreeLeaves(tree, deep, TREE_MAX_DEPTH))
    && JSON.stringify(shallowLeaves) === JSON.stringify(
      generateTreeLeaves(tree, shallow, 1))
    && floraDetailSource.includes("if (level <= 1)")
    && floraDetailSource.includes("final level: trunk + cone fallback"));
  check("leaf balls grow exponentially as branch LOD level falls",
    LEAF_BALL_LEVEL_GROWTH > 1
    && avgR(midLeaves) > avgR(mid3Leaves) * 1.05
    && avgR(mid3Leaves) > avgR(leaves) * 1.3
    && avgR(midLeaves) <= tree.r * 1.3
    && floraDetailSource.includes("Math.pow(LEAF_BALL_LEVEL_GROWTH"));
  const forest = fieldOf(3, [0, 0, 0, 1, 0]);
  const forestFrame = generateFloraDetail(forest, 1200, 1200);
  const forestAgain = generateFloraDetail(forest, 1200, 1200);
  check("nearest-patch forest emits L-system branches within the radius",
    forestFrame.branches.length > 0
    && forestFrame.branches.length <= BRANCH_MAX
    && JSON.stringify(forestFrame.branches)
      === JSON.stringify(forestAgain.branches)
    && forestFrame.branches.every((b) =>
      Math.hypot(b.ax - 1200, b.ay - 1200) < TREE_LSYSTEM_RADIUS_M + 20));
  check("nearest-patch forest emits capped foliage balls within the radius",
    forestFrame.leaves.length > 0
    && forestFrame.leaves.length <= LEAF_MAX
    && JSON.stringify(forestFrame.leaves)
      === JSON.stringify(forestAgain.leaves)
    && forestFrame.leaves.every((l) =>
      Math.hypot(l.x - 1200, l.y - 1200) < TREE_LSYSTEM_RADIUS_M + 30
      && l.h > 0 && l.r > 0));
  check("dense forest stays under detail caps so no outer band is dropped",
    forestFrame.branches.length < BRANCH_MAX
    && forestFrame.leaves.length < LEAF_MAX
    && BRANCH_MAX >= 32768 && LEAF_MAX >= 20480);
  {
    const cache = createFloraDetailCache();
    const cachedA = generateFloraDetail(forest, 1200, 1200, cache);
    const cachedB = generateFloraDetail(forest, 1200, 1200, cache);
    check("per-tree detail cache reuses deterministic geometry",
      JSON.stringify(cachedA.branches) === JSON.stringify(forestFrame.branches)
      && JSON.stringify(cachedA.leaves) === JSON.stringify(forestFrame.leaves)
      && JSON.stringify(cachedB) === JSON.stringify(cachedA)
      && cache.branches.size > 0 && cache.leaves.size > 0);
  }

  const grassField = fieldOf(0, [0, 0, 0, 0, 0]);
  const grassFrame = generateFloraDetail(grassField, 1200, 1200);
  check("grass tufts are very-close, deterministic and capped",
    grassFrame.grass.length > 0
    && grassFrame.grass.length <= GRASS_MAX
    && JSON.stringify(grassFrame.grass)
      === JSON.stringify(generateFloraDetail(grassField, 1200, 1200).grass)
    && grassFrame.grass.every((g) =>
      Math.hypot(g.x - 1200, g.y - 1200) < GRASS_RADIUS_M + 2
      && g.height > 0 && g.width > 0 && g.bend > 0)
    && grassFrame.grass.every((g) => g.height < 1.0));

  {
    const texField = floraFieldFromTextures({
      biomes: new Uint8Array(512 * 512),
      heights: new Float32Array(512 * 512),
      smooth: new Uint8Array(512 * 512 * 4),
      heightAt: (_x, _y, _distance) => 42,
    });
    const frame = generateFloraDetail(texField, 1200, 1200);
    check("flora placement samples final terrain height after transforms",
      texField.heightAt(1200, 1200, 100) === 42
      && frame.grass.length > 0
      && frame.grass.every((g) => g.z === 42));
  }

  const rockField = fieldOf(2, [0, 0, 1, 0, 0]);
  const rockFrame = generateFloraDetail(rockField, 1200, 1200);
  const rockAgain = generateFloraDetail(rockField, 1200, 1200);
  const roots = rockFrame.rocks.filter((r) => !r.child);
  const children = rockFrame.rocks.filter((r) => r.child);
  const firstChild = rockFrame.rocks.findIndex((r) => r.child);
  const lastRoot = rockFrame.rocks.map((r) => r.child)
    .lastIndexOf(false);
  check("boulder roots come first, largest first, and children are smaller",
    rockFrame.rocks.length > 0
    && rockFrame.rocks.length <= ROCK_DETAIL_MAX
    && JSON.stringify(rockFrame.rocks) === JSON.stringify(rockAgain.rocks)
    && firstChild > lastRoot
    && roots.every((r, i) => i === 0 || roots[i - 1]!.h >= r.h)
    && roots.every((r) => Math.hypot(r.x - 1200, r.y - 1200)
      < BOULDER_DETAIL_RADIUS_M + 20)
    && children.every((c) => roots.some((r) =>
      Math.hypot(c.x - r.x, c.y - r.y) < 8.0))
    && children.every((c) => c.h > 0 && c.r > 0
      && c.h < Math.max(...roots.map((r) => r.h))));
}

section("T44 rendering integration, geometry and source wiring");
{
  const branch = new BranchGeometry();
  const ball = new BallGeometry();
  const blade = new BladeGeometry();
  check("branch, ball and blade geometries are programmatic and bounded",
    branch.stride === 32 && branch.vertexCount >= 36
    && branch.indexCount >= 144
    && ball.stride === 32 && ball.vertexCount >= 70
    && ball.indexCount >= 360
    && blade.stride === 32 && blade.vertexCount === 6
    && blade.indexCount === 12);
  check("flora clump owns detail pipelines, buffers and caps",
    floraSource.includes("new BranchGeometry()")
    && floraSource.includes("new BallGeometry()")
    && floraSource.includes("new BladeGeometry()")
    && floraSource.includes("this.branchPipeline")
    && floraSource.includes("this.leafPipeline")
    && floraSource.includes("this.grassPipeline")
    && floraSource.includes("this.rockDetailPipeline")
    && floraSource.includes("BRANCH_MAX")
    && floraSource.includes("GRASS_MAX")
    && floraSource.includes("ROCK_DETAIL_MAX")
    && floraSource.includes("generateFloraDetail(")
    && floraSource.includes("pass.drawIndexed(this.boulder.indexCount, 8192)")
    && floraSource.includes("this.drawDetail(pass, this.branchPipeline")
    && floraSource.includes("this.drawDetail(pass, this.leafPipeline, this.ball")
    && floraSource.includes("LEAF_MAX"));
  check("detail shading reuses terrain/palette and sun/grade/haze laws",
    floraSource.includes("smoothGroundColour(v.base")
    && floraSource.includes("biomeColour(v.world.xy, 2, t)")
    && floraSource.includes("let forestTex = biomeColour(trunkMap, 3, t)")
    && floraSource.includes("let trunkMap = vec2f(v.world.x * 1.4")
    && !floraSource.includes("let bark = weightedPalette(1")
    && floraSource.includes("fn leafFs(")
    && floraSource.includes("let treePick = clamp(0.55 * colourPick(mapped, 3)")
    && floraSource.includes("var col = weightedPalette(6, treePick)")
    && !floraSource.includes("biomeColour(mapped, 3, t)")
    && floraSource.includes("out.pad = b.w")
    && floraSource.includes("out.local = p")
    && floraSource.includes("let angA = v.pad * TAU")
    && floraSource.includes("let radii = vec3f(b.x, b.x, a.w * 0.5)")
    && floraDetailSource.includes("every terminal (last) branch")
    && !floraDetailSource.includes("crownH")
    && floraSource.includes("frame.sunTint.w")
    && floraSource.includes("gradeFilter(frame.grade.w)")
    && floraSource.includes("hazeDist(t)")
    && floraSource.includes("hdrGlare(col)")
    && floraSource.includes("frame.extras.y"));
  check("near-field detail replaces fallback cones/boulders only nearby",
    floraSource.includes("TREE_BRANCH_RADIUS_M.toFixed(1)")
    && floraSource.includes("BOULDER_DETAIL_RADIUS_M.toFixed(1)")
    && floraSource.includes("frame.hexTerrain.z > 0.5")
    && floraSource.includes("length(a.xy - frame.camPos.xy) <")
    && floraSource.includes("let dent =")
    && floraSource.includes("let close = clamp(1.0 - dist"));
  check("tile index culls branches and grass with their own records",
    tileIndexSource.includes("indexBranches")
    && tileIndexSource.includes("indexGrass")
    && tileIndexSource.includes("branchIndexPipeline")
    && tileIndexSource.includes("grassIndexPipeline")
    && tileIndexSource.includes("br.length * 0.5 + br.r0")
    && tileIndexSource.includes("gr.height * 0.5"));
  check("world renderer feeds world textures and camera to flora detail",
    rendererSource.includes("this.flora = new FloraClump(")
    && rendererSource.includes("this.tiles, world)")
    && rendererSource.includes("this.flora.setCamera(")
    && floraSource.includes("floraFieldFromTextures(world)")
    && floraSource.includes("setCamera(position:"));
  check("objects sample final terrain height including erosion/hex",
    source("../../src/app/main.ts").includes(
      "return world.heightAt(x, y, nearWeight);")
    && source("../../src/app/main.ts").includes(
      "heightAt: (x: number, y: number, distance: number)")
    && source("../../src/app/solid-scene.ts").includes(
      "function terrainZ(ground: Ground")
    && source("../../src/app/solid-scene.ts").includes(
      "ground.land.nearWeightAtDistance(distance)")
    && floraDetailSource.includes("field.heightAt(x, y, dist)")
    && rendererSource.includes("heightAt?: (x: number, y: number, distance: number)"));
  check("L-systems checkbox sits before Water without layout changes",
    (() => {
      const html = source("../../index.html");
      const erosionAt = html.indexOf('id="cbErosion"');
      const lsAt = html.indexOf('id="cbLSystems"');
      const wavesAt = html.indexOf('id="cbWaves"');
      return erosionAt >= 0 && lsAt > erosionAt
        && (wavesAt < 0 || wavesAt > lsAt)
        && html.includes('<label class="cb" title="toggle near-field L-system flora detail"><input type="checkbox" id="cbLSystems" checked>L-systems</label>');
    })());
  check("L-systems feature defaults on and is wired to renderer/frame",
    DEFAULT_FEATURES.lsystems === true
    && source("../../imperfect-graphics/src/renderer/features.ts")
      .includes("lsystems: boolean")
    && source("../../imperfect-graphics/src/renderer/features.ts")
      .includes("lsystems: true")
    && source("../../src/app/main.ts").includes('["cbLSystems", "lsystems"]')
    && rendererSource.includes("this.record.setLSystems(this.features.lsystems)")
    && rendererSource.includes("this.flora.setLSystems(this.features.lsystems)")
    && source("../../imperfect-graphics/src/core/kernel-queue.ts")
      .includes("setLSystems(enabled: boolean)")
    && (() => {
      const frame = new FrameRecord();
      frame.setLSystems(true);
      const on = frame.data[118];
      frame.setLSystems(false);
      return on === 1 && frame.data[118] === 0;
    })());
  check("disabling L-systems restores old cone/boulder rendering",
    floraSource.includes("if (frame.hexTerrain.z > 0.5")
    && floraSource.includes("setLSystems(enabled: boolean)")
    && floraSource.includes("if (!this.lsystems)")
    && floraSource.includes("this.clearDetail()")
    && floraSource.includes("setFloraDetail(buffers: FloraDetailBuffers | null)")
    && floraSource.includes("pass.drawIndexed(this.cone.indexCount, TREE_MAX)")
    && floraSource.includes("pass.drawIndexed(this.boulder.indexCount, 8192)"));
  check("app CPU path keeps its 2D painter simplification documented",
    appFloraSource.includes("CPU parity mirrors")
    && cockpitSource.includes("no CPU 3D branch geometry"));
}

section("T44 L-Systems Worker cache and off-thread synthesis");
{
  const workerSource = source("../../src/app/lsystems-worker.ts");
  const clientSource = source("../../src/app/lsystems-client.ts");
  const mainSource = source("../../src/app/main.ts");
  const cache = buildTreeTemplateCache();
  let levelsOk = cache.size === TREE_SEED_VALUES;
  let level1TrunkOnly = true;
  let leavesFromLevel2 = true;
  let monotonic = true;
  for (const levels of cache.values()) {
    if (levels.length !== TREE_MAX_DEPTH) levelsOk = false;
    if (levels[0]!.branches.length !== 1 || levels[0]!.leaves.length !== 0) {
      level1TrunkOnly = false;
    }
    if (!levels.slice(1).every((l) => l.leaves.length > 0)) {
      leavesFromLevel2 = false;
    }
    for (let i = 1; i < levels.length; i++) {
      if (levels[i]!.branches.length < levels[i - 1]!.branches.length
          || levels[i]!.leaves.length < levels[i - 1]!.leaves.length) {
        monotonic = false;
      }
    }
  }
  check("seed maps to 11 buckets with 10 cached tree levels",
    TREE_SEED_VALUES === 11 && TREE_MAX_DEPTH === 10
    && treeSeedBucket(0) === 0
    && treeSeedBucket(0.5) === 5
    && treeSeedBucket(0.999) === 10
    && levelsOk && level1TrunkOnly && leavesFromLevel2 && monotonic
    && JSON.stringify(buildTreeTemplates(3))
      === JSON.stringify(buildTreeTemplates(3)));
  const templates = buildTreeTemplateCache();
  const forest = fieldOf(3, [0, 0, 0, 1, 0]);
  const viaTemplates = generateFloraDetail(forest, 1200, 1200,
    undefined, templates);
  const viaTemplates2 = generateFloraDetail(forest, 1200, 1200,
    undefined, templates);
  const packed = packFloraDetail(viaTemplates);
  check("worker templates generate deterministic packed detail buffers",
    viaTemplates.branches.length > 0
    && viaTemplates.leaves.length > 0
    && JSON.stringify(viaTemplates.branches)
      === JSON.stringify(viaTemplates2.branches)
    && JSON.stringify(viaTemplates.leaves)
      === JSON.stringify(viaTemplates2.leaves)
    && packed.branches.length === viaTemplates.branches.length * 8
    && packed.leaves.length === viaTemplates.leaves.length * 8
    && packed.grass.length === viaTemplates.grass.length * 8
    && packed.rocks.length === viaTemplates.rocks.length * 8);
  check("L-Systems Worker is a dedicated off-thread generator",
    workerSource.includes("buildTreeTemplateCache()")
    && workerSource.includes("generateFloraDetail(")
    && workerSource.includes("packFloraDetail(frame)")
    && workerSource.includes('type: "detail"')
    && workerSource.includes("hexTerrain")
    && workerSource.includes("erosion")
    && clientSource.includes('new Worker(new URL("./lsystems-worker.js", import.meta.url)')
    && clientSource.includes("UPDATE_MS = 100")
    && clientSource.includes("setCamera(")
    && clientSource.includes("onDetail")
    && clientSource.includes("this.latestDetail = {")
    && clientSource.includes("get detail(): FloraDetailBuffers | null")
    && !clientSource.includes("Atomics.wait(")
    && !clientSource.includes("waitAsync(")
    && !workerSource.includes("Atomics.wait(")
    && !workerSource.includes("waitAsync(")
    && mainSource.includes("new LSystemsClient(")
    && mainSource.includes("lsystems.setCamera(")
    && mainSource.includes("applyFloraDetail")
    && mainSource.includes("setFloraDetail")
    && rendererSource.includes("setFloraDetail(buffers: FloraDetailBuffers | null)")
    && floraSource.includes("setFloraDetail(buffers: FloraDetailBuffers | null)"));
  const land = new LandUse();
  const previousErosion = erosionEnabledOf();
  setErosionEnabled(true);
  const field = floraFieldFromTextures({
    biomes: land.biomesOf(),
    heights: land.heightsOf(),
    smooth: land.smoothWeightsOf(),
    bogs: land.bogsOf(),
    heights60: land.heights60Of(),
    heights120: land.heights120Of(),
    erosionMap: land.secondaryHeightmapOf(),
    hexTerrain: true,
    erosion: true,
  });
  let maxHeightDiff = 0;
  for (const [x, y, d] of [
    [0, 0, 100], [1200, 1200, 100], [-800, 400, 900],
    [2000, -600, 1200], [600, 0, 200], [-2200, 1500, 50],
  ] as const) {
    const expected = land.heightAt(x, y, land.nearWeightAtDistance(d));
    maxHeightDiff = Math.max(maxHeightDiff,
      Math.abs(field.heightAt(x, y, d) - expected));
  }
  setErosionEnabled(previousErosion);
  check("worker terrain field matches final height (erosion + hex)",
    maxHeightDiff < 1e-6, `max diff ${maxHeightDiff}`);
}

finish("flora-detail.test");
