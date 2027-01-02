/**
 * Low-resolution secondary heightmap (256×256 vector field) and erosion
 * sampling: EROSION=ON samples the heightmap at
 * (x-k*weight(slope)*vx, y-k*weight(slope)*vy) with k=24 (two 12 m quads);
 * steep walls erode fully, gentle slopes next to none; baked height maps
 * are unchanged.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import { AIRFIELD, RUNWAY } from "../src/core/world.js";
import {
  EROSION_K, EROSION_LIFT_M, EROSION_SLOPE_MAX, EROSION_SLOPE_MIN,
  FIELD_ELEV, LandUse, SECONDARY_TEX, SECONDARY_TEXEL, erosionEnabledOf,
  erosionLift, setErosionEnabled, steepnessWeight,
} from "../src/app/land.js";
import {
  erosionSamplePoint, sampleSecondaryGrid,
} from "../src/app/secondary-heightmap.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

section("Secondary heightmap: 256×256 world-space vector field");
{
  const land = new LandUse();
  const field = land.secondaryHeightmapOf();
  const other = new LandUse();
  const otherField = other.secondaryHeightmapOf();
  check("secondary map is a low-resolution 256×256 2D vector field",
    SECONDARY_TEX === 256
    && SECONDARY_TEXEL === 32
    && EROSION_K === 24.0
    && field.length === 256 * 256 * 2
    && land.secondaryMapOf() === field);
  check("steepness weight is 0 on gentle ground and 1 on steep walls",
    steepnessWeight(0.0) === 0
    && steepnessWeight(EROSION_SLOPE_MIN) === 0
    && steepnessWeight(EROSION_SLOPE_MAX) === 1
    && steepnessWeight(2.0) === 1
    && steepnessWeight((EROSION_SLOPE_MIN + EROSION_SLOPE_MAX) / 2) > 0.4
    && steepnessWeight((EROSION_SLOPE_MIN + EROSION_SLOPE_MAX) / 2) < 0.6);
  check("strong erosion push lifts elevation quadratically",
    EROSION_LIFT_M === 2.0
    && erosionLift(0) === 0
    && erosionLift(0.5) === 0.5
    && erosionLift(1) === 2.0
    && erosionLift(1) > erosionLift(0.75) * 1.5);
  let deterministic = true;
  for (let i = 0; i < field.length; i++) {
    if (field[i] !== otherField[i]) {
      deterministic = false;
      break;
    }
  }
  check("secondary vector field generation is deterministic", deterministic);

  let unit = true;
  let southward = true;
  let finite = true;
  let minVy = Infinity;
  let maxVy = -Infinity;
  let sumVx = 0;
  let count = 0;
  for (let i = 0; i < field.length; i += 2) {
    const vx = field[i]!;
    const vy = field[i + 1]!;
    if (!Number.isFinite(vx) || !Number.isFinite(vy)) finite = false;
    const length = Math.hypot(vx, vy);
    if (Math.abs(length - 1.0) > 1e-5) unit = false;
    if (vx >= -0.70) southward = false;
    minVy = Math.min(minVy, vy);
    maxVy = Math.max(maxVy, vy);
    sumVx += vx;
    count += 1;
  }
  const meanVx = sumVx / count;
  check("vectors are normalized and mostly southward (-X)",
    finite && unit && southward && meanVx < -0.85);
  check("vectors have east/west deviations on both sides",
    minVy < -0.15 && maxVy > 0.15);

  const tx = 3;
  const ty = 5;
  const centerX = (tx + 0.5) * SECONDARY_TEXEL;
  const centerY = (ty + 0.5) * SECONDARY_TEXEL;
  const atCenter = land.secondaryHeightmapAt(centerX, centerY);
  const storedIndex = (ty * SECONDARY_TEX + tx) * 2;
  const sampled = sampleSecondaryGrid(
    field, SECONDARY_TEX, SECONDARY_TEXEL, centerX, centerY);
  check("secondaryHeightmapAt samples the world-space grid",
    Math.abs(atCenter.vx - field[storedIndex]!) < 1e-6
    && Math.abs(atCenter.vy - field[storedIndex + 1]!) < 1e-6
    && Math.abs(sampled.vx - field[storedIndex]!) < 1e-6
    && Math.abs(sampled.vy - field[storedIndex + 1]!) < 1e-6);

  const shifted = erosionSamplePoint(10, 20, { vx: -1, vy: 0.5 });
  check("erosion sample point is (x - k*vx, y - k*vy) with k=24",
    shifted.x === 34 && shifted.y === 8);
}

section("Erosion sampling shift and runtime toggle");
{
  const land = new LandUse();
  const airfieldPoints: [number, number][] = [
    [AIRFIELD.cx, 0], [RUNWAY.near + 20, 0], [RUNWAY.far - 20, 0], [0, 0],
  ];
  let airfieldOk = true;
  for (const [x, y] of airfieldPoints) {
    setErosionEnabled(true);
    const on = land.heightAt(x, y, 1);
    setErosionEnabled(false);
    const off = land.heightAt(x, y, 1);
    if (Math.abs(on - FIELD_ELEV) > 1e-4
        || Math.abs(off - FIELD_ELEV) > 1e-4) {
      airfieldOk = false;
    }
  }
  setErosionEnabled(true);
  check("airfield/runway remains flat under erosion sampling", airfieldOk);

  let shifted = false;
  let maxDiff = 0;
  for (let y = -3000; y <= 3000 && maxDiff < 0.05; y += 64) {
    for (let x = -3000; x <= 3000; x += 64) {
      setErosionEnabled(true);
      const on = land.heightAt(x, y, 0);
      setErosionEnabled(false);
      const off = land.heightAt(x, y, 0);
      const diff = Math.abs(on - off);
      if (diff > maxDiff) maxDiff = diff;
      if (diff > 0.05) {
        shifted = true;
        break;
      }
    }
  }
  setErosionEnabled(true);
  check("EROSION=ON samples the heightmap at the shifted point",
    shifted && maxDiff > 0.05 && erosionEnabledOf() === true);

  // Toggling must not rewrite the baked height maps.
  const heights60 = land.heights60Of();
  const heights120 = land.heights120Of();
  const before60 = heights60[100]!;
  const before120 = heights120[100]!;
  setErosionEnabled(false);
  const after60 = land.heights60Of()[100]!;
  const after120 = land.heights120Of()[100]!;
  setErosionEnabled(true);
  check("erosion sampling leaves baked height maps unchanged",
    before60 === after60 && before120 === after120);

  // Steepness weighting: gentle ground is untouched, steep walls shift.
  const slopeAt = (x: number, y: number): number => {
    setErosionEnabled(false);
    const hx = land.heightAt(x + 16, y, 0) - land.heightAt(x - 16, y, 0);
    const hy = land.heightAt(x, y + 16, 0) - land.heightAt(x, y - 16, 0);
    return Math.hypot(hx, hy) / 32;
  };
  let gentlePoint: [number, number] | null = null;
  let steepPoint: [number, number] | null = null;
  for (let y = -3000; y <= 3000 && (gentlePoint === null || steepPoint === null);
       y += 64) {
    for (let x = -3000; x <= 3000; x += 64) {
      const slope = slopeAt(x, y);
      if (gentlePoint === null && slope <= EROSION_SLOPE_MIN * 0.8) {
        gentlePoint = [x, y];
      }
      if (steepPoint === null && slope >= EROSION_SLOPE_MAX) {
        steepPoint = [x, y];
      }
      if (gentlePoint !== null && steepPoint !== null) break;
    }
  }
  let gentleDiff = 0;
  let steepDiff = 0;
  if (gentlePoint !== null) {
    setErosionEnabled(true);
    const on = land.heightAt(gentlePoint[0], gentlePoint[1], 0);
    setErosionEnabled(false);
    const off = land.heightAt(gentlePoint[0], gentlePoint[1], 0);
    gentleDiff = Math.abs(on - off);
  }
  if (steepPoint !== null) {
    setErosionEnabled(true);
    const on = land.heightAt(steepPoint[0], steepPoint[1], 0);
    setErosionEnabled(false);
    const off = land.heightAt(steepPoint[0], steepPoint[1], 0);
    steepDiff = Math.abs(on - off);
  }
  setErosionEnabled(true);
  check("erosion displacement is weighted by wall steepness",
    gentlePoint !== null && steepPoint !== null
    && gentleDiff < 1e-9 && steepDiff > 0.05);

  // Both single-map and hex near-field sampling use the shifted point.
  const probeX = steepPoint !== null ? steepPoint[0] : 1200;
  const probeY = steepPoint !== null ? steepPoint[1] : 700;
  setErosionEnabled(false);
  const singleOff = land.heightAt(probeX, probeY, 0);
  const hexOff = land.heightAt(probeX, probeY, 1);
  setErosionEnabled(true);
  const singleOn = land.heightAt(probeX, probeY, 0);
  const hexOn = land.heightAt(probeX, probeY, 1);
  check("erosion applies with HEX off (single map) and HEX on (3 maps)",
    Math.abs(singleOn - singleOff) > 1e-5
    && Math.abs(hexOn - hexOff) > 1e-5
    && Math.abs(hexOff - singleOff) > 1e-9);
}

section("Erosion toolbar checkbox and GPU sampling wiring");
{
  const html = source("../../index.html");
  const hexAt = html.indexOf('id="cbHexTerrain"');
  const erosionAt = html.indexOf('id="cbErosion"');
  const peaksAt = html.indexOf('id="cbPeaks"');
  check("erosion checkbox sits between HEX and PEAKS without reordering",
    hexAt >= 0 && erosionAt > hexAt && peaksAt > erosionAt
    && html.includes('id="cbErosion" checked>erosion')
    && html.includes('id="cbHexTerrain" checked>hex')
    && html.includes('id="cbPeaks" checked>peaks'));

  const mainSource = source("../../src/app/main.ts");
  const groundRenderSource = source("../../src/app/ground-render.ts");
  check("main wires the erosion checkbox to GPU features and CPU land flag",
    mainSource.includes('["cbErosion", "erosion"]')
    && mainSource.includes("groundRender.erosion = el.checked")
    && mainSource.includes("setErosionEnabled(el.checked)")
    && mainSource.includes("erosionMap: world.secondaryHeightmapOf()")
    && groundRenderSource.includes("erosion: true"));

  const featuresSource = source(
    "../../imperfect-graphics/src/renderer/features.ts");
  const rendererSource = source(
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
  const queueSource = source(
    "../../imperfect-graphics/src/core/kernel-queue.ts");
  const wgslSource = source("../../imperfect-graphics/src/core/wgsl.ts");
  check("GPU shader samples heightmap at shifted point using storage vector field",
    featuresSource.includes("erosion: boolean")
    && featuresSource.includes("erosion: true")
    && rendererSource.includes("erosionMap: Float32Array")
    && rendererSource.includes("GpuBuffer.seeded(gpu, world.erosionMap, BUF.STORAGE)")
    && rendererSource.includes('buffer: { type: "read-only-storage" }')
    && rendererSource.includes("setErosion(this.features.erosion)")
    && queueSource.includes("setErosion(enabled: boolean)")
    && wgslSource.includes("@binding(16) var<storage, read> erosionField")
    && wgslSource.includes("const EROSION_TEX : i32 = 256")
    && wgslSource.includes("const EROSION_TEXEL : f32 = 32.0")
    && wgslSource.includes("const EROSION_K : f32 = 24.0")
    && wgslSource.includes("const EROSION_SLOPE_MIN : f32 = 0.15")
    && wgslSource.includes("const EROSION_SLOPE_MAX : f32 = 0.55")
    && wgslSource.includes("const EROSION_LIFT_M : f32 = 2.0")
    && wgslSource.includes("fn erosionSteepnessAt(p : vec2f) -> f32")
    && wgslSource.includes("fn erosionLift(weight : f32) -> f32")
    && wgslSource.includes("let weight = erosionSteepnessAt(p)")
    && wgslSource.includes("let k = EROSION_K * weight")
    && wgslSource.includes("q = p - k * erosionVectorAt(p)")
    && wgslSource.includes("lift = erosionLift(weight)")
    && wgslSource.includes("return base + lift")
    && wgslSource.includes("(n / 3.0) + lift")
    && rendererSource.includes("binding: 16")
    && rendererSource.includes('{ binding: 16, resource: { buffer: this.erosionBuffer.raw } }'));

  const landSource = source("../../src/app/land.ts");
  check("heightmap generation is unchanged (no baked wall pushing)",
    !landSource.includes("relocateWallsInPlace")
    && landSource.includes("const weight = steepnessWeight(LandUse.baseSlopeAt(x, y))")
    && landSource.includes("const lift = erosionEnabled ? erosionLift(weight) : 0.0")
    && landSource.includes("const sample = erosionEnabled")
    && landSource.includes("EROSION_K * weight")
    && landSource.includes("sampleHeightMap(HEIGHT, sample.x, sample.y)")
    && landSource.includes("return base + lift")
    && landSource.includes("(n / 3) + lift"));
}

section("Road corridor smooths rocky terrain");
{
  const land = new LandUse();
  const landSource = source("../../src/app/land.ts");
  let smoothed = false;
  for (let y = -4000; y <= 4000 && !smoothed; y += 32) {
    const onRoad = land.smoothWeightsAt(2560, y)[2];
    const besideRoad = land.smoothWeightsAt(2592, y)[2];
    if (besideRoad > 0.25 && onRoad < besideRoad * 0.25) {
      smoothed = true;
    }
  }
  check("rock weight is smoothed away along road corridors",
    smoothed
    && landSource.includes("function roadSmoothMask")
    && landSource.includes("const roadMask = roadSmoothMask(wx, wy);")
    && landSource.includes("(0.4 + 0.6 * t) * (1.0 - roadMask)")
    && landSource.includes("* (1.0 - roadMask);"));
}

finish("secondary-heightmap.test");
