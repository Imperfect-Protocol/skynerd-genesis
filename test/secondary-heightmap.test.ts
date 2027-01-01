/**
 * Low-resolution secondary heightmap (128×128 vector field) and erosion
 * sampling: EROSION=ON samples the heightmap at (x-k*vx, y-k*vy) with k=3;
 * the base and rotated height maps are unchanged.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import { AIRFIELD, RUNWAY } from "../src/core/world.js";
import {
  EROSION_K, FIELD_ELEV, LandUse, SECONDARY_TEX, SECONDARY_TEXEL,
  erosionEnabledOf, setErosionEnabled,
} from "../src/app/land.js";
import {
  erosionSamplePoint, sampleSecondaryGrid,
} from "../src/app/secondary-heightmap.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

section("Secondary heightmap: 128×128 world-space vector field");
{
  const land = new LandUse();
  const field = land.secondaryHeightmapOf();
  const other = new LandUse();
  const otherField = other.secondaryHeightmapOf();
  check("secondary map is a low-resolution 128×128 2D vector field",
    SECONDARY_TEX === 128
    && SECONDARY_TEXEL === 64
    && EROSION_K === 3.0
    && field.length === 128 * 128 * 2
    && land.secondaryMapOf() === field);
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

  const shifted = erosionSamplePoint(10, 20, { vx: -1, vy: 0.5 }, 3);
  check("erosion sample point is (x - k*vx, y - k*vy) with k=3",
    shifted.x === 13 && shifted.y === 18.5);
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

  // Both single-map and hex near-field sampling use the shifted point.
  setErosionEnabled(false);
  const singleOff = land.heightAt(1200, 700, 0);
  const hexOff = land.heightAt(1200, 700, 1);
  setErosionEnabled(true);
  const singleOn = land.heightAt(1200, 700, 0);
  const hexOn = land.heightAt(1200, 700, 1);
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
    && wgslSource.includes("const EROSION_K : f32 = 3.0")
    && wgslSource.includes("q = p - EROSION_K * erosionVectorAt(p)")
    && !rendererSource.includes("binding: 17"));

  const landSource = source("../../src/app/land.ts");
  check("heightmap generation is unchanged (no baked wall pushing)",
    !landSource.includes("relocateWallsInPlace")
    && landSource.includes("const sample = erosionEnabled")
    && landSource.includes("erosionSamplePoint(x, y, sampleSecondaryVectorAt(x, y), EROSION_K)")
    && landSource.includes("sampleHeightMap(HEIGHT, sample.x, sample.y)"));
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
