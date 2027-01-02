/**
 * The map panel's terrain layers: topographic contours and a hypsometric
 * colour ramp sampled from the shared LandUse height field. Pure sampling
 * is cached by main.ts keyed on mode/view; dynamic trails and aircraft
 * stay on the live canvas above the cached raster.
 */
import { TERRAIN_MAX, type LandUse } from "./land.js";

export type MapMode = "grid" | "topographic" | "hypsometric";

export const MAP_MODE_OPTIONS: readonly { value: MapMode; label: string }[] = [
  { value: "grid", label: "Grid" },
  { value: "topographic", label: "Topographic" },
  { value: "hypsometric", label: "Hypsometric" },
];

export function isMapMode(value: string): value is MapMode {
  return value === "grid" || value === "topographic"
    || value === "hypsometric";
}

/** The map's visible world rectangle + FLU top-down projection. */
export interface MapView {
  /** Canvas CSS size, pixels. */
  readonly width: number;
  readonly height: number;
  /** Optional raster resolution (defaults to the CSS size). */
  readonly pixelWidth?: number;
  readonly pixelHeight?: number;
  readonly cameraX: number;
  readonly cameraY: number;
  /** World metres across the canvas width. */
  readonly span: number;
}

export interface MapPeak {
  readonly x: number;
  readonly y: number;
  readonly height: number;
  /** Topographic prominence above the highest connecting saddle, metres. */
  readonly prominence: number;
}

export interface TerrainMapFrame {
  readonly width: number;
  readonly height: number;
  readonly pixels: Uint8ClampedArray;
  readonly peaks: readonly MapPeak[];
}

/** Contour spacing, metres; every fourth contour is an index line. */
export const CONTOUR_INTERVAL_M = 25;
export const INDEX_CONTOUR_EVERY = 4;
/** High peaks: local maxima above 70% of the terrain's full height. */
export const PEAK_THRESHOLD_M = TERRAIN_MAX * 0.7;
/** Minimum topographic prominence required to mark a peak: 200 ft. */
export const PEAK_MIN_PROMINENCE_FT = 200;
export const FEET_PER_METRE = 3.28084;
export const PEAK_MIN_PROMINENCE_M = PEAK_MIN_PROMINENCE_FT / FEET_PER_METRE;
export const MAX_PEAK_MARKERS = 24;

type Rgb = readonly [number, number, number];
type ColourStop = { readonly t: number; readonly rgb: Rgb };

const HYPSOMETRIC_STOPS: readonly ColourStop[] = [
  { t: 0.00, rgb: [16, 42, 62] },     // water / sea-level lowland
  { t: 0.07, rgb: [29, 76, 62] },     // low green
  { t: 0.24, rgb: [55, 110, 64] },    // green
  { t: 0.42, rgb: [126, 132, 70] },   // yellow-green
  { t: 0.58, rgb: [164, 120, 68] },   // brown
  { t: 0.74, rgb: [145, 130, 116] },  // high rock
  { t: 0.88, rgb: [190, 184, 172] },  // pale rock
  { t: 1.00, rgb: [240, 238, 228] },  // pale peaks
];

const TOPOGRAPHIC_STOPS: readonly ColourStop[] = [
  { t: 0.00, rgb: [10, 30, 42] },
  { t: 0.30, rgb: [22, 54, 58] },
  { t: 0.65, rgb: [52, 76, 66] },
  { t: 0.85, rgb: [90, 98, 86] },
  { t: 1.00, rgb: [132, 126, 112] },
];

const TOPO_CONTOUR_RGB: Rgb = [136, 226, 255];
const TOPO_INDEX_RGB: Rgb = [255, 184, 74];
const HYPSO_CONTOUR_RGB: Rgb = [18, 28, 32];
const HYPSO_INDEX_RGB: Rgb = [12, 18, 22];

function clamp01(value: number): number {
  return Math.max(0.0, Math.min(1.0, value));
}

function rampColor(stops: readonly ColourStop[], t: number): Rgb {
  const clamped = clamp01(t);
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1]!;
    const b = stops[i]!;
    if (clamped <= b.t) {
      const f = b.t === a.t ? 0 : (clamped - a.t) / (b.t - a.t);
      return [
        a.rgb[0] + (b.rgb[0] - a.rgb[0]) * f,
        a.rgb[1] + (b.rgb[1] - a.rgb[1]) * f,
        a.rgb[2] + (b.rgb[2] - a.rgb[2]) * f,
      ];
    }
  }
  return stops[stops.length - 1]!.rgb;
}

function mix(a: Rgb, b: Rgb, amount: number): Rgb {
  return [
    a[0] + (b[0] - a[0]) * amount,
    a[1] + (b[1] - a[1]) * amount,
    a[2] + (b[2] - a[2]) * amount,
  ];
}

const RAMP_LUT_SIZE = 256;
function buildRampLut(stops: readonly ColourStop[]): Uint8Array {
  const lut = new Uint8Array(RAMP_LUT_SIZE * 3);
  for (let i = 0; i < RAMP_LUT_SIZE; i++) {
    const rgb = rampColor(stops, i / (RAMP_LUT_SIZE - 1));
    lut[i * 3] = Math.round(rgb[0]);
    lut[i * 3 + 1] = Math.round(rgb[1]);
    lut[i * 3 + 2] = Math.round(rgb[2]);
  }
  return lut;
}
const HYPSOMETRIC_LUT = buildRampLut(HYPSOMETRIC_STOPS);
const TOPOGRAPHIC_LUT = buildRampLut(TOPOGRAPHIC_STOPS);

/** Hypsometric colour for a height, low water -> green -> brown -> pale peaks. */
export function hypsometricColor(heightM: number,
                                 maxM: number = TERRAIN_MAX): [number, number, number] {
  const rgb = rampColor(HYPSOMETRIC_STOPS, heightM / Math.max(1, maxM));
  return [Math.round(rgb[0]), Math.round(rgb[1]), Math.round(rgb[2])];
}

/** Topographic elevation shading with a hill-shade factor. */
export function topographicColor(heightM: number, shade: number = 1.0,
                                 maxM: number = TERRAIN_MAX): [number, number, number] {
  const base = rampColor(TOPOGRAPHIC_STOPS, heightM / Math.max(1, maxM));
  const factor = Math.max(0.45, Math.min(1.35, shade));
  return [
    Math.round(Math.max(0, Math.min(255, base[0] * factor))),
    Math.round(Math.max(0, Math.min(255, base[1] * factor))),
    Math.round(Math.max(0, Math.min(255, base[2] * factor))),
  ];
}

/** True when a height interval crosses a contour level. */
export function contourCrossing(h00: number, h10: number,
                                h01: number, h11: number,
                                intervalM: number = CONTOUR_INTERVAL_M): boolean {
  const step = Math.max(1e-6, intervalM);
  const a = Math.floor(h00 / step);
  const b = Math.floor(h10 / step);
  const c = Math.floor(h01 / step);
  const d = Math.floor(h11 / step);
  return a !== b || a !== c || b !== d || c !== d;
}

/** The contour level of the highest corner (for index-line highlighting). */
export function contourLevel(h00: number, h10: number,
                             h01: number, h11: number,
                             intervalM: number = CONTOUR_INTERVAL_M): number {
  const step = Math.max(1e-6, intervalM);
  return Math.floor(Math.max(h00, h10, h01, h11) / step);
}

/** Visible world rectangle + projection scale for a map view. */
export function mapWorldBounds(view: MapView): {
  xMin: number; xMax: number; yMin: number; yMax: number; scale: number;
} {
  const scale = view.width / Math.max(1e-6, view.span);
  const halfX = view.height / (2 * scale);
  const halfY = view.span / 2;
  return {
    xMin: view.cameraX - halfX,
    xMax: view.cameraX + halfX,
    yMin: view.cameraY - halfY,
    yMax: view.cameraY + halfY,
    scale,
  };
}

/** Cache key for the offscreen terrain raster. */
export function terrainMapKey(mode: MapMode, view: MapView): string {
  const rw = Math.max(1, Math.round(view.pixelWidth ?? view.width));
  const rh = Math.max(1, Math.round(view.pixelHeight ?? view.height));
  return `${mode}|${view.width}x${view.height}|${rw}x${rh}|`
    + `${view.cameraX.toFixed(3)},${view.cameraY.toFixed(3)},`
    + `${view.span.toFixed(3)}`;
}

/** Adaptive peak-scan spacing aligned to the terrain texel grid. */
export function peakScanStep(land: LandUse, span: number): number {
  const target = Math.max(1, span / 160);
  return Math.max(land.texel,
    Math.ceil(target / land.texel) * land.texel);
}

/** Fast bilinear sampler over the shared raw height texels. */
function rawHeightSampler(land: LandUse): (x: number, y: number) => number {
  const data = land.heightsOf();
  const size = Math.round(Math.sqrt(data.length));
  const mask = size - 1;
  const texel = land.texel;
  return (x: number, y: number): number => {
    const gx = x / texel - 0.5;
    const gy = y / texel - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const fx = gx - ix;
    const fy = gy - iy;
    const x0 = ix & mask;
    const x1 = (x0 + 1) & mask;
    const y0 = iy & mask;
    const y1 = (y0 + 1) & mask;
    const h00 = data[y0 * size + x0]!;
    const h10 = data[y0 * size + x1]!;
    const h01 = data[y1 * size + x0]!;
    const h11 = data[y1 * size + x1]!;
    const a = h00 + (h10 - h00) * fx;
    const b = h01 + (h11 - h01) * fx;
    return a + (b - a) * fy;
  };
}

/** Spatial clustering radius for nearby peaks (adaptive to map zoom). */
export function peakClusterRadius(view: MapView): number {
  return Math.max(250, Math.min(900, view.span / 5));
}

/** Deterministic k-means clustering of nearby peaks; each cluster keeps
 *  only its highest peak. */
export function clusterPeaksKMeans(
  peaks: readonly MapPeak[],
  radiusM: number,
  maxIterations: number = 16,
): MapPeak[] {
  if (peaks.length === 0) return [];
  const sorted = [...peaks].sort((a, b) =>
    b.height - a.height || a.x - b.x || a.y - b.y);
  const centers: { x: number; y: number }[] = [];
  const minDist = Math.max(1, radiusM);
  for (const peak of sorted) {
    if (centers.every((center) =>
      Math.hypot(center.x - peak.x, center.y - peak.y) > minDist)) {
      centers.push({ x: peak.x, y: peak.y });
    }
  }
  let assignments = new Int32Array(sorted.length).fill(-1);
  for (let iter = 0; iter < maxIterations; iter++) {
    let changed = false;
    for (let i = 0; i < sorted.length; i++) {
      const peak = sorted[i]!;
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < centers.length; c++) {
        const center = centers[c]!;
        const dist = (center.x - peak.x) ** 2 + (center.y - peak.y) ** 2;
        if (dist < bestDist) {
          bestDist = dist;
          best = c;
        }
      }
      if (assignments[i] !== best) {
        assignments[i] = best;
        changed = true;
      }
    }
    const sums = centers.map(() => ({ x: 0, y: 0, n: 0 }));
    for (let i = 0; i < sorted.length; i++) {
      const peak = sorted[i]!;
      const sum = sums[assignments[i]!]!;
      sum.x += peak.x;
      sum.y += peak.y;
      sum.n += 1;
    }
    for (let c = 0; c < centers.length; c++) {
      const sum = sums[c]!;
      if (sum.n > 0) {
        centers[c] = { x: sum.x / sum.n, y: sum.y / sum.n };
      }
    }
    if (!changed) break;
  }
  const bestByCluster = new Map<number, MapPeak>();
  for (let i = 0; i < sorted.length; i++) {
    const cluster = assignments[i]!;
    const current = bestByCluster.get(cluster);
    const peak = sorted[i]!;
    if (current === undefined || peak.height > current.height) {
      bestByCluster.set(cluster, peak);
    }
  }
  return [...bestByCluster.values()]
    .sort((a, b) => b.height - a.height || a.x - b.x || a.y - b.y)
    .slice(0, MAX_PEAK_MARKERS);
}

/** Fast adaptive grid step keeping peak sampling to a few thousand cells. */
export function peakGridStep(land: LandUse, view: MapView,
                             marginM: number): number {
  const bounds = mapWorldBounds(view);
  const w = bounds.xMax - bounds.xMin + 2 * marginM;
  const h = bounds.yMax - bounds.yMin + 2 * marginM;
  const desired = Math.sqrt(Math.max(1, w * h) / 2048);
  return Math.max(land.texel,
    Math.ceil(desired / land.texel) * land.texel);
}

/** Deterministic local elevation maxima above the high-peak threshold,
 *  filtered to >= 200 ft topographic prominence, k-means clustered so a
 *  nearby group contributes only its highest peak. Prominence is computed
 *  in one descending union-find sweep over a coarse height grid. */
export function findHighPeaks(land: LandUse, view: MapView,
                              thresholdM: number = PEAK_THRESHOLD_M,
                              stepM?: number): MapPeak[] {
  const bounds = mapWorldBounds(view);
  let margin = Math.max(land.texel * 2,
    Math.min(1200, view.span * 0.5));
  const step = Math.max(1e-3, stepM ?? peakGridStep(land, view, margin));
  margin = Math.max(margin, step * 2);
  const x0 = Math.floor((bounds.xMin - margin) / step) * step;
  const y0 = Math.floor((bounds.yMin - margin) / step) * step;
  const nx = Math.ceil((bounds.xMax + margin - x0) / step) + 1;
  const ny = Math.ceil((bounds.yMax + margin - y0) / step) + 1;
  const n = nx * ny;
  const grid = new Float32Array(n);
  let minHeight = Infinity;
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const h = land.heightAt(x0 + ix * step, y0 + iy * step);
      grid[iy * nx + ix] = h;
      if (h < minHeight) minHeight = h;
    }
  }
  const inside = (idx: number): boolean => {
    const ix = idx % nx;
    const iy = Math.floor(idx / nx);
    const x = x0 + ix * step;
    const y = y0 + iy * step;
    return x >= bounds.xMin && x <= bounds.xMax
      && y >= bounds.yMin && y <= bounds.yMax;
  };
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((a, b) => grid[b]! - grid[a]! || a - b);
  const parent = new Int32Array(n).fill(-1);
  const active = new Uint8Array(n);
  const peak = new Int32Array(n).fill(-1);
  const found: MapPeak[] = [];
  const find = (a: number): number => {
    let r = a;
    while (parent[r] !== r) r = parent[r]!;
    let x = a;
    while (parent[x] !== r) {
      const next = parent[x]!;
      parent[x] = r;
      x = next;
    }
    return r;
  };
  const betterPeak = (a: number, b: number): number => {
    if (a < 0) return b;
    if (b < 0) return a;
    const ha = grid[a]!;
    const hb = grid[b]!;
    if (ha !== hb) return ha > hb ? a : b;
    const ia = inside(a);
    const ib = inside(b);
    if (ia !== ib) return ia ? a : b;
    return a < b ? a : b;
  };
  const record = (idx: number, prominence: number): void => {
    if (!inside(idx)) return;
    const height = grid[idx]!;
    if (height < thresholdM || prominence < PEAK_MIN_PROMINENCE_M) return;
    const ix = idx % nx;
    const iy = Math.floor(idx / nx);
    found.push({ x: x0 + ix * step, y: y0 + iy * step,
      height, prominence });
  };
  const union = (a: number, b: number, level: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) return;
    const pa = peak[ra]!;
    const pb = peak[rb]!;
    const winner = betterPeak(pa, pb);
    const loser = winner === pa ? pb : pa;
    if (loser >= 0 && loser !== winner) {
      record(loser, grid[loser]! - level);
    }
    parent[rb] = ra;
    peak[ra] = winner;
  };
  for (let k = 0; k < n; k++) {
    const idx = order[k]!;
    active[idx] = 1;
    parent[idx] = idx;
    peak[idx] = idx;
    const ix = idx % nx;
    const iy = Math.floor(idx / nx);
    const level = grid[idx]!;
    for (let dy = -1; dy <= 1; dy++) {
      const y = iy + dy;
      if (y < 0 || y >= ny) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const x = ix + dx;
        if (x < 0 || x >= nx) continue;
        const ni = y * nx + x;
        if (active[ni] === 1) union(idx, ni, level);
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (parent[i] === i && peak[i]! >= 0) {
      const p = peak[i]!;
      record(p, grid[p]! - minHeight);
    }
  }
  found.sort((a, b) => b.height - a.height
    || a.x - b.x || a.y - b.y);
  return clusterPeaksKMeans(found, peakClusterRadius(view));
}

/** Draw the high-peak triangle markers on the live map canvas. */
export function drawPeakTriangles(
  ctx: CanvasRenderingContext2D,
  peaks: readonly MapPeak[],
  sx: (y: number) => number,
  sy: (x: number) => number,
): void {
  ctx.save();
  ctx.fillStyle = "#ffd166";
  ctx.strokeStyle = "#1b1b1b";
  ctx.lineWidth = 1;
  for (const peak of peaks) {
    const px = sx(peak.y);
    const py = sy(peak.x);
    ctx.beginPath();
    ctx.moveTo(px, py - 5.5);
    ctx.lineTo(px - 5, py + 4);
    ctx.lineTo(px + 5, py + 4);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

/** Sample the terrain height field into an RGBA raster + high peaks. */
export function renderTerrainMap(
  mode: Exclude<MapMode, "grid">,
  land: LandUse,
  view: MapView,
  options: { readonly peaks?: boolean } = {},
): TerrainMapFrame {
  const rw = Math.max(1, Math.round(view.pixelWidth ?? view.width));
  const rh = Math.max(1, Math.round(view.pixelHeight ?? view.height));
  if (view.width <= 0 || view.height <= 0) {
    return { width: rw, height: rh, pixels: new Uint8ClampedArray(rw * rh * 4),
      peaks: [] };
  }
  const scale = view.width / Math.max(1e-6, view.span);
  const pixels = new Uint8ClampedArray(rw * rh * 4);
  const gw = rw + 1;
  const gh = rh + 1;
  const heights = new Float32Array(gw * gh);
  const heightAt = rawHeightSampler(land);
  const cssToX = (cssY: number): number =>
    view.cameraX + (view.height / 2 - cssY) / scale;
  const cssToY = (cssX: number): number =>
    view.cameraY + (view.width / 2 - cssX) / scale;
  for (let iy = 0; iy < gh; iy++) {
    const cssY = (iy / rh) * view.height;
    const wx = cssToX(cssY);
    for (let ix = 0; ix < gw; ix++) {
      const cssX = (ix / rw) * view.width;
      heights[iy * gw + ix] = heightAt(wx, cssToY(cssX));
    }
  }
  const dxWorld = (view.height / rh) / scale;
  const dyWorld = (view.width / rw) / scale;
  const light: Rgb = [-0.45, 0.5, 0.74];
  const lightLen = Math.hypot(light[0], light[1], light[2]);
  const lx = light[0] / lightLen;
  const ly = light[1] / lightLen;
  const lz = light[2] / lightLen;
  for (let iy = 0; iy < rh; iy++) {
    for (let ix = 0; ix < rw; ix++) {
      const i00 = iy * gw + ix;
      const h00 = heights[i00]!;
      const h10 = heights[i00 + 1]!;
      const h01 = heights[i00 + gw]!;
      const h11 = heights[i00 + gw + 1]!;
      const h = (h00 + h10 + h01 + h11) * 0.25;
      const top = (h00 + h10) * 0.5;
      const bottom = (h01 + h11) * 0.5;
      const left = (h00 + h01) * 0.5;
      const right = (h10 + h11) * 0.5;
      const gx = (top - bottom) / Math.max(1e-6, dxWorld);
      const gy = (left - right) / Math.max(1e-6, dyWorld);
      const nLen = Math.hypot(gx, gy, 1.0);
      const dot = (-gx * lx - gy * ly + lz) / nLen;
      const shade = Math.max(0.55, Math.min(1.3, 0.72 + 0.45 * dot));
      const crossing = contourCrossing(h00, h10, h01, h11);
      const level = contourLevel(h00, h10, h01, h11);
      const index = crossing && level > 0
        && level % INDEX_CONTOUR_EVERY === 0;
      const t = Math.max(0, Math.min(1, h / TERRAIN_MAX));
      const lutIndex = Math.round(t * (RAMP_LUT_SIZE - 1)) * 3;
      let r: number;
      let g: number;
      let b: number;
      if (mode === "topographic") {
        const lut = TOPOGRAPHIC_LUT;
        const factor = Math.max(0.45, Math.min(1.35, shade));
        r = lut[lutIndex]! * factor;
        g = lut[lutIndex + 1]! * factor;
        b = lut[lutIndex + 2]! * factor;
        if (crossing) {
          const amount = index ? 0.78 : 0.52;
          const target = index ? TOPO_INDEX_RGB : TOPO_CONTOUR_RGB;
          r += (target[0] - r) * amount;
          g += (target[1] - g) * amount;
          b += (target[2] - b) * amount;
        }
      } else {
        const lut = HYPSOMETRIC_LUT;
        const relief = Math.max(0.78, Math.min(1.18, 0.84 + 0.22 * shade));
        r = lut[lutIndex]! * relief;
        g = lut[lutIndex + 1]! * relief;
        b = lut[lutIndex + 2]! * relief;
        if (crossing) {
          const amount = index ? 0.42 : 0.20;
          const target = index ? HYPSO_INDEX_RGB : HYPSO_CONTOUR_RGB;
          r += (target[0] - r) * amount;
          g += (target[1] - g) * amount;
          b += (target[2] - b) * amount;
        }
      }
      const offset = (iy * rw + ix) * 4;
      pixels[offset] = Math.round(Math.max(0, Math.min(255, r)));
      pixels[offset + 1] = Math.round(Math.max(0, Math.min(255, g)));
      pixels[offset + 2] = Math.round(Math.max(0, Math.min(255, b)));
      pixels[offset + 3] = 255;
    }
  }
  return {
    width: rw,
    height: rh,
    pixels,
    peaks: options.peaks === false ? [] : findHighPeaks(land, view),
  };
}
