/**
 * Flare Renderer Worker — CPU geometry/strength/terrain-occlusion pass.
 * Ray-traces the terrain for sun visibility, computes flare geometry and
 * publishes half-float GPU component records into its own ring buffer at
 * the configured rate (max(100 Hz, selected FPS)). The main thread only
 * uploads and draws the components.
 */
import {
  FlareVisibilityEma, flareRayStrength, flareTintFor, lensFlareGeometry,
  lensFlareStrength, sampleSunVisibility, terrainRayBlocked,
  type FlareVec3, type SmoothedSunVisibility,
} from "./lens-flare.js";
import {
  projectDirectionToPanel, worldToEye,
} from "./windshield-projection.js";
import {
  FLARE_MAX_COMPONENTS, encodeFlareComponents,
} from "./flare-components.js";
import { FLARE_WORKER_FPS, SharedFlareRing } from "./flare-ring.js";
import { buildFlareComponents } from "./flare-render.js";
import { commonNowMs } from "./shared-ring.js";
import type { FlareRenderParams } from "./flare-types.js";

export type { FlareRenderParams } from "./flare-types.js";

export interface FlareInitMessage {
  readonly type: "init";
  readonly flareSab: SharedArrayBuffer;
  readonly heights: Float32Array;
  readonly size: number;
  readonly texel: number;
  readonly rateHz?: number;
}

export type FlareCommand =
  | { readonly type: "flare"; readonly params: FlareRenderParams | null }
  | { readonly type: "rate"; readonly rateHz: number }
  | { readonly type: "stop" };

export type FlareWorkerOut =
  | { readonly type: "ready" }
  | { readonly type: "error"; readonly message: string };

const ctx = self as unknown as {
  postMessage(message: FlareWorkerOut): void;
  onmessage: ((event: MessageEvent) => void) | null;
};

let rateHz = FLARE_WORKER_FPS;
let ring: SharedFlareRing | null = null;
let heights: Float32Array | null = null;
let terrainSize = 512;
let terrainTexel = 16;
let lastError: string | null = null;
let latestParams: FlareRenderParams | null = null;
let timer: ReturnType<typeof setInterval> | null = null;
const visibilityEma = new FlareVisibilityEma();
let lastVisibilityMs: number | null = null;

function nowMs(): number {
  return globalThis.performance?.now?.() ?? Date.now();
}

function terrainHeightAt(x: number, y: number): number {
  if (heights === null) {
    return 0;
  }
  const size = terrainSize;
  const texel = terrainTexel;
  const period = size * texel;
  const wx = x - Math.floor(x / period) * period;
  const wy = y - Math.floor(y / period) * period;
  const gx = wx / texel - 0.5;
  const gy = wy / texel - 0.5;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const sx = gx - ix;
  const sy = gy - iy;
  const fx = sx * sx * (3 - 2 * sx);
  const fy = sy * sy * (3 - 2 * sy);
  const wrap = (v: number): number => ((v % size) + size) % size;
  const x0 = wrap(ix);
  const x1 = wrap(ix + 1);
  const y0 = wrap(iy);
  const y1 = wrap(iy + 1);
  const h00 = heights[y0 * size + x0]!;
  const h10 = heights[y0 * size + x1]!;
  const h01 = heights[y1 * size + x0]!;
  const h11 = heights[y1 * size + x1]!;
  const a = h00 + (h10 - h00) * fx;
  const b = h01 + (h11 - h01) * fx;
  return a + (b - a) * fy;
}

function sunVisibility(params: FlareRenderParams,
                       nowMs: number): SmoothedSunVisibility {
  const dt = lastVisibilityMs === null
    ? 0 : Math.min(0.1, Math.max(0, (nowMs - lastVisibilityMs) / 1000));
  lastVisibilityMs = nowMs;
  const sample = params.mode === "none" || params.brightness <= 0.001
    ? { centerHit: false, edgeHits: 0, scale: 0,
        center: params.sunDir as FlareVec3 }
    : sampleSunVisibility(params.eye, params.sunDir, params.discSize,
      (origin, dir) => terrainRayBlocked(origin, dir, terrainHeightAt));
  return visibilityEma.update(sample, dt);
}

function publish(nowMs: number, sunX: number, sunY: number,
                 components: ReturnType<typeof buildFlareComponents>): void {
  if (ring === null) {
    return;
  }
  const count = Math.min(components.length, FLARE_MAX_COMPONENTS);
  ring.publish(nowMs, sunX, sunY, count, (bytes) => {
    encodeFlareComponents(components, bytes);
  });
}

function renderLatest(): void {
  if (latestParams === null || ring === null) {
    return;
  }
  const start = nowMs();
  const params = latestParams;
  const now = commonNowMs();
  if (!params.active) {
    publish(now, 0, 0, []);
    ring.publishPumpMs(nowMs() - start);
    return;
  }
  const visibility = sunVisibility(params, now);
  const align = Math.max(0, params.eyeAxes.forward[0] * params.sunDir[0]
    + params.eyeAxes.forward[1] * params.sunDir[1]
    + params.eyeAxes.forward[2] * params.sunDir[2]);
  let sunX = 0;
  let sunY = 0;
  let components: ReturnType<typeof buildFlareComponents> = [];
  if (params.mode !== "none" && visibility.centerHit
      && visibility.scale > 0 && align > 0.05) {
    const strength = lensFlareStrength(align, params.discSize,
      params.exposure, params.brightness, params.boost)
      * flareRayStrength(visibility.centerHit, visibility.edgeHits);
    if (strength > 0) {
      const dirEye = worldToEye(params.eyeAxes, params.sunDir);
      const panel = projectDirectionToPanel(dirEye, params.layout);
      if (panel !== null) {
        sunX = panel[0];
        sunY = panel[1];
        const geometry = lensFlareGeometry(params.mode,
          panel[0], panel[1], params.layout.viewWidth,
          params.layout.viewHeight, 1.0, visibility.scale,
          params.layout.focal, params.layout.viewHeight * 0.5,
          params.rollRad);
        if (geometry !== null) {
          const tint = flareTintFor(params.mode, params.sunTint);
          components = buildFlareComponents(geometry, tint, strength);
        }
      }
    }
  }
  publish(now, sunX, sunY, components);
  ring.publishPumpMs(nowMs() - start);
}

function restartTimer(): void {
  if (timer !== null) {
    clearInterval(timer);
    timer = null;
  }
  timer = setInterval(renderLatest, 1000 / rateHz);
}

function handleInit(message: FlareInitMessage): void {
  ring = new SharedFlareRing(message.flareSab);
  heights = message.heights;
  terrainSize = message.size;
  terrainTexel = message.texel;
  if (message.rateHz !== undefined) {
    setRateHz(message.rateHz);
  }
  ctx.postMessage({ type: "ready" });
  restartTimer();
}

function setRateHz(next: number): void {
  rateHz = Number.isFinite(next) && next > 0
    ? next : FLARE_WORKER_FPS;
  if (timer !== null) {
    restartTimer();
  }
}

ctx.onmessage = (event: MessageEvent) => {
  try {
    const data = event.data as FlareInitMessage | FlareCommand;
    if (data.type === "init") {
      handleInit(data);
    } else if (data.type === "flare") {
      latestParams = data.params;
    } else if (data.type === "rate") {
      setRateHz(data.rateHz);
    } else if (data.type === "stop") {
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
      latestParams = null;
    }
  } catch (error) {
    const message = error instanceof Error
      ? error.stack ?? error.message : String(error);
    if (message !== lastError) {
      lastError = message;
      ctx.postMessage({ type: "error", message });
    }
  }
};
