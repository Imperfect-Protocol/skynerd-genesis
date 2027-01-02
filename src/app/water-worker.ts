/**
 * T45 Water CFD Thread: a dedicated Web Worker (separate from the physics
 * worker) that advances the close-range water tile simulation and publishes
 * the next water heightmap into its own SharedArrayBuffer ring buffer.
 * The main thread only consumes the next map and renders it.
 */
import {
  WATER_STEP_SECONDS, WaterTileSimulation, type WaterTerrainData,
} from "../../imperfect-graphics/src/kernels/water-tiles.js";
import { SharedWaterMapRing } from "./water-ring.js";
import { commonNowMs } from "./shared-ring.js";

const WATER_TICK_MS = WATER_STEP_SECONDS * 1000;

export interface WaterInitMessage {
  readonly type: "init";
  readonly waterSab: SharedArrayBuffer;
  readonly heights: Float32Array;
  readonly smooth: Uint8Array;
  readonly depths: Uint8Array;
  readonly size: number;
  readonly texel: number;
}

export type WaterCommand =
  | { type: "camera"; x: number; y: number; nearHalf: number }
  | { type: "pump" }
  | { type: "stop" };

export type WaterWorkerOut =
  | { type: "ready" }
  | { type: "error"; message: string };

const ctx = self as unknown as {
  postMessage(message: WaterWorkerOut): void;
  onmessage: ((event: MessageEvent) => void) | null;
};

let ring: SharedWaterMapRing | null = null;
let sim: WaterTileSimulation | null = null;
let camX = 0;
let camY = 0;
let nearHalf = 0;
let timer: ReturnType<typeof setInterval> | null = null;
let lastError: string | null = null;

function publish(nowMs: number): void {
  if (ring === null || sim === null) {
    return;
  }
  ring.publishMap(nowMs, (payload) => {
    sim!.packWaterMap(payload, 0);
  });
}

function pump(): void {
  if (ring === null || sim === null) {
    return;
  }
  const nowMs = commonNowMs();
  sim.update(camX, camY, nearHalf, nowMs / 1000);
  publish(nowMs);
}

function pumpNowMs(): number {
  return globalThis.performance?.now?.() ?? Date.now();
}

function safePump(): void {
  const start = pumpNowMs();
  try {
    pump();
  } catch (error) {
    const message = error instanceof Error
      ? error.stack ?? error.message : String(error);
    if (message !== lastError) {
      lastError = message;
      ctx.postMessage({ type: "error", message });
    }
  } finally {
    ring?.publishPumpMs(Math.max(0, pumpNowMs() - start));
  }
}

function handleInit(message: WaterInitMessage): void {
  ring = new SharedWaterMapRing(message.waterSab);
  const data: WaterTerrainData = {
    heights: message.heights,
    smooth: message.smooth,
    depths: message.depths,
    size: message.size,
    texel: message.texel,
  };
  sim = new WaterTileSimulation(data);
  publish(commonNowMs());
  ctx.postMessage({ type: "ready" });
  if (timer !== null) {
    clearInterval(timer);
  }
  timer = setInterval(safePump, WATER_TICK_MS);
}

function handleCommand(command: WaterCommand): void {
  switch (command.type) {
    case "camera":
      camX = command.x;
      camY = command.y;
      nearHalf = command.nearHalf;
      break;
    case "pump":
      safePump();
      break;
    case "stop":
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
      break;
  }
}

ctx.onmessage = (event: MessageEvent) => {
  try {
    const data = event.data as WaterInitMessage | WaterCommand;
    if (data.type === "init") {
      handleInit(data);
    } else {
      handleCommand(data);
    }
  } catch (error) {
    ctx.postMessage({
      type: "error",
      message: error instanceof Error ? error.stack ?? error.message
        : String(error),
    });
  }
};
