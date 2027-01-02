/**
 * L-Systems Worker — dedicated Web Worker that performs the CPU-side
 * near-field flora synthesis (trees, grass, boulders) off the render thread.
 *
 * On init it builds the deterministic tree template cache:
 *   seed bucket (0..10) -> 10 LOD levels (depth 1..10)
 * so trees share one of 11 cached shapes instead of growing a fresh
 * L-system per tree. Requests carry the camera position and terrain
 * feature flags; replies transfer packed instance buffers ready for GPU
 * upload.
 */
import {
  buildTreeTemplateCache, floraFieldFromTextures, generateFloraDetail,
  packFloraDetail, type FloraField, type FloraFieldData,
  type TreeTemplateCache,
} from "../../imperfect-graphics/src/kernels/flora-detail.js";

export type LSystemsWorldData = Omit<
  FloraFieldData, "heightAt" | "hexTerrain" | "erosion">;

export interface LSystemsInitMessage {
  readonly type: "init";
  readonly data: LSystemsWorldData;
}

export interface LSystemsGenerateMessage {
  readonly type: "generate";
  readonly seq: number;
  readonly camX: number;
  readonly camY: number;
  readonly hexTerrain: boolean;
  readonly erosion: boolean;
}

export interface LSystemsStopMessage {
  readonly type: "stop";
}

export type LSystemsCommand =
  | LSystemsInitMessage
  | LSystemsGenerateMessage
  | LSystemsStopMessage;

export type LSystemsWorkerOut =
  | { readonly type: "ready" }
  | { readonly type: "error"; readonly message: string }
  | {
    readonly type: "detail";
    readonly seq: number;
    readonly camX: number;
    readonly camY: number;
    readonly renderMs: number;
    readonly branches: Float32Array;
    readonly leaves: Float32Array;
    readonly grass: Float32Array;
    readonly rocks: Float32Array;
  };

const ctx = self as unknown as {
  postMessage(message: LSystemsWorkerOut, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent) => void) | null;
};

let worldData: LSystemsWorldData | null = null;
let templates: TreeTemplateCache | null = null;
let field: FloraField | null = null;
let fieldHex: boolean | null = null;
let fieldErosion: boolean | null = null;
let lastError: string | null = null;

function fieldFor(hexTerrain: boolean, erosion: boolean): FloraField {
  if (worldData === null) {
    throw new Error("L-Systems Worker: not initialised");
  }
  if (field === null || fieldHex !== hexTerrain
      || fieldErosion !== erosion) {
    field = floraFieldFromTextures({
      ...worldData,
      hexTerrain,
      erosion,
    });
    fieldHex = hexTerrain;
    fieldErosion = erosion;
  }
  return field;
}

function handleInit(message: LSystemsInitMessage): void {
  worldData = message.data;
  templates = buildTreeTemplateCache();
  field = null;
  fieldHex = null;
  fieldErosion = null;
  ctx.postMessage({ type: "ready" });
}

function pumpNowMs(): number {
  return globalThis.performance?.now?.() ?? Date.now();
}

function handleGenerate(message: LSystemsGenerateMessage): void {
  if (templates === null) {
    throw new Error("L-Systems Worker: cache not built");
  }
  const start = pumpNowMs();
  const frame = generateFloraDetail(
    fieldFor(message.hexTerrain, message.erosion),
    message.camX, message.camY, undefined, templates);
  const buffers = packFloraDetail(frame);
  const renderMs = Math.max(0, pumpNowMs() - start);
  ctx.postMessage({
    type: "detail",
    seq: message.seq,
    camX: message.camX,
    camY: message.camY,
    renderMs,
    branches: buffers.branches,
    leaves: buffers.leaves,
    grass: buffers.grass,
    rocks: buffers.rocks,
  }, [
    buffers.branches.buffer,
    buffers.leaves.buffer,
    buffers.grass.buffer,
    buffers.rocks.buffer,
  ]);
}

function reportError(error: unknown): void {
  const message = error instanceof Error
    ? error.stack ?? error.message : String(error);
  if (message !== lastError) {
    lastError = message;
    ctx.postMessage({ type: "error", message });
  }
}

ctx.onmessage = (event: MessageEvent) => {
  try {
    const data = event.data as LSystemsCommand;
    if (data.type === "init") {
      handleInit(data);
    } else if (data.type === "generate") {
      handleGenerate(data);
    }
  } catch (error) {
    reportError(error);
  }
};
