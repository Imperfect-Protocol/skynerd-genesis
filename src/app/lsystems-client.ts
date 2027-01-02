/**
 * Render-thread side of the L-Systems Worker: owns the worker handle,
 * sends throttled camera/flags requests, and hands transferred packed
 * detail buffers to the GPU renderer(s).
 */
import type { FloraDetailBuffers } from "imperfect-graphics";
import { commonNowMs } from "./shared-ring.js";
import type {
  LSystemsCommand, LSystemsGenerateMessage, LSystemsInitMessage,
  LSystemsWorldData, LSystemsWorkerOut,
} from "./lsystems-worker.js";

export interface LSystemsClientOptions {
  readonly data: LSystemsWorldData;
  readonly onDetail: (buffers: FloraDetailBuffers) => void;
  readonly onError?: (message: string) => void;
}

const UPDATE_MS = 100;

interface CameraRequest {
  readonly camX: number;
  readonly camY: number;
  readonly hexTerrain: boolean;
  readonly erosion: boolean;
}

export class LSystemsClient {
  private worker: Worker | null = null;
  private running = false;
  private workerReady = false;
  private pending = false;
  private seq = 0;
  private lastPostMs = -Infinity;
  private latest: CameraRequest | null = null;
  private lastSent: CameraRequest | null = null;
  private workerError: string | null = null;
  private lastRenderMs = 0;
  private latestDetail: FloraDetailBuffers | null = null;

  constructor(private readonly options: LSystemsClientOptions) {}

  get isRunning(): boolean {
    return this.running;
  }

  /** Duration of the last L-Systems Worker generate pass, milliseconds. */
  get renderMs(): number {
    return this.lastRenderMs;
  }

  /** Last generated detail buffers; reused until a newer result arrives. */
  get detail(): FloraDetailBuffers | null {
    return this.latestDetail;
  }

  setEnabled(enabled: boolean): void {
    if (enabled) {
      this.start();
    } else {
      this.stop();
    }
  }

  start(): void {
    if (this.running) {
      return;
    }
    this.running = true;
    this.workerReady = false;
    this.pending = false;
    this.workerError = null;
    this.seq = 0;
    this.lastPostMs = -Infinity;
    this.latest = null;
    this.lastSent = null;
    this.lastRenderMs = 0;
    this.latestDetail = null;
    const worker = new Worker(new URL("./lsystems-worker.js", import.meta.url),
      { type: "module" });
    this.worker = worker;
    worker.onerror = (event: ErrorEvent) => {
      const message = event.message || "worker error";
      this.fail(message);
    };
    worker.onmessage = (event: MessageEvent) => {
      const message = event.data as LSystemsWorkerOut;
      if (message.type === "ready") {
        this.workerReady = true;
        this.pump(true);
      } else if (message.type === "detail") {
        this.pending = false;
        this.lastRenderMs = Number.isFinite(message.renderMs)
          ? Math.max(0, message.renderMs) : 0;
        this.latestDetail = {
          branches: message.branches,
          leaves: message.leaves,
          grass: message.grass,
          rocks: message.rocks,
        };
        this.options.onDetail(this.latestDetail);
        this.pump(false);
      } else if (message.type === "error") {
        this.fail(message.message);
      }
    };
    const init: LSystemsInitMessage = {
      type: "init",
      data: this.options.data,
    };
    worker.postMessage(init);
  }

  stop(): void {
    if (!this.running) {
      return;
    }
    this.running = false;
    this.workerReady = false;
    this.pending = false;
    const worker = this.worker;
    this.worker = null;
    if (worker !== null) {
      const command: LSystemsCommand = { type: "stop" };
      worker.postMessage(command);
      worker.terminate();
    }
  }

  setCamera(camX: number, camY: number,
            hexTerrain: boolean, erosion: boolean): void {
    this.latest = { camX, camY, hexTerrain, erosion };
    this.pump(false);
  }

  private fail(message: string): void {
    this.workerError = message;
    this.running = false;
    this.workerReady = false;
    this.pending = false;
    const worker = this.worker;
    this.worker = null;
    if (worker !== null) {
      worker.terminate();
    }
    const sink = (globalThis as {
      console?: { error?: (...args: unknown[]) => void };
    }).console;
    sink?.error?.("L-Systems Worker error:", message);
    this.options.onError?.(message);
  }

  private pump(force: boolean): void {
    // Never blocks: if the worker is still busy, the renderer keeps the
    // last detail buffers and the latest camera request waits here.
    if (!this.running || !this.workerReady || this.worker === null
        || this.pending || this.latest === null) {
      return;
    }
    const request = this.latest;
    const sent = this.lastSent;
    const changedFlags = sent === null
      || request.hexTerrain !== sent.hexTerrain
      || request.erosion !== sent.erosion;
    const moved = sent === null
      || request.camX !== sent.camX || request.camY !== sent.camY;
    if (!moved && !changedFlags) {
      return;
    }
    const nowMs = commonNowMs();
    if (!force && !changedFlags && nowMs - this.lastPostMs < UPDATE_MS) {
      return;
    }
    this.seq += 1;
    this.pending = true;
    this.lastPostMs = nowMs;
    this.lastSent = { ...request };
    const command: LSystemsGenerateMessage = {
      type: "generate",
      seq: this.seq,
      camX: request.camX,
      camY: request.camY,
      hexTerrain: request.hexTerrain,
      erosion: request.erosion,
    };
    this.worker.postMessage(command);
  }

  get status(): {
    running: boolean; ready: boolean; pending: boolean;
    error: string | null; seq: number; renderMs: number;
  } {
    return {
      running: this.running,
      ready: this.workerReady,
      pending: this.pending,
      error: this.workerError,
      seq: this.seq,
      renderMs: this.lastRenderMs,
    };
  }

  terminate(): void {
    this.stop();
  }
}
