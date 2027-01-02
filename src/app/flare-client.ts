/**
 * Render-thread side of the Flare Renderer Worker: sends camera/sun/layout
 * params at max 25 Hz and picks the next GPU component record set from its
 * ring. No per-pixel flare work happens on the main thread.
 */
import {
  FLARE_WORKER_FPS, SharedFlareRing,
} from "./flare-ring.js";
import { commonNowMs } from "./shared-ring.js";
import type { FlareRenderParams } from "./flare-types.js";
import type {
  FlareCommand, FlareInitMessage,
} from "./flare-worker.js";

export interface FlareClientOptions {
  readonly heights: Float32Array;
  readonly size: number;
  readonly texel: number;
  readonly rateHz?: number;
  readonly onError?: (message: string) => void;
}

export class FlareClient {
  private readonly ring: SharedFlareRing;
  private worker: Worker | null = null;
  private running = false;
  private workerReady = false;
  private workerError: string | null = null;
  private lastPostMs = -Infinity;
  private lastKey = "";
  private rateHz = FLARE_WORKER_FPS;
  private postIntervalMs = 1000 / FLARE_WORKER_FPS;
  private mapCount = 0;
  private lastConsumedSeq = 0;
  private lastComponents: {
    bytes: Uint8Array; count: number; sunX: number; sunY: number; seq: number;
  } | null = null;
  private lastFresh = false;

  constructor(private readonly options: FlareClientOptions) {
    this.ring = SharedFlareRing.create();
    this.setRateHz(options.rateHz ?? FLARE_WORKER_FPS);
    this.start();
  }

  /** Set the worker update rate in Hz (main thread's max(100, FPS cap)). */
  setRateHz(rateHz: number): void {
    const next = Number.isFinite(rateHz) && rateHz > 0
      ? rateHz : FLARE_WORKER_FPS;
    this.rateHz = next;
    this.postIntervalMs = 1000 / next;
    if (this.running && this.worker !== null) {
      const command: FlareCommand = { type: "rate", rateHz: next };
      this.worker.postMessage(command);
    }
  }

  get isRunning(): boolean {
    return this.running;
  }

  /** Duration of the last flare CPU pass, milliseconds. */
  get pumpMs(): number {
    return this.ring.pumpMs;
  }

  get status(): {
    running: boolean; ready: boolean; error: string | null;
    mapCount: number; lastConsumedSeq: number;
    writeSeq: number; readSeq: number;
  } {
    return {
      running: this.running,
      ready: this.workerReady,
      error: this.workerError,
      mapCount: this.mapCount,
      lastConsumedSeq: this.lastConsumedSeq,
      writeSeq: this.ring.writeSeq,
      readSeq: this.ring.readSeq,
    };
  }

  start(): void {
    if (this.running) {
      return;
    }
    this.running = true;
    this.workerReady = false;
    this.workerError = null;
    this.lastPostMs = -Infinity;
    this.lastKey = "";
    this.mapCount = 0;
    this.lastConsumedSeq = 0;
    this.lastComponents = null;
    this.lastFresh = false;
    this.ring.reset();
    const worker = new Worker(new URL("./flare-worker.js", import.meta.url),
      { type: "module" });
    this.worker = worker;
    worker.onerror = (event: ErrorEvent) => {
      this.fail(event.message || "worker error");
    };
    worker.onmessage = (event: MessageEvent) => {
      const message = event.data as {
        type?: string; message?: string;
      };
      if (message.type === "ready") {
        this.workerReady = true;
      } else if (message.type === "error") {
        this.fail(message.message ?? "unknown error");
      }
    };
    const init: FlareInitMessage = {
      type: "init",
      flareSab: this.ring.sab,
      heights: this.options.heights,
      size: this.options.size,
      texel: this.options.texel,
      rateHz: this.rateHz,
    };
    worker.postMessage(init);
  }

  stop(): void {
    if (!this.running) {
      return;
    }
    this.running = false;
    this.workerReady = false;
    this.lastFresh = false;
    const worker = this.worker;
    this.worker = null;
    if (worker !== null) {
      const command: FlareCommand = { type: "stop" };
      worker.postMessage(command);
      worker.terminate();
    }
  }

  private fail(message: string): void {
    this.workerError = message;
    this.running = false;
    this.workerReady = false;
    const worker = this.worker;
    this.worker = null;
    if (worker !== null) {
      worker.terminate();
    }
    const sink = (globalThis as {
      console?: { error?: (...args: unknown[]) => void };
    }).console;
    sink?.error?.("Flare Renderer Worker error:", message);
    this.options.onError?.(message);
  }

  /** Send current flare inputs; null clears the flare. */
  setFlare(params: FlareRenderParams | null): void {
    if (!this.running || this.worker === null) {
      return;
    }
    const nowMs = commonNowMs();
    const key = params === null ? "inactive" : JSON.stringify(params);
    const activeChanged = (key === "inactive") !== (this.lastKey === "inactive");
    if (!activeChanged && key === this.lastKey) {
      return;
    }
    if (!activeChanged && nowMs - this.lastPostMs < this.postIntervalMs) {
      return;
    }
    this.lastPostMs = nowMs;
    this.lastKey = key;
    const message: FlareCommand = { type: "flare", params };
    this.worker.postMessage(message);
  }

  /** Whether the last consume() returned a newly rendered component set. */
  get fresh(): boolean {
    return this.lastFresh;
  }

  /** Pick the next rendered component set, or the last set when caught up. */
  consume(): {
    bytes: Uint8Array; count: number; sunX: number; sunY: number; seq: number;
  } | null {
    if (!this.running) {
      this.lastFresh = false;
      return this.lastComponents;
    }
    const result = this.ring.readNext();
    if (!result.found) {
      this.lastFresh = false;
      return this.lastComponents;
    }
    this.lastComponents = {
      bytes: result.bytes,
      count: result.count,
      sunX: result.sunX,
      sunY: result.sunY,
      seq: result.seq,
    };
    this.lastFresh = true;
    this.lastConsumedSeq = result.seq;
    this.mapCount += 1;
    return this.lastComponents;
  }

  terminate(): void {
    this.stop();
  }
}
