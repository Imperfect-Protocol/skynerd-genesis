/**
 * Render-thread side of the T45 Water CFD Thread: owns the separate water
 * heightmap ring buffer and the optional worker handle. The main thread only
 * sends the camera/near-field window and consumes the next published map.
 */
import { SharedWaterMapRing } from "./water-ring.js";
import { commonNowMs } from "./shared-ring.js";
import type {
  WaterCommand, WaterInitMessage,
} from "./water-worker.js";

export interface WaterClientOptions {
  readonly heights: Float32Array;
  readonly smooth: Uint8Array;
  readonly depths: Uint8Array;
  readonly size: number;
  readonly texel: number;
  readonly rateHz?: number;
}

export class WaterClient {
  private readonly ring: SharedWaterMapRing;
  private worker: Worker | null = null;
  private running = false;
  private workerReady = false;
  private workerError: string | null = null;
  private lastConsumedSeq = 0;
  private mapCount = 0;
  private lastCameraPostMs = -Infinity;
  private lastNearHalf = Number.NaN;
  private lastMap: Float32Array | null = null;
  private lastFresh = false;
  private rateHz = 100;
  private cameraIntervalMs = 10;

  constructor(private readonly options: WaterClientOptions) {
    this.ring = SharedWaterMapRing.create();
    this.setRateHz(options.rateHz ?? 100);
  }

  /** Set the worker update rate in Hz (main thread's max(100, FPS cap)). */
  setRateHz(rateHz: number): void {
    const next = Number.isFinite(rateHz) && rateHz > 0 ? rateHz : 100;
    this.rateHz = next;
    this.cameraIntervalMs = 1000 / next;
    if (this.running && this.worker !== null) {
      const command: WaterCommand = { type: "rate", rateHz: next };
      this.worker.postMessage(command);
    }
  }

  get waterSab(): SharedArrayBuffer {
    return this.ring.sab;
  }

  get isRunning(): boolean {
    return this.running;
  }

  /** Duration of the last Water CFD Worker pump, milliseconds. */
  get pumpMs(): number {
    return this.ring.pumpMs;
  }

  /** Toggle whether the Water CFD Worker runs at all. */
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
    this.workerError = null;
    this.lastConsumedSeq = 0;
    this.mapCount = 0;
    this.lastCameraPostMs = -Infinity;
    this.lastNearHalf = Number.NaN;
    this.lastMap = null;
    this.lastFresh = false;
    this.ring.reset();
    const worker = new Worker(new URL("./water-worker.js", import.meta.url),
      { type: "module" });
    this.worker = worker;
    worker.onerror = (event: ErrorEvent) => {
      const sink = (globalThis as {
        console?: { error?: (...args: unknown[]) => void };
      }).console;
      sink?.error?.("Water CFD Thread failed:", event.message || "worker error");
    };
    worker.onmessage = (event: MessageEvent) => {
      const message = event.data as {
        type?: string; message?: string;
      };
      if (message.type === "ready") {
        this.workerReady = true;
      } else if (message.type === "error") {
        this.workerError = message.message ?? "unknown error";
        const sink = (globalThis as {
          console?: { error?: (...args: unknown[]) => void };
        }).console;
        sink?.error?.("Water CFD Thread error:", message.message);
      }
    };
    const init: WaterInitMessage = {
      type: "init",
      waterSab: this.ring.sab,
      heights: this.options.heights,
      smooth: this.options.smooth,
      depths: this.options.depths,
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
    const worker = this.worker;
    this.worker = null;
    this.lastFresh = false;
    if (worker !== null) {
      const command: WaterCommand = { type: "stop" };
      worker.postMessage(command);
      worker.terminate();
    }
    this.ring.reset();
  }

  setCamera(x: number, y: number, nearHalf: number): void {
    if (!this.running || this.worker === null) {
      return;
    }
    const nowMs = commonNowMs();
    if (nearHalf === this.lastNearHalf
        && nowMs - this.lastCameraPostMs < this.cameraIntervalMs) {
      return;
    }
    this.lastCameraPostMs = nowMs;
    this.lastNearHalf = nearHalf;
    const command: WaterCommand = { type: "camera", x, y, nearHalf };
    this.worker.postMessage(command);
  }

  /** Whether the last consume() returned a newly published map. */
  get fresh(): boolean {
    return this.lastFresh;
  }

  /** Main-thread non-blocking read: newest ring map, or the last map when
   *  the render thread has caught up with the producer. */
  consume(): Float32Array | null {
    if (!this.running) {
      this.lastFresh = false;
      return this.lastMap;
    }
    const result = this.ring.readNext();
    if (!result.found) {
      this.lastFresh = false;
      return this.lastMap;
    }
    this.lastMap = result.map;
    this.lastFresh = true;
    this.lastConsumedSeq = result.seq;
    this.mapCount += 1;
    return result.map;
  }

  get status(): {
    running: boolean; ready: boolean; error: string | null;
    lastConsumedSeq: number; mapCount: number;
    writeSeq: number; readSeq: number;
  } {
    return {
      running: this.running,
      ready: this.workerReady,
      error: this.workerError,
      lastConsumedSeq: this.lastConsumedSeq,
      mapCount: this.mapCount,
      writeSeq: this.ring.writeSeq,
      readSeq: this.ring.readSeq,
    };
  }

  terminate(): void {
    this.stop();
  }
}
