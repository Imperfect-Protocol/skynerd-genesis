/**
 * Frame timing trace for the plots panel: one sample per rendered frame,
 * recording the main-thread render time and the wait/sleep time before it.
 */
export interface FrameTimingSample {
  readonly renderMs: number;
  readonly sleepMs: number;
  readonly errorCount: number;
  /** Last Physics Thread pump duration, milliseconds. */
  readonly physicsPumpMs?: number;
  /** Last Water CFD Worker pump duration, milliseconds. */
  readonly waterPumpMs?: number;
  /** Last L-Systems Worker generate duration, milliseconds. */
  readonly lsystemsPumpMs?: number;
  /** Last Flare Renderer Worker CPU pass duration, milliseconds. */
  readonly lensPumpMs?: number;
}

/** Six hundred rendered frames (20 s at 30 FPS, 10 s at 60 FPS). */
export const FRAME_TIMING_CAPACITY = 600;

export class FrameTimingTrace {
  private samples_: FrameTimingSample[] = [];
  private physicsPumpMs = 0;
  private waterPumpMs = 0;
  private lsystemsPumpMs = 0;
  private lensPumpMs = 0;

  constructor(readonly capacity: number = FRAME_TIMING_CAPACITY) {}

  /** Latest worker pump durations sampled into each rendered frame. */
  setWorkerTimings(physicsPumpMs: number, waterPumpMs: number,
                   lsystemsPumpMs: number = 0,
                   lensPumpMs: number = 0): void {
    this.physicsPumpMs = Number.isFinite(physicsPumpMs)
      ? Math.max(0, physicsPumpMs) : 0;
    this.waterPumpMs = Number.isFinite(waterPumpMs)
      ? Math.max(0, waterPumpMs) : 0;
    this.lsystemsPumpMs = Number.isFinite(lsystemsPumpMs)
      ? Math.max(0, lsystemsPumpMs) : 0;
    this.lensPumpMs = Number.isFinite(lensPumpMs)
      ? Math.max(0, lensPumpMs) : 0;
  }

  sample(renderMs: number, sleepMs: number, errorCount: number = 0): void {
    const render = Number.isFinite(renderMs) ? Math.max(0, renderMs) : 0;
    const sleep = Number.isFinite(sleepMs) ? Math.max(0, sleepMs) : 0;
    const errors = Number.isFinite(errorCount)
      ? Math.max(0, Math.floor(errorCount)) : 0;
    this.samples_.push({ renderMs: render, sleepMs: sleep,
      errorCount: errors,
      physicsPumpMs: this.physicsPumpMs,
      waterPumpMs: this.waterPumpMs,
      lsystemsPumpMs: this.lsystemsPumpMs,
      lensPumpMs: this.lensPumpMs });
    if (this.samples_.length > this.capacity) {
      this.samples_.shift();
    }
  }

  clear(): void {
    this.samples_ = [];
    this.physicsPumpMs = 0;
    this.waterPumpMs = 0;
    this.lsystemsPumpMs = 0;
    this.lensPumpMs = 0;
  }

  get samples(): readonly FrameTimingSample[] {
    return this.samples_;
  }
}
