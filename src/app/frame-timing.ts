/**
 * Frame timing trace for the plots panel: one sample per rendered frame,
 * recording the main-thread render time and the wait/sleep time before it.
 */
export interface FrameTimingSample {
  readonly renderMs: number;
  readonly sleepMs: number;
  readonly errorCount: number;
}

/** Six hundred rendered frames (20 s at 30 FPS, 10 s at 60 FPS). */
export const FRAME_TIMING_CAPACITY = 600;

export class FrameTimingTrace {
  private samples_: FrameTimingSample[] = [];

  constructor(readonly capacity: number = FRAME_TIMING_CAPACITY) {}

  sample(renderMs: number, sleepMs: number, errorCount: number = 0): void {
    const render = Number.isFinite(renderMs) ? Math.max(0, renderMs) : 0;
    const sleep = Number.isFinite(sleepMs) ? Math.max(0, sleepMs) : 0;
    const errors = Number.isFinite(errorCount)
      ? Math.max(0, Math.floor(errorCount)) : 0;
    this.samples_.push({ renderMs: render, sleepMs: sleep,
      errorCount: errors });
    if (this.samples_.length > this.capacity) {
      this.samples_.shift();
    }
  }

  clear(): void {
    this.samples_ = [];
  }

  get samples(): readonly FrameTimingSample[] {
    return this.samples_;
  }
}
