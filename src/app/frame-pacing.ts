/**
 * Pure frame-pacing and fixed-step simulation timing helpers for the main
 * animation loop. Kept DOM-free so Node tests can verify the pacing gate and
 * real-time low-FPS catch-up deterministically.
 */

/** Tolerance for rAF timestamp jitter so a 60 Hz display can hold a 60 cap. */
export const FRAME_PACING_TOLERANCE_MS = 1.0;

/** Maximum real elapsed wall time consumed by one frame (spiral guard). */
export const MAX_CATCH_UP_WALL_SECONDS = 0.5;

/** Maximum fixed physics steps run in one rendered frame (catch-up cap):
 *  100 steps = one simulated second at DT = 0.01 s. */
export const MAX_PHYSICS_STEPS_PER_FRAME = 100;

/** Milliseconds between rendered frames for a cap; 0 (Off) means uncapped. */
export function frameIntervalMs(cap: number): number {
  return Number.isFinite(cap) && cap > 0 ? 1000 / cap : 0;
}

/** True when the next full frame is due (Off is always due). */
export function nextFrameDue(nowMs: number, lastFrameMs: number | null,
                             cap: number): boolean {
  if (!Number.isFinite(cap) || cap <= 0 || lastFrameMs === null) {
    return true;
  }
  const elapsed = nowMs - lastFrameMs;
  return elapsed >= frameIntervalMs(cap) - FRAME_PACING_TOLERANCE_MS;
}

/** Real elapsed wall seconds since the previous rendered frame, safely
 *  capped against long stalls (negative/NaN deltas collapse to 0). */
export function simulationWallSeconds(nowMs: number,
                                      lastFrameMs: number | null,
                                      maxSeconds: number = MAX_CATCH_UP_WALL_SECONDS):
    number {
  if (lastFrameMs === null || !Number.isFinite(nowMs)
      || !Number.isFinite(lastFrameMs)) {
    return 0;
  }
  const elapsed = Math.max(0, (nowMs - lastFrameMs) / 1000);
  const cap = Number.isFinite(maxSeconds) && maxSeconds > 0
    ? maxSeconds : MAX_CATCH_UP_WALL_SECONDS;
  return Math.min(elapsed, cap);
}

/** Advance the fixed-step accumulator by one rendered frame's wall time:
 *  returns the number of physics steps to run, the leftover accumulator and
 *  whether the per-frame cap was exceeded (dropping backlog instead of
 *  spiralling). */
export function advancePhysics(wallSeconds: number, speed: number,
                               accumulator: number, dt: number,
                               maxSteps: number = MAX_PHYSICS_STEPS_PER_FRAME):
    { steps: number; accumulator: number;
      overrun: boolean; droppedSteps: number } {
  const wall = Number.isFinite(wallSeconds) ? Math.max(0, wallSeconds) : 0;
  const rate = Number.isFinite(speed) ? Math.max(0, speed) : 0;
  const acc = Number.isFinite(accumulator) ? Math.max(0, accumulator) : 0;
  const step = Number.isFinite(dt) && dt > 0 ? dt : 0.01;
  const total = acc + wall * rate;
  let steps = Math.floor((total + 1e-9) / step);
  if (!Number.isFinite(steps) || steps < 0) {
    steps = 0;
  }
  const limit = Number.isFinite(maxSteps) && maxSteps > 0
    ? Math.floor(maxSteps) : MAX_PHYSICS_STEPS_PER_FRAME;
  if (steps > limit) {
    return {
      steps: limit,
      accumulator: 0,
      overrun: true,
      droppedSteps: steps - limit,
    };
  }
  return {
    steps,
    accumulator: Math.max(0, total - steps * step),
    overrun: false,
    droppedSteps: 0,
  };
}
