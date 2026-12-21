/**
 * THE 5 ms CONTROL TRACE — one frame per Flight School tick (200 Hz).
 *
 * Both hands are recorded side by side: the instructor's eased ideal
 * path and the AI's own proposed lever targets. The chart is a pure
 * observation of those frames; nothing here writes to a control.
 */
import { SURFACE_LIMITS } from "../physics/surfaces.js";

/** The chart's four faces, in the machine's lever channel order. */
export const CONTROL_CHANNELS = [
  { label: "Steering X", channel: 0 },
  { label: "Steering Y", channel: 1 },
  { label: "Rudder", channel: 2 },
  { label: "Throttle", channel: 3 },
] as const;

/** FlightSchool.dt — one vertex per 5 ms. */
export const TRACE_SECONDS_PER_TICK = 0.005;
/** Six seconds of history (1200 vertices at 200 Hz). */
export const TRACE_CAPACITY = 1200;

export interface ControlFrame {
  readonly tick: number;
  readonly instructor: readonly number[];
  readonly ai: readonly number[];
}

export class ControlTrace {
  private frames_: ControlFrame[] = [];

  constructor(readonly capacity: number = TRACE_CAPACITY) {}

  /** Record both hands' four levers for this 5 ms tick. */
  sample(tick: number, instructor: ArrayLike<number>,
         ai: ArrayLike<number>): void {
    this.frames_.push({
      tick,
      instructor: Array.from(instructor),
      ai: Array.from(ai),
    });
    if (this.frames_.length > this.capacity) {
      this.frames_.shift();
    }
  }

  /** A fresh attempt starts a fresh trace. */
  clear(): void {
    this.frames_ = [];
  }

  get frames(): readonly ControlFrame[] {
    return this.frames_;
  }

  /** Elapsed wall time represented by the whole trace, seconds. */
  get seconds(): number {
    return this.frames_.length * TRACE_SECONDS_PER_TICK;
  }
}

/** A lever's commanded range, in physical units. */
export function channelRange(channel: number): readonly [number, number] {
  return SURFACE_LIMITS[channel] ?? [-1.0, 1.0];
}

/** Map a commanded lever to chart height (0 = bottom, 1 = top). */
export function channelFraction(channel: number, value: number): number {
  const [low, high] = channelRange(channel);
  const fraction = (value - low) / (high - low);
  return Math.max(0.0, Math.min(1.0, fraction));
}
