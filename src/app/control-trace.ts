/**
 * THE 10 ms CONTROL TRACE — one frame per Flight School tick (100 Hz).
 *
 * Two lines are recorded side by side: the chosen PIC's actual lever
 * commands and the learning-only Student's proposed lever targets. The
 * chart is a pure observation of those frames; nothing here writes to a
 * control.
 */
import { SURFACE_LIMITS } from "../physics/surfaces.js";
import type { AstraSeriesValue } from "./astra-monitor.js";

export type TensorSeriesOutputs =
  Readonly<Record<string, readonly AstraSeriesValue[]>>;

/** The chart's four faces, in the machine's lever channel order. */
export const CONTROL_CHANNELS = [
  { label: "Steering X", channel: 0 },
  { label: "Steering Y", channel: 1 },
  { label: "Rudder", channel: 2 },
  { label: "Throttle", channel: 3 },
] as const;

/** The lifting surfaces whose local AoA is plotted after Throttle. */
export const AOA_SURFACES = [
  { name: "left_wing", label: "Left wing AoA" },
  { name: "left_flap", label: "Left flap AoA" },
  { name: "left_aileron", label: "Left aileron AoA" },
  { name: "right_wing", label: "Right wing AoA" },
  { name: "right_flap", label: "Right flap AoA" },
  { name: "right_aileron", label: "Right aileron AoA" },
  { name: "stabilizer", label: "Stabilizer AoA" },
  { name: "elevator", label: "Elevator AoA" },
  { name: "fin", label: "Fin AoA" },
  { name: "rudder", label: "Rudder AoA" },
] as const;

/** FlightSchool.dt — one vertex per 10 ms. */
export const TRACE_SECONDS_PER_TICK = 0.01;
/** Six seconds of history (600 vertices at 100 Hz). */
export const TRACE_CAPACITY = 600;

export interface ControlFrame {
  readonly tick: number;
  /** Blue line: the chosen PIC's actual lever commands. */
  readonly pic: readonly number[];
  /** Orange line: the chosen Student's proposed levers, or null for None. */
  readonly student: readonly number[] | null;
  /** Compatibility aliases (deprecated): pic / student. */
  readonly instructor: readonly number[];
  readonly ai: readonly number[];
  /** Local AoA of each lifting surface, radians, at this same tick. */
  readonly surfaceAoA: Readonly<Record<string, number>>;
  /** Unified tensor output classes sampled at this same 10 ms tick. */
  readonly outputs: TensorSeriesOutputs;
}

/** Collect the latest surface AoAs from an aerodynamic diagnostic. */
export function surfaceAoAsFromDiag(
  diag: { readonly surfaces: readonly {
    readonly name: string; readonly alpha: number;
  }[] } | null | undefined,
): Record<string, number> {
  const out: Record<string, number> = {};
  for (const surface of diag?.surfaces ?? []) {
    out[surface.name] = surface.alpha;
  }
  return out;
}

export class ControlTrace {
  private frames_: ControlFrame[] = [];

  constructor(readonly capacity: number = TRACE_CAPACITY) {}

  /** Record the PIC's actual levers and the Student's proposal (null =
   *  Student None: no orange line/band). */
  sample(tick: number, pic: ArrayLike<number>,
         student: ArrayLike<number> | null,
         outputs: TensorSeriesOutputs = {},
         surfaceAoA: Readonly<Record<string, number>> = {}): void {
    const picValues = Array.from(pic);
    const studentValues = student === null ? null : Array.from(student);
    this.frames_.push({
      tick,
      pic: picValues,
      student: studentValues,
      instructor: picValues,
      ai: studentValues ?? [],
      surfaceAoA: { ...surfaceAoA },
      outputs,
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
