/**
 * EpisodeReplay — strict JSONL replay reader with ordering checks.
 */
import { SensorFrame } from "./sensor-frame.js";
import { type SimTick, assertTick } from "../core/sim-time.js";
import type { LogEvent } from "./episode-recorder.js";

export class ReplayError extends Error {
  constructor(message: string) {
    super(`replay: ${message}`);
  }
}

/** Reads a JSONL episode back with strict ordering checks. */
export class EpisodeReplay {
  readonly frames: SensorFrame[] = [];
  readonly decisions: Record<string, unknown>[] = [];
  readonly outcomes: Record<string, unknown>[] = [];
  private lastTick: SimTick = -1;

  constructor(jsonl: string) {
    for (const line of jsonl.split("\n")) {
      if (line.trim() === "") {
        continue;
      }
      const event = JSON.parse(line) as LogEvent;
      if (event.kind === "frame") {
        const frame = SensorFrame.fromJSON(event.frame as Parameters<
          typeof SensorFrame.fromJSON>[0]);
        assertTick(frame.tick);
        if (frame.tick < this.lastTick) {
          throw new ReplayError(
            `out-of-order frame ${frame.frameId} at tick ${frame.tick}`);
        }
        this.lastTick = frame.tick;
        this.frames.push(frame);
      } else if (event.kind === "decision") {
        this.decisions.push(event.decision);
      } else if (event.kind === "outcome") {
        this.outcomes.push(event.outcome);
      }
    }
  }
}

/** Deep structural equality of two recorded frames (for replay tests). */
export function framesIdentical(a: SensorFrame, b: SensorFrame): boolean {
  return JSON.stringify(a.toJSON()) === JSON.stringify(b.toJSON());
}
