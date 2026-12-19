/**
 * Recorder and replay reader (M2): deterministic structured JSONL logs.
 * One line per event; replay validates tick ordering and yields the exact
 * recorded frames/decisions/outcomes.
 */
import { SensorFrame } from "./sensor-frame.js";
import { type SimTick, assertTick } from "../core/sim-time.js";

export type LogEvent =
  | { kind: "frame"; frame: ReturnType<SensorFrame["toJSON"]> }
  | { kind: "decision"; decision: Record<string, unknown> }
  | { kind: "outcome"; outcome: Record<string, unknown> }
  | { kind: "meta"; meta: Record<string, unknown> };

/** Append-only structured recorder; produces JSONL text. */
export class EpisodeRecorder {
  private readonly lines: string[] = [];

  append(event: LogEvent): void {
    this.lines.push(JSON.stringify(event));
  }

  recordFrame(frame: SensorFrame): void {
    this.append({ kind: "frame", frame: frame.toJSON() });
  }

  recordDecision(decision: Record<string, unknown>): void {
    this.append({ kind: "decision", decision });
  }

  recordOutcome(outcome: Record<string, unknown>): void {
    this.append({ kind: "outcome", outcome });
  }

  recordMeta(meta: Record<string, unknown>): void {
    this.append({ kind: "meta", meta });
  }

  get lineCount(): number {
    return this.lines.length;
  }

  toJSONL(): string {
    return this.lines.join("\n") + (this.lines.length > 0 ? "\n" : "");
  }
}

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
