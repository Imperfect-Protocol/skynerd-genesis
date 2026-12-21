/**
 * EpisodeRecorder — append-only deterministic JSONL event recorder.
 */
import { SensorFrame } from "./sensor-frame.js";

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
