/** Deterministic multi-run correction recorder and JSON exporter.
 *
 * Records one row per physics tick while Second Seat = Player is active.
 * Every flight/restart/lesson switch begins a new run; earlier runs are
 * never erased. Downloading is pure observation and never clears data. */
import type { UnifiedNetworkSnapshot }
  from "../brain/learning/unified-network.js";

export interface CorrectionRunMetadata {
  readonly runId: string;
  readonly attemptId: string;
  readonly lesson: string;
  readonly scenario: string;
  readonly picChoice: string;
  readonly secondSeatChoice: string;
  readonly gustSeed: number | null;
  readonly sampleRateHz: number;
  readonly startedAt: string;
  readonly endedAt: string | null;
  readonly endReason: string | null;
}

export interface CorrectionRow {
  readonly seq: number;
  readonly runId: string;
  readonly tick: number;
  readonly time: number;
  readonly lesson: string;
  readonly scenario: string;
  readonly picChoice: string;
  readonly secondSeatChoice: string;
  readonly attemptId: string;
  readonly picControls: readonly [number, number, number, number];
  readonly playerCorrection: readonly [number, number, number, number];
  readonly finalControls: readonly [number, number, number, number];
  readonly surfaces: readonly [number, number, number, number];
  readonly position: readonly [number, number, number];
  readonly velocity: readonly [number, number, number];
  readonly attitude: readonly [number, number, number];
  readonly rates: readonly [number, number, number];
  readonly asi: number;
  readonly alpha: number;
  readonly beta: number;
  readonly altitude: number;
  readonly vsi: number;
  readonly surfaceAoA: Readonly<Record<string, number>>;
  readonly stall: Readonly<Record<string, number>>;
  readonly flapSelector: number;
  readonly flapPositionDeg: number;
  readonly brakeLeft: number;
  readonly brakeRight: number;
  readonly trim: number;
  readonly gustWind: readonly [number, number, number] | null;
  readonly gustAlpha: Readonly<Record<string, number>> | null;
}

export type CorrectionRowInput = Omit<CorrectionRow, "seq" | "runId">;
export type CorrectionRunStart = Omit<CorrectionRunMetadata,
  "runId" | "startedAt" | "endedAt" | "endReason">
  & { readonly runId?: string; readonly startedAt?: string };

export interface CorrectionRunSummary {
  readonly rowCount: number;
  readonly dropped: number;
  readonly durationSeconds: number;
}

export interface CorrectionRun {
  readonly metadata: CorrectionRunMetadata;
  readonly rows: readonly CorrectionRow[];
  readonly summary: CorrectionRunSummary;
}

export interface StudentSnapshotExport {
  readonly id: number;
  readonly order: number;
  readonly snapshot: UnifiedNetworkSnapshot;
  readonly hash: string;
}

export interface AiSnapshotExport {
  readonly id: 0;
  readonly pristine: true;
  readonly snapshot: UnifiedNetworkSnapshot;
  readonly referenceHash: string;
}

export interface CorrectionExport {
  readonly schemaVersion: "corrections/2";
  readonly exportedAt: string;
  readonly runs: readonly CorrectionRun[];
  readonly students: readonly StudentSnapshotExport[];
  readonly ai: AiSnapshotExport | null;
  readonly pretraining: Readonly<Record<string, unknown>> | null;
}

export interface CorrectionExportOptions {
  readonly students: readonly {
    readonly id?: number; readonly snapshot: UnifiedNetworkSnapshot;
  }[];
  readonly ai: UnifiedNetworkSnapshot | null;
  readonly pretraining?: Readonly<Record<string, unknown>> | null;
  readonly exportedAt?: string;
}

interface MutableRun {
  metadata: CorrectionRunMetadata;
  rows: CorrectionRow[];
  dropped: number;
}

function stableHash(text: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index);
    h1 = Math.imul(h1 ^ code, 0x01000193) >>> 0;
    h2 = Math.imul(h2 + code, 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}`;
}

export function snapshotHash(snapshot: UnifiedNetworkSnapshot): string {
  return stableHash(JSON.stringify(snapshot));
}

function cloneRow(row: CorrectionRow): CorrectionRow {
  return {
    ...row,
    picControls: [...row.picControls] as [number, number, number, number],
    playerCorrection: [...row.playerCorrection] as [number, number, number, number],
    finalControls: [...row.finalControls] as [number, number, number, number],
    surfaces: [...row.surfaces] as [number, number, number, number],
    position: [...row.position] as [number, number, number],
    velocity: [...row.velocity] as [number, number, number],
    attitude: [...row.attitude] as [number, number, number],
    rates: [...row.rates] as [number, number, number],
    surfaceAoA: { ...row.surfaceAoA },
    stall: { ...row.stall },
    gustWind: row.gustWind === null ? null
      : [...row.gustWind] as [number, number, number],
    gustAlpha: row.gustAlpha === null ? null : { ...row.gustAlpha },
  };
}

export class CorrectionRecorder {
  private readonly runs_: MutableRun[] = [];
  private activeRunId: string | null = null;
  private nextRunNumber = 1;

  constructor(readonly capacityPerRun: number = 60000) {}

  get active(): boolean {
    return this.activeRunId !== null;
  }

  get count(): number {
    return this.runs_.reduce((sum, run) => sum + run.rows.length, 0);
  }

  get runCount(): number {
    return this.runs_.length;
  }

  get dropped(): number {
    return this.runs_.reduce((sum, run) => sum + run.dropped, 0);
  }

  get activeRun(): CorrectionRun | null {
    if (this.activeRunId === null) return null;
    const run = this.runs_.find((entry) =>
      entry.metadata.runId === this.activeRunId);
    return run === undefined ? null : this.publicRun(run);
  }

  get metadata(): CorrectionRunMetadata | null {
    const run = this.runs_[this.runs_.length - 1];
    return run === undefined ? null : run.metadata;
  }

  get runs(): readonly CorrectionRun[] {
    return this.runs_.map((run) => this.publicRun(run));
  }

  beginRun(start: CorrectionRunStart): CorrectionRunMetadata {
    if (this.activeRunId !== null) {
      this.endRun("new-run");
    }
    const runId = start.runId ?? `run-${this.nextRunNumber++}`;
    const metadata: CorrectionRunMetadata = {
      ...start,
      runId,
      startedAt: start.startedAt ?? new Date().toISOString(),
      endedAt: null,
      endReason: null,
    };
    this.runs_.push({ metadata, rows: [], dropped: 0 });
    this.activeRunId = runId;
    return metadata;
  }

  endRun(reason: string = "ended", endedAt?: string): void {
    if (this.activeRunId === null) return;
    const run = this.runs_.find((entry) =>
      entry.metadata.runId === this.activeRunId);
    if (run !== undefined) {
      run.metadata = {
        ...run.metadata,
        endedAt: endedAt ?? new Date().toISOString(),
        endReason: reason,
      };
    }
    this.activeRunId = null;
  }

  record(input: CorrectionRowInput): CorrectionRow {
    const run = this.runs_.find((entry) =>
      entry.metadata.runId === this.activeRunId);
    if (run === undefined) {
      throw new Error("correction-recorder: no active run");
    }
    if (run.rows.length >= this.capacityPerRun) {
      run.rows.shift();
      run.dropped += 1;
    }
    const row: CorrectionRow = {
      seq: (run.rows[run.rows.length - 1]?.seq ?? 0) + 1,
      runId: run.metadata.runId,
      ...input,
    };
    run.rows.push(cloneRow(row));
    return row;
  }

  /** Latest run snapshot (does not clear anything). */
  snapshot(): CorrectionRun | null {
    const run = this.runs_[this.runs_.length - 1];
    return run === undefined ? null : this.publicRun(run);
  }

  clear(): void {
    this.runs_.length = 0;
    this.activeRunId = null;
    this.nextRunNumber = 1;
  }

  private publicRun(run: MutableRun): CorrectionRun {
    const rows = run.rows.map(cloneRow);
    const last = rows[rows.length - 1];
    const first = rows[0];
    return {
      metadata: { ...run.metadata },
      rows,
      summary: {
        rowCount: rows.length,
        dropped: run.dropped,
        durationSeconds: first !== undefined && last !== undefined
          ? Math.max(0, last.time - first.time) : 0,
      },
    };
  }
}

export function buildCorrectionExport(
  recorder: CorrectionRecorder,
  options: CorrectionExportOptions,
): CorrectionExport {
  const ai = options.ai === null ? null : {
    id: 0 as const,
    pristine: true as const,
    snapshot: options.ai,
    referenceHash: snapshotHash(options.ai),
  };
  return {
    schemaVersion: "corrections/2",
    exportedAt: options.exportedAt ?? new Date().toISOString(),
    runs: recorder.runs,
    students: options.students.map((entry, index) => ({
      id: entry.id ?? index + 1,
      order: index + 1,
      snapshot: entry.snapshot,
      hash: snapshotHash(entry.snapshot),
    })),
    ai,
    pretraining: options.pretraining ?? null,
  };
}

export function correctionsJson(exported: CorrectionExport): string {
  return `${JSON.stringify(exported, null, 2)}\n`;
}

export function correctionFilename(timestamp: string,
                                   extension: "json" = "json"): string {
  const safeTime = timestamp.replace(/[^a-zA-Z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "session";
  return `skynerd-corrections-${safeTime}.${extension}`;
}
