/** Deterministic multi-run correction recorder and CSV-only exporter.
 *
 * Records one row per physics tick while Second Seat = Player is active.
 * Every flight/restart/lesson switch begins a new run; earlier runs are
 * never erased. Downloading is pure observation and never clears data.
 *
 * Hot path (T21): each run stores a bounded list of fixed-size typed row
 * arrays (`Float64Array` of `CORRECTION_ROW_STRIDE` cells) in a ring; a
 * tick fills one array in O(1) with no deep clone. Row objects are
 * materialized only for snapshots/export/tests.
 *
 * CSV-only download (T14): all runs are flattened into one CSV whose header
 * starts with the run metadata columns, then the fixed row fields, then
 * `studentSnapshots`, `aiSnapshot` and `pretraining` JSON columns. Those
 * three JSON columns are populated on the first data row only (empty on
 * subsequent rows) so the file stays parseable and does not repeat the
 * whole-model snapshots on every tick. CSV fields containing commas,
 * quotes or newlines are RFC-4180 quoted with doubled quotes.
 */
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

type MetadataKeys = "lesson" | "scenario" | "picChoice"
  | "secondSeatChoice" | "attemptId";

export type CorrectionRowInput =
  Omit<CorrectionRow, "seq" | "runId" | MetadataKeys>
  & Partial<Pick<CorrectionRow, MetadataKeys>>;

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

/** Fixed per-surface slots in the typed row array. */
export const CORRECTION_AOA_SURFACES = [
  "left_wing", "left_flap", "left_aileron",
  "right_wing", "right_flap", "right_aileron",
  "stabilizer", "elevator", "fin", "rudder",
] as const;

export const CORRECTION_GUST_SURFACES = [
  "left_wing", "left_aileron", "right_wing", "right_aileron",
  "elevator", "stabilizer", "vertical_stabilizer",
] as const;

/** Documented fixed row layout (offsets into each Float64Array row). */
export const CORRECTION_ROW_LAYOUT = {
  seq: 0,
  tick: 1,
  time: 2,
  picControls: 3,
  playerCorrection: 7,
  finalControls: 11,
  surfaces: 15,
  position: 19,
  velocity: 22,
  attitude: 25,
  rates: 28,
  asi: 31,
  alpha: 32,
  beta: 33,
  altitude: 34,
  vsi: 35,
  flapSelector: 36,
  flapPositionDeg: 37,
  brakeLeft: 38,
  brakeRight: 39,
  trim: 40,
  gustWind: 41,
  surfaceAoA: 44,
  stall: 54,
  gustAlpha: 64,
  stride: 71,
} as const;

export const CORRECTION_ROW_STRIDE = CORRECTION_ROW_LAYOUT.stride;

/** Fixed CSV header columns (run metadata, row fields, snapshot columns). */
export const CORRECTION_CSV_COLUMNS = [
  "runId", "attemptId", "lesson", "scenario", "picChoice",
  "secondSeatChoice", "gustSeed", "sampleRateHz", "startedAt", "endedAt",
  "endReason",
  "seq", "tick", "time", "picControls", "playerCorrection",
  "finalControls", "surfaces", "position", "velocity", "attitude", "rates",
  "asi", "alpha", "beta", "altitude", "vsi", "surfaceAoA", "stall",
  "flapSelector", "flapPositionDeg", "brakeLeft", "brakeRight", "trim",
  "gustWind", "gustAlpha",
  "studentSnapshots", "aiSnapshot", "pretraining",
] as const;

interface RunStorage {
  metadata: CorrectionRunMetadata;
  rows: Float64Array[];
  head: number;
  rowCount: number;
  dropped: number;
  nextSeq: number;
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

function writeTuple(row: Float64Array, offset: number,
                    values: ArrayLike<number>, length: number): void {
  for (let index = 0; index < length; index++) {
    row[offset + index] = values[index] ?? 0;
  }
}

function writeSurfaceMap(row: Float64Array, offset: number,
                         names: readonly string[],
                         values: Readonly<Record<string, number>> | null): void {
  for (let index = 0; index < names.length; index++) {
    row[offset + index] = values?.[names[index]!] ?? 0;
  }
}

/** Fill one fixed-size typed row array in place (O(1), no allocation). */
export function encodeCorrectionRowInto(row: Float64Array, seq: number,
                                        input: CorrectionRowInput): void {
  const L = CORRECTION_ROW_LAYOUT;
  row[L.seq] = seq;
  row[L.tick] = input.tick;
  row[L.time] = input.time;
  writeTuple(row, L.picControls, input.picControls, 4);
  writeTuple(row, L.playerCorrection, input.playerCorrection, 4);
  writeTuple(row, L.finalControls, input.finalControls, 4);
  writeTuple(row, L.surfaces, input.surfaces, 4);
  writeTuple(row, L.position, input.position, 3);
  writeTuple(row, L.velocity, input.velocity, 3);
  writeTuple(row, L.attitude, input.attitude, 3);
  writeTuple(row, L.rates, input.rates, 3);
  row[L.asi] = input.asi;
  row[L.alpha] = input.alpha;
  row[L.beta] = input.beta;
  row[L.altitude] = input.altitude;
  row[L.vsi] = input.vsi;
  row[L.flapSelector] = input.flapSelector;
  row[L.flapPositionDeg] = input.flapPositionDeg;
  row[L.brakeLeft] = input.brakeLeft;
  row[L.brakeRight] = input.brakeRight;
  row[L.trim] = input.trim;
  if (input.gustWind === null) {
    row[L.gustWind] = Number.NaN;
    row[L.gustWind + 1] = Number.NaN;
    row[L.gustWind + 2] = Number.NaN;
  } else {
    writeTuple(row, L.gustWind, input.gustWind, 3);
  }
  writeSurfaceMap(row, L.surfaceAoA, CORRECTION_AOA_SURFACES,
    input.surfaceAoA);
  writeSurfaceMap(row, L.stall, CORRECTION_AOA_SURFACES, input.stall);
  writeSurfaceMap(row, L.gustAlpha, CORRECTION_GUST_SURFACES,
    input.gustAlpha);
}

/** Allocate and fill one fixed-size row array. */
export function encodeCorrectionRow(seq: number,
                                    input: CorrectionRowInput): Float64Array {
  const row = new Float64Array(CORRECTION_ROW_STRIDE);
  encodeCorrectionRowInto(row, seq, input);
  return row;
}

function readTuple(row: Float64Array, offset: number,
                   length: number): readonly number[] {
  const out: number[] = new Array(length);
  for (let index = 0; index < length; index++) {
    out[index] = row[offset + index] ?? 0;
  }
  return out;
}

function readSurfaceMap(row: Float64Array, offset: number,
                        names: readonly string[]):
    Readonly<Record<string, number>> {
  const out: Record<string, number> = {};
  for (let index = 0; index < names.length; index++) {
    out[names[index]!] = row[offset + index] ?? 0;
  }
  return out;
}

/** Materialize the public row object from one fixed-size typed row. */
export function decodeCorrectionRow(row: Float64Array,
                                    metadata: CorrectionRunMetadata):
    CorrectionRow {
  const L = CORRECTION_ROW_LAYOUT;
  const gustPresent = Number.isFinite(row[L.gustWind]!);
  const gustWind: readonly [number, number, number] | null = gustPresent
    ? [row[L.gustWind]!, row[L.gustWind + 1]!, row[L.gustWind + 2]!]
    : null;
  return {
    seq: row[L.seq]!,
    runId: metadata.runId,
    tick: row[L.tick]!,
    time: row[L.time]!,
    lesson: metadata.lesson,
    scenario: metadata.scenario,
    picChoice: metadata.picChoice,
    secondSeatChoice: metadata.secondSeatChoice,
    attemptId: metadata.attemptId,
    picControls: readTuple(row, L.picControls, 4) as
      [number, number, number, number],
    playerCorrection: readTuple(row, L.playerCorrection, 4) as
      [number, number, number, number],
    finalControls: readTuple(row, L.finalControls, 4) as
      [number, number, number, number],
    surfaces: readTuple(row, L.surfaces, 4) as
      [number, number, number, number],
    position: readTuple(row, L.position, 3) as [number, number, number],
    velocity: readTuple(row, L.velocity, 3) as [number, number, number],
    attitude: readTuple(row, L.attitude, 3) as [number, number, number],
    rates: readTuple(row, L.rates, 3) as [number, number, number],
    asi: row[L.asi]!,
    alpha: row[L.alpha]!,
    beta: row[L.beta]!,
    altitude: row[L.altitude]!,
    vsi: row[L.vsi]!,
    surfaceAoA: readSurfaceMap(row, L.surfaceAoA, CORRECTION_AOA_SURFACES),
    stall: readSurfaceMap(row, L.stall, CORRECTION_AOA_SURFACES),
    flapSelector: row[L.flapSelector]!,
    flapPositionDeg: row[L.flapPositionDeg]!,
    brakeLeft: row[L.brakeLeft]!,
    brakeRight: row[L.brakeRight]!,
    trim: row[L.trim]!,
    gustWind,
    gustAlpha: gustPresent
      ? readSurfaceMap(row, L.gustAlpha, CORRECTION_GUST_SURFACES) : null,
  };
}

export class CorrectionRecorder {
  private readonly runs_: RunStorage[] = [];
  private activeStorage: RunStorage | null = null;
  private activeRunId: string | null = null;
  private nextRunNumber = 1;
  private totalRows = 0;
  private totalDropped = 0;
  private readonly capacity: number;

  constructor(readonly capacityPerRun: number = 60000) {
    this.capacity = Math.max(1, Math.floor(capacityPerRun));
  }

  get active(): boolean {
    return this.activeStorage !== null;
  }

  get count(): number {
    return this.totalRows;
  }

  get runCount(): number {
    return this.runs_.length;
  }

  get dropped(): number {
    return this.totalDropped;
  }

  /** O(1) metadata accessor for the active run (never scans/clones rows). */
  get activeRunMetadata(): CorrectionRunMetadata | null {
    return this.activeStorage === null ? null : this.activeStorage.metadata;
  }

  get activeRun(): CorrectionRun | null {
    return this.activeStorage === null ? null : this.publicRun(this.activeStorage);
  }

  get metadata(): CorrectionRunMetadata | null {
    const run = this.runs_[this.runs_.length - 1];
    return run === undefined ? null : run.metadata;
  }

  get runs(): readonly CorrectionRun[] {
    return this.runs_.map((run) => this.publicRun(run));
  }

  beginRun(start: CorrectionRunStart): CorrectionRunMetadata {
    if (this.activeStorage !== null) {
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
    const storage: RunStorage = {
      metadata,
      rows: [],
      head: 0,
      rowCount: 0,
      dropped: 0,
      nextSeq: 1,
    };
    this.runs_.push(storage);
    this.activeStorage = storage;
    this.activeRunId = runId;
    return metadata;
  }

  endRun(reason: string = "ended", endedAt?: string): void {
    const run = this.activeStorage;
    if (run === null) return;
    run.metadata = {
      ...run.metadata,
      endedAt: endedAt ?? new Date().toISOString(),
      endReason: reason,
    };
    this.activeStorage = null;
    this.activeRunId = null;
  }

  record(input: CorrectionRowInput): void {
    const run = this.activeStorage;
    if (run === null || this.activeRunId === null) {
      throw new Error("correction-recorder: no active run");
    }
    let row: Float64Array;
    if (run.rowCount < this.capacity) {
      row = new Float64Array(CORRECTION_ROW_STRIDE);
      run.rows.push(row);
      run.rowCount += 1;
      this.totalRows += 1;
    } else {
      row = run.rows[run.head]!;
      run.head = (run.head + 1) % run.rows.length;
      run.dropped += 1;
      this.totalDropped += 1;
    }
    encodeCorrectionRowInto(row, run.nextSeq, input);
    run.nextSeq += 1;
  }

  /** Latest run snapshot (does not clear anything; materializes rows). */
  snapshot(): CorrectionRun | null {
    const run = this.runs_[this.runs_.length - 1];
    return run === undefined ? null : this.publicRun(run);
  }

  clear(): void {
    this.runs_.length = 0;
    this.activeStorage = null;
    this.activeRunId = null;
    this.nextRunNumber = 1;
    this.totalRows = 0;
    this.totalDropped = 0;
  }

  private publicRun(run: RunStorage): CorrectionRun {
    const rows: CorrectionRow[] = new Array(run.rowCount);
    for (let index = 0; index < run.rowCount; index++) {
      const row = run.rows[(run.head + index) % run.rows.length]!;
      rows[index] = decodeCorrectionRow(row, run.metadata);
    }
    const first = rows[0];
    const last = rows[rows.length - 1];
    return {
      metadata: { ...run.metadata },
      rows,
      summary: {
        rowCount: run.rowCount,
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

function csvCell(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  const text = typeof value === "string" ? value : String(value);
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, "\"\"")}"`;
  }
  return text;
}

function jsonCell(value: unknown): string {
  return value === null || value === undefined ? ""
    : csvCell(JSON.stringify(value));
}

/** Serialize the whole export as one RFC-4180 CSV document (all runs
 *  flattened, one row per tick; snapshot JSON columns on the first row). */
export function correctionsCsv(exported: CorrectionExport): string {
  const lines: string[] = [CORRECTION_CSV_COLUMNS.join(",")];
  let firstDataRow = true;
  for (const run of exported.runs) {
    const meta = run.metadata;
    for (const row of run.rows) {
      const cells: string[] = [
        csvCell(meta.runId), csvCell(meta.attemptId),
        csvCell(meta.lesson), csvCell(meta.scenario),
        csvCell(meta.picChoice), csvCell(meta.secondSeatChoice),
        csvCell(meta.gustSeed), csvCell(meta.sampleRateHz),
        csvCell(meta.startedAt), csvCell(meta.endedAt),
        csvCell(meta.endReason),
        csvCell(row.seq), csvCell(row.tick), csvCell(row.time),
        jsonCell(row.picControls), jsonCell(row.playerCorrection),
        jsonCell(row.finalControls), jsonCell(row.surfaces),
        jsonCell(row.position), jsonCell(row.velocity),
        jsonCell(row.attitude), jsonCell(row.rates),
        csvCell(row.asi), csvCell(row.alpha), csvCell(row.beta),
        csvCell(row.altitude), csvCell(row.vsi),
        jsonCell(row.surfaceAoA), jsonCell(row.stall),
        csvCell(row.flapSelector), csvCell(row.flapPositionDeg),
        csvCell(row.brakeLeft), csvCell(row.brakeRight), csvCell(row.trim),
        jsonCell(row.gustWind), jsonCell(row.gustAlpha),
      ];
      if (firstDataRow) {
        cells.push(
          jsonCell(exported.students),
          jsonCell(exported.ai),
          jsonCell(exported.pretraining),
        );
        firstDataRow = false;
      } else {
        cells.push("", "", "");
      }
      lines.push(cells.join(","));
    }
  }
  return `${lines.join("\n")}\n`;
}

export function buildCorrectionCsv(
  recorder: CorrectionRecorder,
  options: CorrectionExportOptions,
): string {
  return correctionsCsv(buildCorrectionExport(recorder, options));
}

export function correctionFilename(timestamp: string): string {
  const safeTime = timestamp.replace(/[^a-zA-Z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "session";
  return `skynerd-corrections-${safeTime}.csv`;
}
