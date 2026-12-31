/**
 * Precomputed instructor demonstration metadata (`phaseTicks` per lesson).
 *
 * Shared between offline tools (`tools/create-instructor.mjs`,
 * `tools/unified-network-record.mjs`), headless Node tests, and the browser
 * runtime so `FlightSchool.prepareLesson()` does not have to dry-run every
 * lesson synchronously at boot.
 */

export const INSTRUCTOR_DATA_VERSION = "instructor-phase-ticks/1";
export const INSTRUCTOR_DATA_FILE = "instructor-phase-ticks.json";
export const DEFAULT_INSTRUCTOR_DATA_URL = `/weights/${INSTRUCTOR_DATA_FILE}`;
/** Safety cap for dry-run DemoFlight loops (3000 s at 100 Hz; the
 *  comprehensive flight's gentle 10° recovery climbs need >1000 s). */
export const DEMO_MAX_TICKS = 300_000;
/** Stop a dry-run DemoFlight this many seconds after the instructor's last lever movement. */
export const INSTRUCTOR_IDLE_LIMIT_S = 15.0;
/** Minimum lever command delta that counts as instructor activity. */
export const INSTRUCTOR_ACTIVITY_EPS = 1e-4;

/** Return true if any instructor hand command changed by more than `eps`. */
export function hasInstructorMoved(
  prev: ArrayLike<number> | null,
  next: ArrayLike<number>,
  eps: number = INSTRUCTOR_ACTIVITY_EPS,
): boolean {
  if (prev === null || prev.length !== next.length) {
    return true;
  }
  for (let i = 0; i < next.length; i++) {
    if (Math.abs(next[i] - prev[i]) > eps) {
      return true;
    }
  }
  return false;
}

export interface InstructorLessonRecord {
  readonly phaseTicks: readonly number[];
  readonly totalTicks: number;
  readonly completed: boolean;
}

export interface InstructorDataFile {
  readonly version: typeof INSTRUCTOR_DATA_VERSION;
  readonly maxTicks: number;
  readonly gustSeed: number;
  readonly lessons: Readonly<Record<string, InstructorLessonRecord>>;
}

let cachedData: InstructorDataFile | null = null;
let loaded = false;

function isNonNegativeInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

function parseLessonRecord(name: string, raw: unknown): InstructorLessonRecord {
  if (raw === null || typeof raw !== "object") {
    throw new Error(`instructor-data: invalid lesson entry for ${name}`);
  }
  const entry = raw as Record<string, unknown>;
  if (!Array.isArray(entry.phaseTicks)
      || !entry.phaseTicks.every(isNonNegativeInt)) {
    throw new Error(`instructor-data: invalid phaseTicks for ${name}`);
  }
  if (!isNonNegativeInt(entry.totalTicks)) {
    throw new Error(`instructor-data: invalid totalTicks for ${name}`);
  }
  if (typeof entry.completed !== "boolean") {
    throw new Error(`instructor-data: invalid completed flag for ${name}`);
  }
  return {
    phaseTicks: [...entry.phaseTicks],
    totalTicks: entry.totalTicks,
    completed: entry.completed,
  };
}

/** Parse and validate an instructor phase-ticks JSON document. */
export function parseInstructorData(text: string): InstructorDataFile {
  const raw = JSON.parse(text) as Record<string, unknown>;
  if (raw === null || typeof raw !== "object") {
    throw new Error("instructor-data: root must be a JSON object");
  }
  if (raw.version !== INSTRUCTOR_DATA_VERSION) {
    throw new Error(`instructor-data: unsupported version ${String(raw.version)}`);
  }
  if (!isNonNegativeInt(raw.maxTicks)) {
    throw new Error("instructor-data: invalid maxTicks");
  }
  if (!isNonNegativeInt(raw.gustSeed)) {
    throw new Error("instructor-data: invalid gustSeed");
  }
  if (raw.lessons === null || typeof raw.lessons !== "object") {
    throw new Error("instructor-data: missing lessons map");
  }
  const lessons: Record<string, InstructorLessonRecord> = {};
  for (const [name, entry] of Object.entries(raw.lessons as Record<string, unknown>)) {
    lessons[name] = parseLessonRecord(name, entry);
  }
  return {
    version: INSTRUCTOR_DATA_VERSION,
    maxTicks: raw.maxTicks,
    gustSeed: raw.gustSeed,
    lessons,
  };
}

function readNodeFile(filePath: string): string | null {
  const proc = (globalThis as unknown as {
    process?: { getBuiltinModule?: (id: string) => unknown };
  }).process;
  if (proc?.getBuiltinModule === undefined) {
    return null;
  }
  try {
    const fs = proc.getBuiltinModule("node:fs") as {
      readFileSync(path: string, encoding: string): string;
    };
    return fs.readFileSync(filePath, "utf8");
  } catch {
    return null;
  }
}

/** Synchronously load an instructor data file in Node by filepath. */
export function loadInstructorDataFromFile(filePath: string): InstructorDataFile | null {
  const text = readNodeFile(filePath);
  if (text === null) {
    return null;
  }
  return parseInstructorData(text);
}

/** Return the process-wide preloaded instructor data, if any. */
export function getInstructorData(): InstructorDataFile | null {
  return cachedData;
}

/** Replace the process-wide preloaded instructor data cache. */
export function setInstructorData(data: InstructorDataFile | null): void {
  cachedData = data;
  loaded = data !== null;
}

/** Browser/startup preload from a URL (defaults to
 *  `/weights/instructor-phase-ticks.json`). Throws a descriptive error on
 *  any failure so the caller can keep the splash up instead of silently
 *  falling into synchronous lesson dry-runs. */
export async function preloadInstructorData(
  url: string = DEFAULT_INSTRUCTOR_DATA_URL,
): Promise<InstructorDataFile> {
  if (loaded && cachedData !== null) {
    return cachedData;
  }
  if (typeof fetch !== "function") {
    throw new Error("instructor-data: fetch is unavailable");
  }
  let response: { ok: boolean; status: number; text(): Promise<string> };
  try {
    response = await fetch(url, { cache: "no-store" });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`instructor-data: failed to fetch ${url}: ${detail}`);
  }
  if (!response.ok) {
    throw new Error(
      `instructor-data: HTTP ${response.status} loading ${url}`);
  }
  let data: InstructorDataFile;
  try {
    data = parseInstructorData(await response.text());
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`instructor-data: invalid ${url}: ${detail}`);
  }
  cachedData = data;
  loaded = true;
  return data;
}
