/**
 * Fixed-layout render snapshot for the T35 Physics Thread ring.
 * No objects/strings cross per frame: labels and narrative strings travel in
 * separate on-change messages; the 100 Hz ring carries typed numeric fields.
 */
export const SNAPSHOT_MAX_AIRCRAFT = 64;
export const SNAPSHOT_AIRCRAFT_FIELDS = 48;
export const SNAPSHOT_GLOBAL_FIELDS = 64;
export const SNAPSHOT_FLOATS =
  SNAPSHOT_GLOBAL_FIELDS + SNAPSHOT_MAX_AIRCRAFT * SNAPSHOT_AIRCRAFT_FIELDS;
export const SNAPSHOT_PAYLOAD_BYTES = SNAPSHOT_FLOATS * 8;

const G = {
  count: 0,
  selected: 1,
  stage: 2,
  lessonIndex: 3,
  lessonCount: 4,
  attempt: 5,
  seconds: 6,
  finished: 7,
  score: 8,
  scoreByInstructor: 9,
  flying: 10,
  controlsMode: 11,
  instructorAtControls: 12,
  sunk: 13,
  lessonScore: 14,
  correctionCount: 15,
  pairCount: 16,
  aliveCount: 17,
  births: 18,
  obituaries: 19,
  flockSize: 20,
  simSeconds: 21,
  singularityGoal: 22,
  singularityRounds: 23,
  isWaves: 24,
  twinAsi: 25,
  twinAltitude: 26,
  twinVsi: 27,
  twinHeading: 28,
  twinPitch: 29,
  twinBank: 30,
  hasTwin: 31,
  wavesInstructorAtControls: 32,
  phaseIndex: 33,
  trailEpoch: 34,
  physicsErrorCount: 35,
  physicsPumpMs: 36,
} as const;

const A = {
  labelIndex: 0,
  flying: 1, dead: 2, sunk: 3, outOfBounds: 4,
  x: 5, y: 6, z: 7,
  fwdX: 8, fwdY: 9, fwdZ: 10,
  leftX: 11, leftY: 12, leftZ: 13,
  upX: 14, upY: 15, upZ: 16,
  velX: 17, velY: 18, velZ: 19,
  pitch: 20, bank: 21, asi: 22, vs: 23,
  throttle: 24, engineOn: 25, headlightsOn: 26,
  aileron: 27, elevator: 28, rudder: 29,
  flapSelector: 30, flapPositionDegrees: 31,
  brakeLeft: 32, brakeRight: 33,
  trim: 34, altitude: 35, heading: 36,
  hasChoices: 37, choice0: 38, choice1: 39,
  choice2: 40, choice3: 41,
  handFresh: 42,
  hasDirections: 43, dir0: 44, dir1: 45, dir2: 46, dir3: 47,
} as const;

export interface SnapshotAircraftData {
  labelIndex: number;
  flying: number;
  dead: number;
  sunk: number;
  outOfBounds: number;
  x: number; y: number; z: number;
  fwdX: number; fwdY: number; fwdZ: number;
  leftX: number; leftY: number; leftZ: number;
  upX: number; upY: number; upZ: number;
  velX: number; velY: number; velZ: number;
  pitch: number; bank: number; asi: number; vs: number;
  throttle: number; engineOn: number; headlightsOn: number;
  aileron: number; elevator: number; rudder: number;
  flapSelector: number; flapPositionDegrees: number;
  brakeLeft: number; brakeRight: number;
  trim: number; altitude: number; heading: number;
  hasChoices: number;
  choice0: number; choice1: number; choice2: number; choice3: number;
  handFresh: number;
  hasDirections: number;
  dir0: number; dir1: number; dir2: number; dir3: number;
}

export interface RenderSnapshot {
  tick: number;
  timeMs: number;
  count: number;
  selected: number;
  stage: number;
  lessonIndex: number;
  lessonCount: number;
  attempt: number;
  seconds: number;
  finished: number;
  score: number;
  scoreByInstructor: number;
  flying: number;
  controlsMode: number;
  instructorAtControls: number;
  sunk: number;
  lessonScore: number;
  correctionCount: number;
  pairCount: number;
  aliveCount: number;
  births: number;
  obituaries: number;
  flockSize: number;
  simSeconds: number;
  singularityGoal: number;
  singularityRounds: number;
  isWaves: number;
  twinAsi: number;
  twinAltitude: number;
  twinVsi: number;
  twinHeading: number;
  twinPitch: number;
  twinBank: number;
  hasTwin: number;
  wavesInstructorAtControls: number;
  phaseIndex: number;
  trailEpoch: number;
  physicsErrorCount: number;
  physicsPumpMs: number;
  aircraft: SnapshotAircraftData[];
}

export function emptySnapshot(): RenderSnapshot {
  return {
    tick: 0, timeMs: 0, count: 0, selected: 0,
    stage: 0, lessonIndex: 0, lessonCount: 0, attempt: 0, seconds: 0,
    finished: 0, score: -1, scoreByInstructor: 0, flying: 0,
    controlsMode: 0, instructorAtControls: 0, sunk: 0, lessonScore: -1,
    correctionCount: 0, pairCount: 0, aliveCount: 0, births: 0,
    obituaries: 0, flockSize: 0, simSeconds: 0, singularityGoal: 0,
    singularityRounds: 0, isWaves: 0, twinAsi: 0, twinAltitude: 0,
    twinVsi: 0, twinHeading: 0, twinPitch: 0, twinBank: 0, hasTwin: 0,
    wavesInstructorAtControls: 0, phaseIndex: 0, trailEpoch: 0,
    physicsErrorCount: 0, physicsPumpMs: 0, aircraft: [],
  };
}

export function emptyAircraft(): SnapshotAircraftData {
  return {
    labelIndex: 0, flying: 0, dead: 0, sunk: 0, outOfBounds: 0,
    x: 0, y: 0, z: 0,
    fwdX: 1, fwdY: 0, fwdZ: 0,
    leftX: 0, leftY: 1, leftZ: 0,
    upX: 0, upY: 0, upZ: 1,
    velX: 0, velY: 0, velZ: 0,
    pitch: 0, bank: 0, asi: 0, vs: 0,
    throttle: 0, engineOn: 0, headlightsOn: 0,
    aileron: 0, elevator: 0, rudder: 0,
    flapSelector: 0, flapPositionDegrees: 0,
    brakeLeft: 0, brakeRight: 0,
    trim: 0, altitude: 0, heading: 0,
    hasChoices: 0, choice0: 0, choice1: 0, choice2: 0, choice3: 0,
    handFresh: 0,
    hasDirections: 0, dir0: 0, dir1: 0, dir2: 0, dir3: 0,
  };
}

export function writeSnapshot(f64: Float64Array, data: RenderSnapshot): void {
  f64[G.count] = Math.min(SNAPSHOT_MAX_AIRCRAFT, data.count);
  f64[G.selected] = data.selected;
  f64[G.stage] = data.stage;
  f64[G.lessonIndex] = data.lessonIndex;
  f64[G.lessonCount] = data.lessonCount;
  f64[G.attempt] = data.attempt;
  f64[G.seconds] = data.seconds;
  f64[G.finished] = data.finished;
  f64[G.score] = data.score;
  f64[G.scoreByInstructor] = data.scoreByInstructor;
  f64[G.flying] = data.flying;
  f64[G.controlsMode] = data.controlsMode;
  f64[G.instructorAtControls] = data.instructorAtControls;
  f64[G.sunk] = data.sunk;
  f64[G.lessonScore] = data.lessonScore;
  f64[G.correctionCount] = data.correctionCount;
  f64[G.pairCount] = data.pairCount;
  f64[G.aliveCount] = data.aliveCount;
  f64[G.births] = data.births;
  f64[G.obituaries] = data.obituaries;
  f64[G.flockSize] = data.flockSize;
  f64[G.simSeconds] = data.simSeconds;
  f64[G.singularityGoal] = data.singularityGoal;
  f64[G.singularityRounds] = data.singularityRounds;
  f64[G.isWaves] = data.isWaves;
  f64[G.twinAsi] = data.twinAsi;
  f64[G.twinAltitude] = data.twinAltitude;
  f64[G.twinVsi] = data.twinVsi;
  f64[G.twinHeading] = data.twinHeading;
  f64[G.twinPitch] = data.twinPitch;
  f64[G.twinBank] = data.twinBank;
  f64[G.hasTwin] = data.hasTwin;
  f64[G.wavesInstructorAtControls] = data.wavesInstructorAtControls;
  f64[G.phaseIndex] = data.phaseIndex;
  f64[G.trailEpoch] = data.trailEpoch;
  f64[G.physicsErrorCount] = data.physicsErrorCount;
  f64[G.physicsPumpMs] = data.physicsPumpMs;
  const count = Math.min(SNAPSHOT_MAX_AIRCRAFT, data.aircraft.length);
  for (let i = 0; i < count; i++) {
    const src = data.aircraft[i]!;
    const base = SNAPSHOT_GLOBAL_FIELDS + i * SNAPSHOT_AIRCRAFT_FIELDS;
    for (const key of Object.keys(A) as (keyof typeof A)[]) {
      f64[base + A[key]] = src[key];
    }
  }
}

export function readSnapshot(f64: Float64Array, tick: number,
                             timeMs: number): RenderSnapshot {
  const out = emptySnapshot();
  out.tick = tick;
  out.timeMs = timeMs;
  out.count = Math.max(0, Math.min(SNAPSHOT_MAX_AIRCRAFT,
    Math.round(f64[G.count] ?? 0)));
  out.selected = Math.round(f64[G.selected] ?? 0);
  out.stage = Math.round(f64[G.stage] ?? 0);
  out.lessonIndex = Math.round(f64[G.lessonIndex] ?? 0);
  out.lessonCount = Math.round(f64[G.lessonCount] ?? 0);
  out.attempt = Math.round(f64[G.attempt] ?? 0);
  out.seconds = f64[G.seconds] ?? 0;
  out.finished = Math.round(f64[G.finished] ?? 0);
  out.score = f64[G.score] ?? -1;
  out.scoreByInstructor = Math.round(f64[G.scoreByInstructor] ?? 0);
  out.flying = Math.round(f64[G.flying] ?? 0);
  out.controlsMode = Math.round(f64[G.controlsMode] ?? 0);
  out.instructorAtControls = Math.round(f64[G.instructorAtControls] ?? 0);
  out.sunk = Math.round(f64[G.sunk] ?? 0);
  out.lessonScore = f64[G.lessonScore] ?? -1;
  out.correctionCount = Math.round(f64[G.correctionCount] ?? 0);
  out.pairCount = Math.round(f64[G.pairCount] ?? 0);
  out.aliveCount = Math.round(f64[G.aliveCount] ?? 0);
  out.births = Math.round(f64[G.births] ?? 0);
  out.obituaries = Math.round(f64[G.obituaries] ?? 0);
  out.flockSize = Math.round(f64[G.flockSize] ?? 0);
  out.simSeconds = f64[G.simSeconds] ?? 0;
  out.singularityGoal = Math.round(f64[G.singularityGoal] ?? 0);
  out.singularityRounds = Math.round(f64[G.singularityRounds] ?? 0);
  out.isWaves = Math.round(f64[G.isWaves] ?? 0);
  out.twinAsi = f64[G.twinAsi] ?? 0;
  out.twinAltitude = f64[G.twinAltitude] ?? 0;
  out.twinVsi = f64[G.twinVsi] ?? 0;
  out.twinHeading = f64[G.twinHeading] ?? 0;
  out.twinPitch = f64[G.twinPitch] ?? 0;
  out.twinBank = f64[G.twinBank] ?? 0;
  out.hasTwin = Math.round(f64[G.hasTwin] ?? 0);
  out.wavesInstructorAtControls = Math.round(f64[G.wavesInstructorAtControls] ?? 0);
  out.phaseIndex = Math.round(f64[G.phaseIndex] ?? 0);
  out.trailEpoch = Math.round(f64[G.trailEpoch] ?? 0);
  out.physicsErrorCount = Math.max(0,
    Math.round(f64[G.physicsErrorCount] ?? 0));
  out.physicsPumpMs = Math.max(0, f64[G.physicsPumpMs] ?? 0);
  for (let i = 0; i < out.count; i++) {
    const base = SNAPSHOT_GLOBAL_FIELDS + i * SNAPSHOT_AIRCRAFT_FIELDS;
    const src = emptyAircraft();
    for (const key of Object.keys(A) as (keyof typeof A)[]) {
      src[key] = f64[base + A[key]] ?? 0;
    }
    out.aircraft.push(src);
  }
  return out;
}

export interface SnapshotStatusStrings {
  readonly labels: readonly string[];
  readonly school: {
    readonly narration: string;
    readonly lessonName: string;
    readonly goalName: string;
    readonly elementName: string;
    readonly picLabel: string;
    readonly secondSeatLabel: string;
    readonly studentLabel: string;
    readonly picValue: string;
    readonly secondSeatValue: string;
    readonly failureReason: string | null;
    readonly failedWaypoint: string | null;
    readonly currentScenario: string;
    readonly wiki: {
      readonly title: string;
      readonly goal: string;
      readonly elements: readonly string[];
      readonly goals: readonly string[];
    };
  };
  readonly waves: {
    readonly singularityGoal: string;
    readonly selectedSeating: { readonly pic: string; readonly secondSeat: string } | null;
    readonly wiki: {
      readonly title: string;
      readonly goal: string;
      readonly elements: readonly string[];
      readonly goals: readonly string[];
    };
  };
}
