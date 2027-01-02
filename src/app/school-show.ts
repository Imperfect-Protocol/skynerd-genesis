/**
 * THE FLIGHT SCHOOL SHOW — the classroom's ONE aircraft, whose levers
 * belong to whoever the CONTROLS DROPDOWN says (sticky per aircraft,
 * switchable any tick): the AI, the instructor, or a both-mode (the
 * AI suggests and learns while the instructor flies, or the AI flies
 * under the instructor's guardian). The instructor's ideal path flies
 * invisibly beside — the delta column's reference and the error
 * wave's teaching source. Attempts repeat endlessly: a flight ends,
 * the result holds a moment, and the next attempt begins.
 */
import {
  FlightSchool, SoloFlight, InstructorTwin, gradeName, DECISION_EVERY,
  SCHOOL_DT, makeFreeFlightLesson, makeFreeFlight1500Lesson,
  type Lesson, type GoalReportRow, RNG0_STATE, RNG0_INC,
} from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import type { TensorStateView } from "../learning/servo-tensor.js";
import { AiPilot } from "../learning/pilot.js";
import { TRIM_SPEED, springStickTowardNeutral } from "../learning/flight.js";
import { NumpyPcg64 } from "../core/rng.js";
import { Aircraft } from "../physics/aircraft.js";
import { Scene, type SceneAircraft } from "./scene.js";
import { hudDelta, readoutOf, type HudDelta } from "./hud-delta.js";
import type { ControlMode } from "../learning/guardian.js";
import { controlModeLabel } from "../learning/guardian.js";
import { ControlTrace, surfaceAoAsFromDiag } from "./control-trace.js";
import { AstraMonitor } from "./astra-monitor.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import { getAiBaselineSnapshot } from "./weights-store.js";
import {
  cloneUnifiedSnapshot, type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import {
  makeUnifiedBrainFromSnapshot,
} from "./unified-brain.js";
import { PRETRAIN_STUDENTS } from "./pretrain-orchestrator.js";
import { PlayRecorder } from "./play-recorder.js";
import {
  CorrectionRecorder, type CorrectionRowInput,
} from "./correction-recorder.js";
import {
  DEFAULT_PIC, DEFAULT_SECOND_SEAT, resolveSeating, seatingFromLegacy,
  resolveSecondSeat,
} from "./seating.js";
import { LandscapeCollision } from "./landscape-collision.js";

const TRAIL_CAP = 1200;
function picLabelOf(value: string): string {
  if (value === "player") return "Player";
  if (value === "instructor") return "Instructor";
  if (value === "ai") return "AI";
  if (value.startsWith("student:")) return `Student ${value.slice(8)}`;
  return value;
}

function secondSeatLabelOf(value: string): string {
  if (value === "none") return "None";
  if (value === "instructor") return "Instructor";
  if (value === "player") return "Player";
  if (value === "ai") return "AI";
  if (value.startsWith("student:")) return `Student ${value.slice(8)}`;
  return value;
}


/** The narration phrase for each lesson ("Instructor demonstrates …"). */
export const LESSON_PHRASES: Record<string, string> = {
  takeoff: "takeoff",
  level_cruise: "level cruise",
  climb_to_5000: "climb 1000 ft to 1500 ft",
  descend_to_1000: "descend 1500 ft to 1000 ft",
  turn_left_180: "turn left",
  turn_right_180: "turn right",
  head_to: "head to the target heading",
  climbing_turn_left_180: "climbing turn left",
  climbing_turn_right_180: "climbing turn right",
  descending_turn_left_180: "descending turn left",
  descending_turn_right_180: "descending turn right",
  steep_turn_left_180: "steep turn left",
  steep_turn_right_180: "steep turn right",
  steep_climbing_turn_left_180: "steep climbing turn left",
  steep_climbing_turn_right_180: "steep climbing turn right",
  steep_descending_turn_left_180: "steep descending turn left",
  steep_descending_turn_right_180: "steep descending turn right",
  stall_recovery: "stall recovery",
  spin_recovery_left: "spin recovery left",
  spin_recovery_right: "spin recovery right",
  comprehensive: "the comprehensive flight",
};

/**
 * The HIGHER-LEVEL GOAL each maneuver realizes — what the student knows
 * they are trying to achieve while they choose the element.
 */
export const GOAL_PHRASES: Record<string, string> = {
  takeoff: "take off from the runway",
  level_cruise: "hold level cruise",
  climb_to_5000: "climb 1000 ft to 1500 ft",
  descend_to_1000: "descend 1500 ft to 1000 ft",
  turn_left_180: "turn left 180\u00b0",
  turn_right_180: "turn right 180\u00b0",
  head_to: "capture and hold an absolute heading",
  climbing_turn_left_180: "turn left 180\u00b0 while climbing",
  climbing_turn_right_180: "turn right 180\u00b0 while climbing",
  descending_turn_left_180: "turn left 180\u00b0 while descending",
  descending_turn_right_180: "turn right 180\u00b0 while descending",
  steep_turn_left_180: "steep turn left 180\u00b0",
  steep_turn_right_180: "steep turn right 180\u00b0",
  steep_climbing_turn_left_180: "steep turn left 180\u00b0 while climbing",
  steep_climbing_turn_right_180: "steep turn right 180\u00b0 while climbing",
  steep_descending_turn_left_180: "steep turn left 180\u00b0 while descending",
  steep_descending_turn_right_180: "steep turn right 180\u00b0 while descending",
  stall_recovery: "recover from the stall",
  spin_recovery_left: "recover from the spin",
  spin_recovery_right: "recover from the right spin",
  comprehensive: "fly the whole flight: takeoff, climb, turns, steeps, stall, and both spins",
};

/** What the classroom is doing right now: flying the attempt, or
 * holding the finished result before the next one. */
export type ShowStage = "flight" | "hold";

const DT = SCHOOL_DT;
/** Once a flight is done, the result shows this long before the next
 * attempt begins. */
const HOLD_S = 3.0;

export interface SchoolMoment {
  stage: ShowStage;
  narration: string;
  lessonName: string;
  lessonIndex: number;      // 1-based, within the curriculum
  lessonCount: number;      // the curriculum size
  attempt: number;          // which attempt of this maneuver (1 = first)
  seconds: number;          // seconds into the current attempt
  /** The higher-level goal being realized ("take off from the runway"). */
  goalName: string;
  /** The element being flown now — the AI's chosen one. */
  elementName: string;
  /** The attempt is over (the result shows until the next one). */
  finished: boolean;
  /** The attempt's goal score, once it finished (0-6). */
  score: number | null;
  /** The last attempt was the instructor's hands (shown, not graded). */
  scoreByInstructor: boolean;
  /** The machine is in the air right now. */
  flying: boolean;
  /** Whose hands the controls dropdown put on the levers. */
  controlsMode: ControlMode;
  /** Human labels of the independent PIC / Second Seat selections. */
  picLabel: string;
  secondSeatLabel: string;
  /** Compatibility alias for secondSeatLabel. */
  studentLabel: string;
  /** The instructor's hand is on the levers right now (a takeover in
   *  the guarded mode included). */
  instructorAtControls: boolean;
  /** The flight ended in water (`sunk`, blue) rather than crash/landed. */
  sunk: boolean;
  /** Flight failure reason (e.g. "waypoint-timeout"), or null. */
  failureReason: string | null;
  /** The waypoint label that failed, if any. */
  failedWaypoint: string | null;
}

/** Attempt cap for player-only flights (no demonstration pass to time against). */
const PLAYER_ONLY_CAP_S = 600.0;

/** One 100 Hz telemetry row for a play session (pure observation). */
function playSample(flight: SoloFlight, lesson: string,
                    surfaceAoA: Readonly<Record<string, number>>) {
  const aircraft = flight.aircraft;
  const body = aircraft.body;
  const diag = body.lastDiag;
  const hand = flight.handInputs;
  const stall: Record<string, number> = {};
  for (const surface of diag?.surfaces ?? []) {
    stall[surface.name] = surface.stalled ? 1 : 0;
  }
  return {
    t: flight.seconds,
    lesson,
    element: flight.chosenElement.name,
    cmd: Array.from(aircraft.handCommands),
    pos: Array.from(aircraft.surfacePositions),
    p: [body.position.x, body.position.y, body.position.z],
    v: [body.velocity.x, body.velocity.y, body.velocity.z],
    att: [aircraft.pitch, body.bank, aircraft.heading],
    rates: [body.rateP, body.rateQ, body.rateR],
    asi: aircraft.asi,
    alpha: diag?.alpha ?? 0.0,
    beta: diag?.beta ?? 0.0,
    alt: aircraft.altitude,
    aoa: surfaceAoA,
    stall,
    dirs: hand.playerDirections === undefined ? null
      : Array.from(hand.playerDirections ?? []),
    trim: hand.trim ?? null,
    flapSelector: aircraft.flapSelector,
    flapPositionDeg: aircraft.flapPositionDegrees,
    brakeLeft: aircraft.brakeLeft,
    brakeRight: aircraft.brakeRight,
  };
}

/** One 100 Hz correction-recording row while Second Seat = Player is active. */
function correctionSample(
  flight: SoloFlight,
  surfaceAoA: Readonly<Record<string, number>>,
): CorrectionRowInput {
  const aircraft = flight.aircraft;
  const body = aircraft.body;
  const diag = body.lastDiag;
  const stall: Record<string, number> = {};
  for (const surface of diag?.surfaces ?? []) {
    stall[surface.name] = surface.stalled ? 1 : 0;
  }
  const hand = flight.handInputs;
  const gust = body.gustSample();
  const controls = (values: ArrayLike<number>): [number, number, number, number] =>
    [values[0] ?? 0, values[1] ?? 0, values[2] ?? 0, values[3] ?? 0];
  const vec3 = (values: ArrayLike<number>): [number, number, number] =>
    [values[0] ?? 0, values[1] ?? 0, values[2] ?? 0];
  return {
    tick: flight.tick,
    time: flight.seconds,
    picControls: controls(flight.picControls),
    playerCorrection: controls(flight.playerCorrection),
    finalControls: controls(aircraft.handCommands),
    surfaces: controls(aircraft.surfacePositions),
    position: vec3([body.position.x, body.position.y, body.position.z]),
    velocity: vec3([body.velocity.x, body.velocity.y, body.velocity.z]),
    attitude: [aircraft.pitch, body.bank, aircraft.heading],
    rates: [body.rateP, body.rateQ, body.rateR],
    asi: aircraft.asi,
    alpha: diag?.alpha ?? 0.0,
    beta: diag?.beta ?? 0.0,
    altitude: aircraft.altitude,
    vsi: aircraft.vsi,
    surfaceAoA: { ...surfaceAoA },
    stall,
    flapSelector: aircraft.flapSelector,
    flapPositionDeg: aircraft.flapPositionDegrees,
    brakeLeft: aircraft.brakeLeft,
    brakeRight: aircraft.brakeRight,
    trim: hand.trim ?? 0.0,
    gustWind: vec3([gust.wind.x, gust.wind.y, gust.wind.z]),
    gustAlpha: { ...gust.surfaceAlpha },
  };
}

/**
 * The flight school show: ONE aircraft, one controls dropdown choice.
 */
export class FlightSchoolShow {
  readonly lessonNames: readonly string[];
  /** The classroom's world: the ONE aircraft. */
  readonly scene = new Scene();
  /** The report card's live bookkeeping: the AI's own results (the
   *  instructor's attempts are shown but never graded). */
  readonly scores = new Map<string, number>();
  readonly goalReports = new Map<string, GoalReportRow[]>();
  readonly attempts = new Map<string, number>();
  /** Deterministic correction recorder for Second Seat = Player sessions. */
  readonly correctionRecorder = new CorrectionRecorder();
  private currentAttemptId = "";
  private flight: SoloFlight | null = null;
  /** Ticks the finished result holds before the next attempt. */
  private hold = 0;
  private lesson: Lesson;
  private entry: SceneAircraft;
  private lastScore: number | null = null;
  private lastScoreByInstructor = false;
  private readonly tensorMonitor: AstraMonitor;
  /** The school's monotonic epoch — each attempt's teach pulses land
   * in the next epoch, keeping the memory time-ordered. */
  private demoEpoch = 0;
  /** The classroom's dice, shared by the attempts. */
  private readonly rng = new NumpyPcg64(RNG0_STATE, RNG0_INC);
  /** THE CONTROLS DROPDOWN's sticky choice — one aircraft, one mode,
   *  carried across attempts. The classroom's default is SOLO: AI —
   *  the student flies alone while the instructor's ideal path stays
   *  invisible beside it for grading and the delta. */
  controlsMode: ControlMode =
    resolveSeating(DEFAULT_PIC, DEFAULT_SECOND_SEAT).mode;
  private picChoice: string = DEFAULT_PIC;
  private secondSeatChoice: string = DEFAULT_SECOND_SEAT;
  private freeFlightActive = false;
  private freeFlightLanded = false;
  private freeFlightFailed = false;
  private freeFlightFailureReason: string | null = null;
  private lastFailureReason: string | null = null;
  private lastFailedWaypoint: string | null = null;
  private freeFlightKind: "runway" | "1500" = "runway";
  private readonly freeFlightLesson: Lesson;
  private readonly freeFlight1500Lesson: Lesson;

  /** CANONICAL 5 WHOLE-MODEL INSTANCES: instance 0 = AI (pristine
   *  loaded CSV model), instances 1..N = Student 1..N (persistent
   *  fine-tuned whole-model copies). */
  readonly aiModel: UnifiedNetworkSnapshot;
  readonly studentModels: readonly UnifiedNetworkSnapshot[];
  readonly modelCopies: readonly UnifiedNetworkSnapshot[];
  /** Separate learning-only copy for Student = AI so AI stays pristine. */
  private readonly aiLearningModel: UnifiedNetworkSnapshot;
  private ephemeralStudentModel: UnifiedNetworkSnapshot | null = null;
  private ephemeralStudentIndex = -1;
  /** Legacy placeholder pilot runtime for non-model roles/legacy modes. */
  readonly student: AiPilot;
  /** The PIC's whole-model index: 0 = AI, i = Student i. */
  private activePicIndex = 0;
  /** The learning-only Student selection: null = None, 0 = AI, i = Student i. */
  private activeStudentIndex: number | null = null;
  private readonly freeFlightSchool: FlightSchool;

  constructor(readonly school: FlightSchool,
              brain: UnifiedNetworkSnapshot,
              private readonly aiEnabled: boolean = true,
              readonly recorder: PlayRecorder | null = null,
              students: readonly UnifiedNetworkSnapshot[] = []) {
    this.aiModel = brain;
    this.tensorMonitor = new AstraMonitor(DEFAULT_PROFILE, undefined,
      undefined, brain);
    this.studentModels = [...students];
    this.modelCopies = [brain, ...students];
    this.aiLearningModel = cloneUnifiedSnapshot(brain);

    this.lessonNames = [...school.lessons.keys()];
    this.lesson = school.lessons.values().next().value!;
    const collision = new LandscapeCollision();
    school.world.setCollision(collision);
    this.freeFlightSchool = new FlightSchool(school.instruments, undefined, {
      gustSeed: school.gustSeed, halfExtent: 9000.0,
      synchronousDryRun: school.synchronousDryRun,
    });
    this.freeFlightSchool.world.setCollision(collision);
    this.freeFlightLesson = makeFreeFlightLesson(this.freeFlightSchool.gustSeed);
    this.freeFlight1500Lesson =
      makeFreeFlight1500Lesson(this.freeFlightSchool.gustSeed);
    this.student = new AiPilot({ seedRng: this.rng,
      decisionEvery: DECISION_EVERY, spring: springStickTowardNeutral });
    this.entry = this.scene.add({
      label: "Aircraft",
      aircraft: new Aircraft(this.lesson.spawn()),
      hand: { choices: null, fresh: false },
      trail: [], flying: false, dead: false,
    });
    this.startFlight();
  }

  static withFreshPolicy(): FlightSchoolShow {
    const baseline = getAiBaselineSnapshot();
    if (baseline === null) {
      throw new Error("FlightSchoolShow: unified network weights not loaded");
    }
    const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
      undefined, { gustSeed: baseline.trainingSeed });
    const students = Array.from({ length: PRETRAIN_STUDENTS },
      () => cloneUnifiedSnapshot(baseline));
    return new FlightSchoolShow(school, baseline, true, null, students);
  }

  /** Begin the next attempt of the chosen maneuver, from its start
   * (the lesson's spawn: the runway for takeoff, level flight at
   * 3000 ft / 80 mph for everything else), in the controls mode the
   * dropdown last chose. */
  private startFlight(): void {
    this.controlTrace.clear();
    this.tensorMonitor.resetChartState();
    this.lastFailureReason = null;
    this.lastFailedWaypoint = null;
    const twin = new InstructorTwin(this.lesson);
    const brains = this.buildBrains();
    const school = this.freeFlightActive ? this.freeFlightSchool : this.school;
    const attemptEpoch = this.demoEpoch++;
    this.currentAttemptId = `${this.lesson.name}-${attemptEpoch}`;
    if (this.correctionRecorder.active) {
      this.correctionRecorder.endRun("new-flight");
    }
    this.flight = new SoloFlight(school, this.lesson, this.student,
                                 this.rng, attemptEpoch,
                                 this.controlsMode, twin,
                                 brains.picBrain ?? undefined,
                                 this.aiEnabled ? undefined : PLAYER_ONLY_CAP_S,
                                 this.aiEnabled && !this.freeFlightActive,
                                 this.freeFlightActive,
                                 brains.studentBrain,
                                 brains.secondSeatKind);
    this.entry = this.scene.replace(this.entry, {
      label: "Aircraft",
      aircraft: this.flight.aircraft,
      hand: { choices: null, fresh: false },
      trail: [], flying: true, dead: false, sunk: false,
    });
  }

  private makeBrain(snapshot: UnifiedNetworkSnapshot, learning: boolean) {
    if (!this.aiEnabled) {
      return null;
    }
    return makeUnifiedBrainFromSnapshot(snapshot, this.lesson.name, learning);
  }

  private buildPicBrain(): ReturnType<typeof makeUnifiedBrainFromSnapshot> {
    if (!this.aiEnabled || this.controlsMode !== "ai") {
      return null;
    }
    if (this.activePicIndex === 0) {
      // AI instance 0: pristine loaded weights, never learns in flight.
      return this.makeBrain(this.aiModel, false);
    }
    const snapshot = this.studentModels[this.activePicIndex - 1];
    return snapshot === undefined ? null : this.makeBrain(snapshot, true);
  }

  private buildSecondSeat(): {
    kind: "none" | "instructor" | "player" | "model";
    brain: ReturnType<typeof makeUnifiedBrainFromSnapshot>;
  } {
    const second = resolveSecondSeat(this.secondSeatChoice);
    if (second.kind !== "model" || second.brainIndex === null
        || !this.aiEnabled) {
      return { kind: second.kind, brain: null };
    }
    const studentIndex = second.brainIndex;
    if (studentIndex === 0) {
      // AI is comparison-only and permanently pristine: no learning.
      return { kind: "model", brain: this.makeBrain(this.aiModel, false) };
    }
    const sameAsPic = this.controlsMode === "ai"
      && studentIndex === this.activePicIndex;
    if (sameAsPic) {
      if (this.ephemeralStudentIndex !== studentIndex
          || this.ephemeralStudentModel === null) {
        const source = this.studentModels[studentIndex - 1];
        this.ephemeralStudentModel = source === undefined ? null
          : cloneUnifiedSnapshot(source);
        this.ephemeralStudentIndex = studentIndex;
      }
      return {
        kind: "model",
        brain: this.ephemeralStudentModel === null ? null
          : this.makeBrain(this.ephemeralStudentModel, true),
      };
    }
    const snapshot = this.studentModels[studentIndex - 1];
    return {
      kind: "model",
      brain: snapshot === undefined ? null : this.makeBrain(snapshot, true),
    };
  }

  private buildStudentBrain(): ReturnType<typeof makeUnifiedBrainFromSnapshot> {
    return this.buildSecondSeat().brain;
  }

  /** PIC determines the flying whole model; Student selects a separate
   *  learning-only whole model that never receives the levers. */
  private buildBrains(): {
    picBrain: ReturnType<typeof makeUnifiedBrainFromSnapshot>;
    studentBrain: ReturnType<typeof makeUnifiedBrainFromSnapshot>;
    secondSeatKind: "none" | "instructor" | "player" | "model";
  } {
    const second = this.buildSecondSeat();
    return {
      picBrain: this.buildPicBrain(),
      studentBrain: second.brain,
      secondSeatKind: second.kind,
    };
  }

  /**
   * Fly the chosen maneuver from its beginning: a fresh attempt, in
   * the controls mode the dropdown holds.
   */
  flyLesson(name: string): void {
    const lesson = this.school.lessons.get(name);
    if (lesson === undefined) {
      throw new Error(`unknown lesson: ${name}`);
    }
    this.flight?.release();
    this.flight = null;
    this.hold = 0;
    this.lesson = lesson;
    this.freeFlightActive = false;
    this.freeFlightLanded = false;
    this.freeFlightFailed = false;
    this.freeFlightFailureReason = null;
    this.lastScore = null;
    this.lastScoreByInstructor = false;
    this.startFlight();
  }

  enterFreeFlight(kind: "runway" | "1500" = "runway"): void {
    this.flight?.release();
    this.flight = null;
    this.hold = 0;
    this.freeFlightKind = kind;
    this.lesson = kind === "1500"
      ? this.freeFlight1500Lesson : this.freeFlightLesson;
    this.freeFlightActive = true;
    this.freeFlightLanded = false;
    this.freeFlightFailed = false;
    this.freeFlightFailureReason = null;
    this.lastScore = null;
    this.lastScoreByInstructor = false;
    this.startFlight();
  }

  restartFreeFlight(): void {
    this.enterFreeFlight(this.freeFlightKind);
  }

  /** The next-maneuver button: fly the next maneuver from its
   *  beginning (the curriculum wraps at the end). */
  skipToNextManeuver(): void {
    if (this.freeFlightActive) {
      return;
    }
    const index = this.lessonNames.indexOf(this.lesson.name);
    this.flyLesson(this.lessonNames[(index + 1) % this.lessonNames.length]);
  }

  /** The scenario dropdown: the chosen maneuver, flown from the
   *  beginning. */
  switchToManeuver(name: string): void {
    this.flyLesson(name);
  }

  /** Single source of truth for the school's current maneuver id. */
  currentScenario(): string {
    return this.lesson.name;
  }

  /** The controls dropdown: whose hands are on the ONE aircraft's
   * levers. Sticky — it survives every attempt and every switch. */
  setControlsMode(mode: ControlMode): void {
    this.applyControlMode(mode);
    this.syncSeatingFromMode(mode);
  }

  private applyControlMode(mode: ControlMode): void {
    this.controlsMode = mode;
    if (this.flight !== null) {
      this.flight.controlsMode = mode;
    }
  }

  private syncSeatingFromMode(mode: ControlMode): void {
    const index = this.activePicIndex;
    switch (mode) {
      case "player":
        this.picChoice = "player"; this.secondSeatChoice = "none"; break;
      case "instructor":
        this.picChoice = "instructor"; this.secondSeatChoice = "none"; break;
      case "ai":
        this.picChoice = index > 0 ? `student:${index}` : "ai";
        this.secondSeatChoice = "none"; break;
      case "both-player":
        this.picChoice = "player"; this.secondSeatChoice = "ai"; break;
      case "both-suggest":
        this.picChoice = "instructor"; this.secondSeatChoice = "ai"; break;
      case "both-guarded":
        this.picChoice = "ai"; this.secondSeatChoice = "ai"; break;
    }
  }

  get picValue(): string {
    return this.picChoice;
  }

  get secondSeatValue(): string {
    return this.secondSeatChoice;
  }

  /** Compatibility alias for secondSeatValue. */
  get studentValue(): string {
    return this.secondSeatChoice;
  }

  setPic(value: string): void {
    this.picChoice = value;
    this.applySeating("pic");
  }

  setSecondSeat(value: string): void {
    this.secondSeatChoice = value;
    this.applySeating("second");
  }

  /** Compatibility alias for setSecondSeat. */
  setStudentChoice(value: string): void {
    this.setSecondSeat(value);
  }

  setSeating(pic: string, secondSeat: string): void {
    this.picChoice = pic;
    this.secondSeatChoice = secondSeat;
    this.applySeating("both");
  }

  private applySeating(changed: "pic" | "second" | "both"): void {
    const resolved = resolveSeating(this.picChoice, this.secondSeatChoice);
    const max = this.studentModels.length;
    this.activePicIndex = resolved.brainIndex > 0
      && resolved.brainIndex <= max ? resolved.brainIndex : 0;
    const studentIndex = resolved.secondSeatBrainIndex;
    this.activeStudentIndex = studentIndex !== null && studentIndex > 0
      && studentIndex <= max ? studentIndex : studentIndex;
    this.applyControlMode(resolved.mode);
    if (changed === "second" && this.correctionRecorder.active) {
      this.correctionRecorder.endRun("second-seat-changed");
    }
    if (this.flight !== null) {
      if (changed === "pic") {
        this.flight.setPicBrain(this.buildPicBrain());
      } else if (changed === "second") {
        const second = this.buildSecondSeat();
        this.flight.setSecondSeat(second.kind, second.brain);
      } else {
        const brains = this.buildBrains();
        this.flight.setPicBrain(brains.picBrain);
        this.flight.setSecondSeat(brains.secondSeatKind, brains.studentBrain);
      }
    }
  }

  /** Legacy encoded selection: `mode` or `mode#student` (1-based). */
  get controlsValue(): string {
    return this.activePicIndex > 0
      ? `${this.controlsMode}#${this.activePicIndex}`
      : this.controlsMode;
  }

  setControlsSelection(value: string): void {
    const seating = seatingFromLegacy(value);
    this.picChoice = seating.pic;
    this.secondSeatChoice = seating.student;
    this.applySeating("both");
  }

  /** The PIC's whole model snapshot (null for Player/Instructor). */
  get picModelSnapshot(): UnifiedNetworkSnapshot | null {
    if (this.controlsMode !== "ai") {
      return null;
    }
    if (this.activePicIndex === 0) {
      return this.aiModel;
    }
    return this.studentModels[this.activePicIndex - 1] ?? null;
  }

  /** The active model's whole snapshot (for AstraMonitor). */
  get activeModelSnapshot(): UnifiedNetworkSnapshot {
    if (this.controlsMode === "ai" && this.activePicIndex > 0) {
      return this.studentModels[this.activePicIndex - 1] ?? this.aiModel;
    }
    const second = resolveSecondSeat(this.secondSeatChoice);
    if (second.brainIndex !== null && second.brainIndex > 0) {
      return this.studentModels[second.brainIndex - 1] ?? this.aiModel;
    }
    if (second.brainIndex === 0) {
      return this.aiLearningModel;
    }
    return this.aiModel;
  }

  /** The machine's scene entry (its aircraft + flight trail). */
  get aircraftEntry(): SceneAircraft {
    return this.entry;
  }

  /** THE AI STATE LOG's subject: the machine's tensor network view
   *  (null while the result holds between attempts). */
  get aircraftStateView(): TensorStateView | null {
    return this.flight === null ? null : this.flight.stateView();
  }

  /** The AI State chart's 10 ms instructor/AI lever history. Fresh
   *  per attempt; read-only to the chart. */
  readonly controlTrace = new ControlTrace();

  /** The instructor twin's current aircraft (for the snapshot HUD delta). */
  get twinAircraft(): Aircraft | null {
    return this.flight === null ? null : this.flight.twinAircraft;
  }

  /** The flying attempt's current phase index (for AstraMonitor). */
  get phaseIndex(): number {
    return this.flight === null ? 0 : this.flight.cursor.index;
  }

  /** The Astra monitor's read-only subject: the flying aircraft and its
   *  simulation tick (null while the result holds between attempts). */
  get monitorSubject(): {
    aircraft: Aircraft; tick: number;
    missionName: string; phaseIndex: number;
  } | null {
    return this.flight === null ? null : {
      aircraft: this.flight.aircraft,
      tick: this.flight.tick,
      missionName: this.lesson.name,
      phaseIndex: this.flight.cursor.index,
    };
  }

  /** The PIC-vs-Student delta column (legacy alias kept). */
  get picVsStudentDelta(): HudDelta | null {
    if (this.flight === null) {
      return null;
    }
    return hudDelta(readoutOf(this.entry.aircraft),
                    readoutOf(this.flight.twinAircraft));
  }

  get instructorDelta(): HudDelta | null {
    return this.picVsStudentDelta;
  }

  /** The wiki tab's scenario description: the current lesson's title,
   *  its higher-level goal, its element chain, and its known goals. */
  get wiki(): {
    title: string; goal: string;
    elements: readonly string[]; goals: readonly string[];
  } {
    if (this.freeFlightActive) {
      const start1500 = this.freeFlightKind === "1500";
      return {
        title: start1500 ? "free flight: 1500ft" : "free flight: runway",
        goal: start1500
          ? "start at 1500 ft, fly freely, and land to a full stop"
          : "take off from the runway, fly freely, and land to a full stop",
        elements: ["free flight"],
        goals: [start1500 ? "start at 1500 ft" : "take off from the runway",
                "fly freely", "land and stop on the ground"],
      };
    }
    const goals = this.lesson.phases.flatMap((phase) =>
      phase.goals?.map((goal) => goal.label) ?? []);
    return {
      title: LESSON_PHRASES[this.lesson.name] ?? this.lesson.name,
      goal: GOAL_PHRASES[this.lesson.name] ?? this.lesson.name,
      elements: this.lesson.phases.map((phase) => phase.label),
      goals,
    };
  }

  /** The entry to follow: the ONE aircraft, on the ground or in the
   *  air — it is all the classroom has. */
  get flyingEntry(): SceneAircraft {
    return this.entry;
  }

  get moment(): SchoolMoment {
    const phrase = this.freeFlightActive ? "free flight"
      : LESSON_PHRASES[this.lesson.name] ?? this.lesson.name;
    const flying = this.flight !== null;
    const finished = this.freeFlightActive
      ? this.freeFlightLanded || this.freeFlightFailed : this.hold > 0;
    const mode = this.flight?.controlsMode ?? this.controlsMode;
    const instructorHolds = this.flight?.instructorHolds ?? false;
    const element = this.flight !== null
      ? this.flight.chosenElement.name : "";
    const elementText = element === "" ? "" : ` \u2014 element: ${element}`;
    const whoText = mode === "player"
      ? "the player has the controls"
      : mode === "instructor" || instructorHolds
        ? "the instructor has the controls"
        : mode === "ai" && this.activePicIndex > 0
          ? `Student ${this.activePicIndex} has the controls`
          : mode === "both-player"
            ? "the AI and player have the controls"
            : "the AI has the controls";
    let narration: string;
    if (this.freeFlightActive) {
      const label = this.freeFlightKind === "1500"
        ? "Free Flight: 1500ft" : "Free Flight: Runway";
      if (this.freeFlightLanded) {
        narration = `${label} \u2014 landed and stopped`;
      } else if (this.freeFlightFailed) {
        narration = this.freeFlightFailureReason === "time-cap"
          ? `${label} \u2014 30 min time cap`
          : this.freeFlightFailureReason === "out-of-bounds"
            ? `${label} \u2014 left mission area`
            : this.freeFlightFailureReason === "sunk"
              ? `${label} \u2014 sunk`
              : `${label} \u2014 crashed`;
      } else {
        narration = flying ? `${label} \u00b7 ${whoText}`
          : `${label} \u2014 ready`;
      }
    } else if (finished) {
      const by = this.lastScoreByInstructor ? " (the instructor's hands)" : "";
      const scoreText = this.lastScore !== null
        ? ` \u2014 score ${this.lastScore.toFixed(2)}/6${by}` : "";
      narration = this.lastFailureReason === "waypoint-timeout"
        ? `${phrase} failed \u2014 waypoint timeout`
          + (this.lastFailedWaypoint === null ? ""
            : `: ${this.lastFailedWaypoint}`)
        : `${phrase} finished${scoreText}`;
    } else if (flying) {
      narration = `${phrase}${elementText} \u00b7 ${whoText}`;
    } else {
      narration = `${phrase} \u2014 ready`;
    }
    const lessonIndex = this.lessonNames.indexOf(this.lesson.name) + 1;
    return {
      stage: finished ? "hold" : "flight",
      narration,
      lessonName: this.lesson.name,
      lessonIndex: this.freeFlightActive
        ? this.lessonNames.length + 1 : Math.max(1, lessonIndex),
      lessonCount: this.lessonNames.length,
      attempt: this.freeFlightActive ? 1
        : (this.attempts.get(this.lesson.name) ?? 0) + 1,
      seconds: this.flight?.seconds ?? 0.0,
      goalName: this.freeFlightActive
        ? (this.freeFlightKind === "1500"
          ? "start at 1500 ft, fly freely, and land to a full stop"
          : "take off, fly freely, and land to a full stop")
        : GOAL_PHRASES[this.lesson.name] ?? this.lesson.name,
      elementName: this.freeFlightActive ? "free flight" : element,
      finished,
      score: this.freeFlightActive ? null : this.lastScore,
      scoreByInstructor: this.freeFlightActive
        ? false : this.lastScoreByInstructor,
      flying,
      controlsMode: mode,
      picLabel: picLabelOf(this.picChoice),
      secondSeatLabel: secondSeatLabelOf(this.secondSeatChoice),
      studentLabel: secondSeatLabelOf(this.secondSeatChoice),
      instructorAtControls: instructorHolds,
      sunk: this.freeFlightActive
        ? this.freeFlightFailureReason === "sunk"
          || this.entry.sunk === true
        : this.entry.sunk === true,
      failureReason: this.freeFlightActive
        ? this.freeFlightFailureReason
        : this.lastFailureReason,
      failedWaypoint: this.freeFlightActive
        ? null : this.lastFailedWaypoint,
    };
  }

  /**
   * Advance by one 100 Hz tick — real time, every flight rendered as it
   * flies, no shortcuts. The attempt flies until the machine lands or
   * its plan completes; the result holds a moment; the next attempt
   * begins (endlessly — the classroom never stops).
   */
  step(): void {
    if (this.flight !== null) {
      const flight = this.flight;
      const alive = flight.step();
      // One vertex per 10 ms simulation tick, for BOTH hands — even on
      // the attempt's final tick, so the chart ends where the flight did.
      const outputs = this.aiEnabled
        ? this.tensorMonitor.sampleSeries(flight.aircraft,
            flight.tick, this.lesson.name, flight.cursor.index)
        : {};
      const surfaceAoA = surfaceAoAsFromDiag(flight.aircraft.body.lastDiag);
      this.controlTrace.sample(flight.tick, flight.picControls,
        flight.studentControls, outputs, surfaceAoA);
      this.recorder?.sample(playSample(flight, this.lesson.name, surfaceAoA));
      if (flight.secondSeatIsPlayer) {
        const active = this.correctionRecorder.activeRunMetadata;
        if (active === null
            || active.attemptId !== this.currentAttemptId
            || active.secondSeatChoice !== this.secondSeatChoice
            || active.picChoice !== this.picChoice) {
          this.correctionRecorder.beginRun({
            lesson: this.lesson.name,
            scenario: this.lesson.name,
            picChoice: this.picChoice,
            secondSeatChoice: this.secondSeatChoice,
            attemptId: this.currentAttemptId,
            gustSeed: this.lesson.gustSeed,
            sampleRateHz: 100,
          });
        }
        this.correctionRecorder.record(correctionSample(flight, surfaceAoA));
        if (!alive) {
          this.correctionRecorder.endRun("flight-ended");
        }
      } else if (this.correctionRecorder.active) {
        this.correctionRecorder.endRun("second-seat-inactive");
      }
      if (!alive) {
        this.entry.flying = false;
        if (this.freeFlightActive) {
          this.freeFlightLanded = flight.freeFlightLanded;
          this.freeFlightFailed = flight.freeFlightFailed;
          this.freeFlightFailureReason = flight.freeFlightFailureReason;
          this.entry.dead = flight.freeFlightFailed
            && flight.freeFlightFailureReason !== "out-of-bounds";
          this.entry.sunk = flight.freeFlightFailureReason === "sunk"
            || flight.aircraft.body.sunk;
          this.entry.outOfBounds =
            flight.freeFlightFailureReason === "out-of-bounds";
          this.lastScore = null;
          this.lastScoreByInstructor = false;
          this.flight = null;
          this.hold = 0;
        } else {
          this.entry.dead = this.school.grounded(flight.aircraft.body);
          this.entry.sunk = flight.aircraft.body.sunk;
          this.entry.outOfBounds = false;
          this.lastFailureReason = flight.failureReason;
          this.lastFailedWaypoint = flight.failedWaypoint;
          const byInstructor = flight.controlsMode === "instructor";
          const score = flight.goalScore;
          const name = this.lesson.name;
          this.attempts.set(name, (this.attempts.get(name) ?? 0) + 1);
          this.lastScore = score;
          this.lastScoreByInstructor = byInstructor;
          // The report card grades the AI's own hands only.
          if (!byInstructor) {
            this.scores.set(name, score);
            this.goalReports.set(name, flight.goalVerdicts());
          }
          this.flight = null;
          this.hold = Math.round(HOLD_S / DT);
        }
      } else {
        this.refreshEntry(this.entry, flight);
      }
      return;
    }
    if (this.hold > 0) {
      this.hold -= 1;
      if (this.hold === 0) {
        this.skipToNextManeuver();   // the endless classroom's next turn
      }
    }
  }

  /** Mirror the flying attempt into its scene entry: the hand's
   *  decisions and the path it is carving. */
  private refreshEntry(entry: SceneAircraft, flight: SoloFlight): void {
    entry.hand = flight.handInputs;
    const position = flight.aircraft.body.position;
    entry.trail.push({ x: position.x, y: position.y, z: position.z });
    if (entry.trail.length > TRAIL_CAP) {
      entry.trail.shift();
    }
  }

  /**
   * The report card rows: attempts, score, grade, and EACH MANEUVER'S
   * KNOWN GOALS — the goal list is printed up front (before the flight)
   * and each goal earns its verdict (✓/±/✗) once the AI has flown the
   * maneuver. Rows cover the whole curriculum; when a golden
   * reference is supplied (the boot brain's own scores) each flight
   * is compared against it.
   */
  reportRows(goldenLessons: readonly {
    lesson: string; attempts: number; score: number;
    goals: readonly { label: string; fraction: number }[];
  }[]): Array<{
    lesson: string; attempts: number; score: number | null;
    grade: string | null; goals: string;
    goldenScore: number | null; exact: boolean | null;
  }> {
    const goldens = new Map(goldenLessons.map((g) => [g.lesson, g]));
    const rows: ReturnType<FlightSchoolShow["reportRows"]> = [];
    const names = goldenLessons.length > 0
      ? goldenLessons.map((g) => g.lesson)
      : [...this.school.lessons.keys()];
    for (const name of names) {
      const lesson = this.school.lessons.get(name);
      if (lesson === undefined) {
        continue;
      }
      const golden = goldens.get(name);
      const report = this.goalReports.get(name);
      const score = this.scores.get(name) ?? null;
      const attempts = this.attempts.get(name) ?? 0;
      const goals = (report ?? lesson.phases.flatMap((phase) =>
        phase.goals?.map((goal) => ({
          label: goal.label, fraction: -1.0,
        })) ?? [])).map((goal) =>
        goal.fraction < 0.0
          ? `\u2013 ${goal.label}`
          : `${goal.fraction >= 1.0 ? "\u2713" : goal.fraction >= 0.5 ? "\u00b1" : "\u2717"} ${goal.label}`)
        .join(" \u00b7 ");
      const exact = score !== null && golden !== undefined
        ? Math.abs(score - golden.score) < 5e-4
        : null;
      rows.push({
        lesson: name,
        attempts,
        score,
        grade: score === null ? null : gradeName(score),
        goals,
        goldenScore: golden?.score ?? null,
        exact,
      });
    }
    return rows;
  }
}
