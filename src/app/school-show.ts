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
  SCHOOL_DT, makeFreeFlightLesson,
  type Lesson, type GoalReportRow, RNG0_STATE, RNG0_INC,
} from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { ServoPolicy } from "../learning/servo-tensor.js";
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
import { makeLessonPatternBrain } from "./takeoff-pattern-brain.js";
import { AstraMonitor } from "./astra-monitor.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import { getUnifiedNetwork } from "./weights-store.js";
import { PlayRecorder } from "./play-recorder.js";
import {
  DEFAULT_PIC, DEFAULT_STUDENT, resolveSeating, seatingFromLegacy,
} from "./seating.js";

const TRAIL_CAP = 1200;

/** The narration phrase for each lesson ("Instructor demonstrates …"). */
export const LESSON_PHRASES: Record<string, string> = {
  takeoff: "takeoff",
  level_cruise: "level cruise",
  climb_to_5000: "climb to 5000 ft",
  descend_to_1000: "descend to 1000 ft",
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
  climb_to_5000: "climb to 5000 ft",
  descend_to_1000: "descend to 1000 ft",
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
  /** The instructor's hand is on the levers right now (a takeover in
   *  the guarded mode included). */
  instructorAtControls: boolean;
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
  private flight: SoloFlight | null = null;
  /** Ticks the finished result holds before the next attempt. */
  private hold = 0;
  private lesson: Lesson;
  private entry: SceneAircraft;
  private lastScore: number | null = null;
  private lastScoreByInstructor = false;
  private readonly patternBrains = new Map<string, ReturnType<typeof makeLessonPatternBrain>>();
  private readonly tensorMonitor = new AstraMonitor(DEFAULT_PROFILE);
  /** The school's monotonic epoch — each attempt's teach pulses land
   * in the next epoch, keeping the memory time-ordered. */
  private demoEpoch = 0;
  /** The classroom's dice, shared by the attempts. */
  private readonly rng = new NumpyPcg64(RNG0_STATE, RNG0_INC);
  /** THE CONTROLS DROPDOWN's sticky choice — one aircraft, one mode,
   *  carried across attempts. The classroom's default is SOLO: AI —
   *  the student flies alone while the instructor's ideal path stays
   *  invisible beside it for grading and the delta. */
  controlsMode: ControlMode = "player";
  private picChoice: string = DEFAULT_PIC;
  private studentChoice: string = DEFAULT_STUDENT;
  private freeFlightActive = false;
  private freeFlightLanded = false;
  private freeFlightFailed = false;
  private freeFlightFailureReason: string | null = null;
  private readonly freeFlightLesson: Lesson;

  /** THE CLASSROOM'S STUDENT — the ONE encapsulated tensor brain, its
   *  memory transplanted from the boot graduate and carried attempt to
   *  attempt (each SoloFlight resets its runtime, never its memory). */
  readonly student: AiPilot;
  /** The transplanted brain's record (the boot graduate's snapshot),
   *  kept for re-seating a restarted classroom. */
  readonly policy: ServoPolicy;

  /** THE GENETIC POOL — the boot pre-training's ranked survivors
   *  (Student 1..k). Empty: the legacy single brain, no student
   *  entries in the dropdown. */
  readonly studentPolicies: readonly ServoPolicy[];
  /** The flying student, 1-based; 0 = the legacy brain (`policy`). */
  private activeStudentIndex = 0;

  constructor(readonly school: FlightSchool, brain: ServoPolicy,
              private readonly aiEnabled: boolean = true,
              readonly recorder: PlayRecorder | null = null,
              students: readonly ServoPolicy[] = []) {
    this.studentPolicies = [...students];

    this.lessonNames = [...school.lessons.keys()];
    this.lesson = school.lessons.values().next().value!;
    this.freeFlightLesson = makeFreeFlightLesson(school.gustSeed);
    this.policy = brain;
    this.student = new AiPilot({ seedRng: this.rng,
      decisionEvery: DECISION_EVERY, spring: springStickTowardNeutral });
    this.student.inherit(brain.snapshot());    this.entry = this.scene.add({
      label: "Aircraft",
      aircraft: new Aircraft(this.lesson.spawn()),
      hand: { choices: null, fresh: false },
      trail: [], flying: false, dead: false,
    });
    this.startFlight();
  }

  static withFreshPolicy(): FlightSchoolShow {
    const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
      undefined, { gustSeed: getUnifiedNetwork()?.trainingSeed ?? 0 });
    return new FlightSchoolShow(school, new ServoPolicy());
  }

  /** Begin the next attempt of the chosen maneuver, from its start
   * (the lesson's spawn: the runway for takeoff, level flight at
   * 3000 ft / 80 mph for everything else), in the controls mode the
   * dropdown last chose. */
  private startFlight(): void {
    this.controlTrace.clear();
    const twin = new InstructorTwin(this.lesson);
    // A selected genetic student flies its OWN tensor brain (like the
    // classroom's exam flights) — the per-lesson pattern brain only
    // assists the legacy brain.
    let patternBrain: ReturnType<typeof makeLessonPatternBrain> | undefined;
    if (this.aiEnabled && this.activeStudentIndex === 0) {
      patternBrain = this.patternBrains.get(this.lesson.name);
      if (patternBrain === undefined) {
        patternBrain = makeLessonPatternBrain(this.lesson.name, this.lesson, true);
        this.patternBrains.set(this.lesson.name, patternBrain);
      }
    }
    this.flight = new SoloFlight(this.school, this.lesson, this.student,
                                 this.rng, this.demoEpoch++,
                                 this.controlsMode, twin, patternBrain ?? undefined,
                                 this.aiEnabled ? undefined : PLAYER_ONLY_CAP_S,
                                 this.aiEnabled && !this.freeFlightActive,
                                 this.freeFlightActive);
    this.entry = this.scene.replace(this.entry, {
      label: "Aircraft",
      aircraft: this.flight.aircraft,
      hand: { choices: null, fresh: false },
      trail: [], flying: true, dead: false,
    });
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

  enterFreeFlight(): void {
    this.flight?.release();
    this.flight = null;
    this.hold = 0;
    this.lesson = this.freeFlightLesson;
    this.freeFlightActive = true;
    this.freeFlightLanded = false;
    this.freeFlightFailed = false;
    this.freeFlightFailureReason = null;
    this.lastScore = null;
    this.lastScoreByInstructor = false;
    this.startFlight();
  }

  restartFreeFlight(): void {
    this.enterFreeFlight();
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
    const index = this.activeStudentIndex;
    const student = index > 0 ? `student:${index}` : "ai";
    switch (mode) {
      case "player":
        this.picChoice = "player"; this.studentChoice = "none"; break;
      case "instructor":
        this.picChoice = "instructor"; this.studentChoice = "none"; break;
      case "ai":
        this.picChoice = index > 0 ? `student:${index}` : "ai";
        this.studentChoice = "none"; break;
      case "both-player":
        this.picChoice = "player"; this.studentChoice = student; break;
      case "both-suggest":
        this.picChoice = "instructor"; this.studentChoice = student; break;
      case "both-guarded":
        this.picChoice = "ai"; this.studentChoice = student; break;
    }
  }

  get picValue(): string {
    return this.picChoice;
  }

  get studentValue(): string {
    return this.studentChoice;
  }

  setPic(value: string): void {
    this.picChoice = value;
    this.applySeating();
  }

  setStudentChoice(value: string): void {
    this.studentChoice = value;
    this.applySeating();
  }

  setSeating(pic: string, student: string): void {
    this.picChoice = pic;
    this.studentChoice = student;
    this.applySeating();
  }

  private applySeating(): void {
    const resolved = resolveSeating(this.picChoice, this.studentChoice);
    this.selectBrain(resolved.brainIndex);
    this.applyControlMode(resolved.mode);
  }

  /** The dropdown's encoded selection: `mode` or `mode#student` (1-based). */
  get controlsValue(): string {
    return this.activeStudentIndex > 0
      ? `${this.controlsMode}#${this.activeStudentIndex}`
      : this.controlsMode;
  }

  /** Park the flying student's live memory back into its policy. */
  private parkFlyingStudent(): void {
    if (this.activeStudentIndex === 0) {
      this.policy.restore(this.student.extract());
    } else {
      this.studentPolicies[this.activeStudentIndex - 1]
        ?.restore(this.student.extract());
    }
  }

  /** THE CONTROLS DROPDOWN with students: `mode#i` selects Student i's
   *  weights as the flying brain. The previous brain's live memory is
   *  parked first; each student keeps adapting on its own return. */
  private selectBrain(index: number): void {
    const max = this.studentPolicies.length;
    const student = index > 0 && index <= max ? index : 0;
    if (student === this.activeStudentIndex) {
      return;
    }
    this.parkFlyingStudent();
    this.activeStudentIndex = student;
    const target = student === 0
      ? this.policy
      : this.studentPolicies[student - 1];
    if (target !== undefined) {
      this.student.inherit(target.snapshot());
    }
  }

  setControlsSelection(value: string): void {
    const seating = seatingFromLegacy(value);
    this.picChoice = seating.pic;
    this.studentChoice = seating.student;
    this.applySeating();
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

  /** The AI log's delta column: the machine against the instructor's
   *  ideal path beside it, in pilot's units (null between attempts). */
  get instructorDelta(): HudDelta | null {
    if (this.flight === null) {
      return null;
    }
    return hudDelta(readoutOf(this.entry.aircraft),
                    readoutOf(this.flight.twinAircraft));
  }

  /** The wiki tab's scenario description: the current lesson's title,
   *  its higher-level goal, its element chain, and its known goals. */
  get wiki(): {
    title: string; goal: string;
    elements: readonly string[]; goals: readonly string[];
  } {
    if (this.freeFlightActive) {
      return {
        title: "free flight",
        goal: "take off from the runway, fly freely, and land to a full stop",
        elements: ["free flight"],
        goals: ["take off from the runway", "fly freely",
                "land and stop on the ground"],
      };
    }
    const goals = this.aiEnabled
      ? this.school.goalSpec(this.lesson).goals.map((goal) => goal.label)
      : this.lesson.phases.flatMap((phase) =>
          phase.goals?.map((goal) => goal.label) ?? []);
    return {
      title: LESSON_PHRASES[this.lesson.name] ?? this.lesson.name,
      goal: GOAL_PHRASES[this.lesson.name] ?? this.lesson.name,
      elements: this.lesson.phases.map((phase) => phase.name),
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
      : mode === "both-player"
        ? "the AI and player have the controls"
        : instructorHolds
          ? "the instructor has the controls" : "the AI has the controls";
    let narration: string;
    if (this.freeFlightActive) {
      if (this.freeFlightLanded) {
        narration = "Free Flight \u2014 landed and stopped";
      } else if (this.freeFlightFailed) {
        narration = this.freeFlightFailureReason === "time-cap"
          ? "Free Flight \u2014 30 min time cap"
          : this.freeFlightFailureReason === "out-of-bounds"
            ? "Free Flight \u2014 left mission area"
            : "Free Flight \u2014 crashed";
      } else {
        narration = flying ? `free flight \u00b7 ${whoText}`
          : "free flight \u2014 ready";
      }
    } else if (finished) {
      const by = this.lastScoreByInstructor ? " (the instructor's hands)" : "";
      const scoreText = this.lastScore !== null
        ? ` \u2014 score ${this.lastScore.toFixed(2)}/6${by}` : "";
      narration = `${phrase} finished${scoreText}`;
    } else if (flying) {
      narration = `${phrase}${elementText} \u00b7 ${whoText}`;
    } else {
      narration = `${phrase} \u2014 ready`;
    }
    const lessonIndex = this.lessonNames.indexOf(this.lesson.name) + 1;
    return {
      stage: finished ? "hold" : "flight",
      narration,
      lessonName: this.freeFlightActive ? "free_flight" : this.lesson.name,
      lessonIndex: this.freeFlightActive
        ? this.lessonNames.length + 1 : Math.max(1, lessonIndex),
      lessonCount: this.lessonNames.length,
      attempt: this.freeFlightActive ? 1
        : (this.attempts.get(this.lesson.name) ?? 0) + 1,
      seconds: this.flight?.seconds ?? 0.0,
      goalName: this.freeFlightActive
        ? "take off, fly freely, and land to a full stop"
        : GOAL_PHRASES[this.lesson.name] ?? this.lesson.name,
      elementName: this.freeFlightActive ? "free flight" : element,
      finished,
      score: this.freeFlightActive ? null : this.lastScore,
      scoreByInstructor: this.freeFlightActive
        ? false : this.lastScoreByInstructor,
      flying,
      controlsMode: mode,
      instructorAtControls: instructorHolds,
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
      this.controlTrace.sample(flight.tick, flight.instructorControls,
        flight.aiControls, outputs, surfaceAoA);
      this.recorder?.sample(playSample(flight, this.lesson.name, surfaceAoA));
      if (!alive) {
        this.entry.flying = false;
        if (this.freeFlightActive) {
          this.freeFlightLanded = flight.freeFlightLanded;
          this.freeFlightFailed = flight.freeFlightFailed;
          this.freeFlightFailureReason = flight.freeFlightFailureReason;
          this.entry.dead = flight.freeFlightFailed;
          this.lastScore = null;
          this.lastScoreByInstructor = false;
          this.flight = null;
          this.hold = 0;
        } else {
          this.entry.dead = this.school.grounded(flight.aircraft.body);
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
      const goals = (report ?? (this.aiEnabled
        ? this.school.goalSpec(lesson).goals.map((goal) => ({
            label: goal.label, fraction: -1.0,
          }))
        : lesson.phases.flatMap((phase) =>
            phase.goals?.map((goal) => ({ label: goal.label, fraction: -1.0 }))
            ?? []))).map((goal) =>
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
