/**
 * One tick of the shared machine: the physics, the gear's wheels, the
 * runway pin, the cursor's advance, the ground check. Returns whether
 * this aircraft is still flying (false = grounded, or its plan
 * complete). Used for the flight's own aircraft AND the shadow
 * instructor's twin.
 */
const GEAR = new GearContact();
/** The machine-tick's host: anything that owns a clock, a world, and
 *  the ground's judgment — the classroom's FlightSchool, or the swarm's
 *  mission drone (learning/mission.ts). The machine asks nothing else
 *  of its host. */
export interface MachineHost {
  readonly dt: number;
  readonly world: World;
  grounded(body: RigidBody): boolean;
}
export function stepMachine(host: MachineHost, aircraft: Aircraft,
                            cursor: PhaseCursor, commands: Float64Array,
                            auxiliary?: AuxiliaryControlTargets): boolean {
  aircraft.command(commands, host.dt, auxiliary);
  // Height above the terrain: ground effect lives in the physics; the
  // gear samples the same height field under each wheel.
  const agl = aircraft.body.position.z
    - host.world.terrainHeight(aircraft.body.position.x,
                               aircraft.body.position.y);
  aircraft.step(host.dt, agl,
    (x, y) => host.world.terrainHeight(x, y),
    host.world.collisionWorld);
  const phase = cursor.current;
  cursor.advance(aircraft.body);
  if (host.grounded(aircraft.body) && phase.pin !== true) {
    return false;
  }
  if (cursor.finished) {
    return false;
  }
  return true;
}

/**
 * THE INSTRUCTOR'S TWIN — the shadow flight's instructor aircraft.
 * ONE twin serves the WHOLE FLOCK of a round: the instructor's flight
 * is deterministic and identical beside every student, so it flies
 * once, not once per student. Per tick: observe() (the raw targets
 * and the stampable actions, computed pre-ease), then step().
 */
export class InstructorTwin {
  readonly aircraft: Aircraft;
  readonly cursor: PhaseCursor;
  readonly hand: InstructorHand;
  private ended = false;
  private lastRaw: Float64Array | null = null;
  private lastDemand: Float64Array | null = null;

  constructor(readonly lesson: Lesson) {
    this.aircraft = new Aircraft(lesson.spawn());
    this.cursor = new PhaseCursor(lesson.phases, this.aircraft.body);
    this.hand = new InstructorHand(startCommandsFor(lesson.startKind));
  }

  get flying(): boolean {
    return !this.ended;
  }

  /** The instructor's raw control demand from the last observe() —
   *  the expected output for the inputs at that tick, before limit
   *  clamping and hand easing. */
  get rawTargets(): Float64Array | null {
    return this.lastDemand === null
      ? null : Float64Array.from(this.lastDemand);
  }

  /** The instructor's decision data for THIS tick: the element it is
   *  in and the actions its hands are stamping (computed from the raw
   *  targets BEFORE the easing moves the levers). */
  observe(): { elementId: number; actions: Int32Array } {
    const demand = this.cursor.phaseTargets(this.aircraft.body, false);
    this.lastDemand = demand;
    const raw = Float64Array.from(demand);
    for (let channel = 0; channel < 3; channel++) {
      raw[channel] = Math.max(SURFACE_LIMITS[channel][0],
        Math.min(SURFACE_LIMITS[channel][1], raw[channel]));
    }
    raw[3] = Math.max(0.0, Math.min(1.0, raw[3]));
    this.lastRaw = raw;
    let actions = FlightSchool.movingLevels(
      raw, this.aircraft.surfacePositions);
    if (!actions.some((a) => a !== ACTION_HOLD)) {
      actions = FlightSchool.heldLevels(this.aircraft.surfacePositions);
    }
    return { elementId: this.cursor.current.elementId, actions };
  }

  /** One tick of the instructor's own flight. */
  step(school: FlightSchool): boolean {
    if (this.ended) {
      return false;
    }
    const raw = this.lastRaw ?? this.cursor.phaseTargets(this.aircraft.body);
    const rates = this.cursor.current.stamp ? undefined : InstructorHand.entry();
    const smooth = this.hand.easeToward(raw, school.dt, rates);
    if (!stepMachine(school, this.aircraft, this.cursor,
                     Float64Array.from(smooth)) || this.cursor.timedOut) {
      this.ended = true;
      return false;
    }
    return true;
  }
}

/**
 * The flight school: the instructor demonstrates, the student repeats.
 * Redesigned for the C172 airframe (1157 kg, stall ~61 mph, cruise 85 mph
 * at 2300 RPM): each lesson is a PHASE-BASED PROCEDURE — a real
 * takeoff (yoke neutral on the roll, pitch 0 on the gear, rotate at
 * 62 mph into a 15° climb to 1000 ft), full 180° turns held
 * level with the elevator, steep turns with top rudder, and the complete
 * stall / spin recovery sequences — flown by feedback laws, smoothly.
 *
 * The classroom runs in the flight-school loop, one maneuver at a time:
 *   1. the instructor demonstrates the maneuver (stamping what its hands
 *      do into the student's servo tensor),
 *   2. the student repeats it alone,
 *   3. the repeat is GRADED AGAINST THE MANEUVER'S KNOWN GOALS —
 *      "rotate at 60-65 mph", "climb at 15° pitch", "bank 20-30°",
 *      "recover to 3000 ft"… — and the loop moves to the next maneuver on
 *      a pass, or the instructor demonstrates the same one again on a
 *      fail, until the lesson passes or its attempt cap is reached.
 *
 * The instructor is a controller with a HAND MODEL: raw phase targets are
 * eased toward at bounded rates (rad/s), so every input on the flight
 * controls is smooth — no steps, no jerks, even at phase transitions. The
 * student never sees the controller; it sees instrument state -> servo
 * nudges (push / ease / hold), stamped into the servo tensor at the
 * demo's established phases only (the stall/spin ENTRY is never stamped —
 * the student must never learn to enter a departure; the recovery is the
 * lesson).
 *
 * REPETITION IS OF THE WHOLE MANEUVER: the student starts exactly where
 * the instructor started — every exercise except takeoff from level
 * flight at 80 mph with the trim controls, takeoff from the runway —
 * and flies the entire maneuver itself. No mid-maneuver handoffs: the
 * same spawn, the same neutral controls, the whole maneuver.
 *
 * The grading is goal-based: every taught phase carries named goals, each
 * weighted by the demonstration's own decision-tick count in that phase,
 * and the student's repeat earns the fraction its flying satisfies — so
 * a skipped, blown, or never-reached phase costs exactly its share of the
 * 0-6 grade.
 */
import {
  MAX_HEADLESS_FLIGHT_TICKS, MAX_SESSION_FLIGHTS,
  MAX_SESSION_FLIGHT_TICKS,
} from "../core/loop-limits.js";
import { Vec3 } from "../core/vec.js";
import { World, RUNWAY, isOnRunway } from "../core/world.js";
import type { CollisionWorld } from "../physics/collision.js";
import { NumpyPcg64 } from "../core/rng.js";
import { RigidBody } from "../physics/rigid-body.js";
import { SurfacesState, SURFACE_LIMITS } from "../physics/surfaces.js";
import { AeroTables } from "../physics/aero.js";
import { densityAt } from "../physics/atmosphere.js";
import { Aircraft } from "../physics/aircraft.js";
import {
  CALM_WIND_SCENARIO, GustField, deriveGustSeed, type WindScenario,
} from "../physics/gusts.js";
import { GearContact } from "../physics/gear.js";
import type { AuxiliaryControlTargets } from "../physics/auxiliary-controls.js";
import { FlightInstruments, type SenseReading } from "./instruments.js";
import {
  gustCompensationOf, gustDisturbanceOf, type GustDisturbance,
} from "./gust-compensation.js";
import {
  ServoPolicy, TensorNetwork, TensorContext, PULSE_EVERY,
  ACTION_HOLD, ACTION_DELTA, GOAL_FREE_FLIGHT,
  type TensorStateView, type FiredTrace,
} from "./servo-tensor.js";
import { levelOf } from "./instruments.js";
import { ControlMode } from "./guardian.js";
import {
  AiPilot, InstructorHand, InstructorPilot, type PilotSighting,
} from "./pilot.js";
import { PlayerOverlay, PlayerPilot } from "./player-pilot.js";
import { AircraftController, controllerFor } from "./aircraft-controller.js";
import { TRIM_SPEED, TRIM_COMMAND, springStickTowardNeutral } from "./flight.js";
import {
  DEMO_MAX_TICKS, INSTRUCTOR_IDLE_LIMIT_S, hasInstructorMoved,
  getInstructorData, loadInstructorDataFromFile,
  type InstructorDataFile,
} from "./instructor-data.js";

// Desire slots the school names in the will. After a lesson, waking that
// desire means wanting that maneuver.
export const DESIRE_LEFT = 0;
export const DESIRE_RIGHT = 1;
export const DESIRE_CLIMB = 2;
export const DESIRE_DESCEND = 3;
export const DESIRE_LEVEL = 4;
export const DESIRE_RECOVER = 5;

export const SCHOOL_DT = 1.0 / 100.0;     // 10 ms fixed physics/sampling clock (100 Hz)
export const DECISION_EVERY = 20;         // 5 Hz decision clock = 0.2 s at 100 Hz
const AILERON_LIMIT = SURFACE_LIMITS[0][1];
const ELEVATOR_LIMIT = SURFACE_LIMITS[1][1];
const RUDDER_LIMIT = SURFACE_LIMITS[2][1];

// Gentle pitch control: every attitude correction is a bounded, slow
// pitch-rate command, never a large instantaneous elevator step.
export const MAX_PITCH_RAD = 20.0 * Math.PI / 180.0;
const PITCH_GUARD_RAD = 18.0 * Math.PI / 180.0;
const PITCH_RATE_NORMAL = 5.0 * Math.PI / 180.0;   // 5 deg/s corrections
const PITCH_RATE_LEVEL_OFF = 5.0 * Math.PI / 180.0; // 5 deg/s level-off
const PITCH_RATE_GENTLE = 5.0 * Math.PI / 180.0;   // 5 deg/s recovery pull-up
const PITCH_RATE_FIRM = 12.0 * Math.PI / 180.0;    // 12 deg/s firm spin pullout
const CAPTURE_DONE = 0.03;    // rad (~1.7 deg) excess: capture -> normal hold
const CAPTURE_RATE_DEAD = 0.02; // rad/s: arrival is gentle — rate dead too
// The lead before the level-off altitude where the capture starts — the
// climb bleeds off over the capture, so the arrival lands ON the altitude.
export const LEVEL_OFF_LEAD_S = 2.7;   // seconds of remaining climb to lead by

// The graduation exam is graded 0-6 on mean panel drift.
export const QUALITY_CAP = 6.0;
export const QUALITY_SLOPE = 2.0;
export const DEFAULT_PASS_SCORE = 4.0;
export const GRADUATION_ATTEMPTS = 12;

export const GRADE_NAMES: readonly (readonly [number, string])[] = [
  [5.5, "exceptional"],
  [4.5, "very good"],
  [3.5, "good"],
  [2.5, "pass"],
  [1.5, "below expectations"],
  [0.5, "must repeat"],
];

/** The report-card word for a 0-6 score. */
export function gradeName(score: number): string {
  for (const [threshold, name] of GRADE_NAMES) {
    if (score >= threshold) {
      return name;
    }
  }
  return "failed badly";
}

// GOAL-BASED GRADING: every maneuver is scored against its named goals —
// one per taught phase ("roll on the wheels to 62 mph", "hold 15° pitch",
// "hold 25° bank", "level off smoothly at 1000 ft"…). Each goal phase of
// the demonstration contributes its decision-tick count as weight; the
// student's repeat earns ok-ticks in that phase, capped at the nominal
// weight, so skipping or stalling a phase scores against it. The score is
// 0-6 = 6 * earned / nominal.
export const GOAL_TOLERANCES = {
  pitchHold: 0.10,      // ±5.7° on a held pitch target
  pitchDive: -0.12,     // gentle recovery glide is nose-down at least this far
  bankHold: 0.10,       // ±5.7° on a held bank target (inside 20-30 / 60 band)
  bankRoll: 0.12,      // overshoot allowance while rolling in/out
  wingsLevel: 0.09,    // ±5° wings level
  vsLevel: 0.8,        // ±160 fpm on "VSI ~0"
  vsTurn: 1.2,        // ±240 fpm through roll-in/roll-out
  speedHold: 4.0,      // ±9 mph on a held airspeed target
  spinStopped: 0.5,    // rad/s yaw rate: the spin has stopped
} as const;

/** Canonical restored level-flight state: ALT constant, PITCH 0, BANK 0,
 *  ASI 80 mph, VSI 0, TURN 0, held for 10 simulated seconds. */
export const LEVEL_FLIGHT_SPEED_MPS = 80.0 / 2.23694;
export const LEVEL_FLIGHT_TOLERANCES = {
  altitudeM: 25.0,
  pitchRad: 0.10,
  pitchRateRadS: 0.20,
  bankRad: 0.12,
  speedMps: 2.5,
  vsMps: 1.0,
  turn: 0.35,
  holdTicks: 300,       // 3 s at 100 Hz
} as const;

/** Default waypoint timeout, seconds (short transition waypoints). */
export const DEFAULT_WAYPOINT_TIMEOUT_S = 10.0;

// The syllabus numbers, in SI (the user's C172 procedure spec).
export const SYLLABUS = {
  rotateMps: 62.0 / 2.23694,        // 62 mph (60-65 mph rotation band)
  stallMps: 61.0 / 2.23694,         // C172S clean stall ~53 KCAS (~61 mph)
  stallEntryMps: 62.0 / 2.23694,    // decelerate to the clean-wing stall
  stallRecoveryMps: 80.0 / 2.23694, // hold neutral until ASI reaches 80 mph
  diveOutMps: 65.0 / 2.23694,       // legacy stall dive target
  spinPullUpMps: 60.0 / 2.23694,    // legacy spin dive target
  recoverySpeedMps: 70.0 / 2.23694, // glide down to 70 mph before pull-up
  recoveryPitch: 10.0 * Math.PI / 180.0, // gentle recovery climb pitch
  recoveryGlidePitch: 4.5 * Math.PI / 180.0, // ~70 mph C172 glide attitude
  runwayM: 100.0 / 3.28084,         // 100 ft — the takeoff datum: the wheels
                                   // on the 95 ft runway (the physics world's
                                   // AIRFIELD plateau) + 5 ft of landing gear;
                                   // standing, the instruments read 100 ft
  liftOffToM: 100.0 / 3.28084,      // 100 ft AGL — hold the pull through ground effect
  climbToM: 1000.0 / 3.28084,       // 1000 ft
  climb1500M: 1500.0 / 3.28084,     // 1500 ft — climb lesson start / descend start
  stallAltM: 3000.0 / 3.28084,      // 3000 ft
  highAltM: 5000.0 / 3.28084,       // 5000 ft — the climb lesson's target
  bankTurn: 25.0 * Math.PI / 180.0,   // 20-30 deg band, aim 25
  bankSteep: 60.0 * Math.PI / 180.0,  pitchClimb: 15.0 * Math.PI / 180.0,
  pitchDive: -30.0 * Math.PI / 180.0,
  pitchDescend: -0.025,             // rad (-1.4°): the descent that holds ~85 mph near idle
  descendThrottle: 0.15,           // near-idle: the descent is mostly the glide
  pitchRecovery: 15.0 * Math.PI / 180.0,    // both recoveries climb back at 15 deg
  turnAmount: Math.PI,              // 180 horizontal degrees
  turnLeadOut: 0.18,               // rad: start the roll-out early so the
                                   // heading-hold lands exactly on 180
  steepLeadOut: 0.52,             // rad: same, for the 60 deg steep turn
                                   // (bigger bank turns longer to level)
  cruiseSpeedMps: LEVEL_FLIGHT_SPEED_MPS, // 80 mph — restored level speed
  steepSpeedMps: 48.0,             // 107 mph — the 2 g steep-turn equilibrium
  steepClimbSpeedMps: 48.0,        // ~107 mph — C172 2 g steep-climb speed
  steepClimbVsMps: 2.8,            // positive climb target in the 60 deg turn
  steepClimbPitchRad: 20.0 * Math.PI / 180.0, // sustained 60 deg climb attitude
  climbSpeedMps: 36.0,             // ~80 mph — what the 15° climb holds at full power
  exerciseStartMps: 80.0 / 2.23694,  // 80 mph — EVERY exercise start except takeoff
  cruiseThrottle: 0.8,               // 2300 RPM
  idleThrottle: 0.0,                 // knob fully out (engine calibrates to 0.1 idle)
} as const;

// numpy.random.default_rng(0) PCG64 state, frozen: the classroom's dice.
export const RNG0_STATE = 35399562948360463058890781895381311971n;
export const RNG0_INC = 87136372517582989555478159403783844777n;

function clamp(value: number, limit: number): number {
  return Math.max(-limit, Math.min(limit, value));
}

export function wrapPi(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

/** Current bank angle in radians (positive = right). */
export function bankRadTargetOf(body: RigidBody): number {
  return body.bank;
}

/** Deck pitch, positive = nose up. */
export function pitchOf(body: RigidBody): number {
  return body.deckPitch;
}

/**
 * The trimmed cruise deck angle: lift = weight at TRIM_SPEED, sea level.
 * (The constructor's pitch parameter is nose-DOWN-positive; spawns that
 * need a nose-up attitude pass the negative of this.)
 */
/** The level-flight trim angle of attack at a speed (default: the cruise
 *  the trim commands hold). */
export function cruiseTrimAlpha(speed: number = TRIM_SPEED,
                                altitudeM: number = 0.0): number {
  const t = new AeroTables();
  const rho = densityAt(altitudeM);
  const cl = (2.0 * t.mass * 9.81) / (rho * speed * speed * t.wingArea);
  return (cl - t.cl0) / t.clAlpha;
}
/** The airframe every school helper computes against. */
const SCHOOL_TABLES = new AeroTables();

/**
 * The LEVEL-ATTITUDE trim: the deck pitch at which lift's vertical
 * component carries the weight at this speed and bank. This is the
 * "nose slightly above the horizon" the instructor holds to keep VSI at
 * 0 — the attitude rises as the turn loads the wing and as speed bleeds.
 */
export function levelAttitudeRad(airspeed: number, bank: number,
                                 altitudeM: number = 0.0): number {
  const t = SCHOOL_TABLES;
  const cosBank = Math.max(0.2, Math.cos(bank));
  const speed = Math.max(airspeed, 1.0);
  const rho = densityAt(altitudeM);
  const cl = (2.0 * t.mass * 9.81)
    / (rho * speed * speed * t.wingArea * cosBank);
  const alpha = (cl - t.cl0) / t.clAlpha;
  return Math.max(0.0, Math.min(t.criticalAoa(speed), alpha));
}

/**
 * Where the controls rest when a flight begins. On the runway the aircraft
 * starts parked: yoke neutral, throttle idle. Anywhere else it is already
 * flying at the trimmed cruise, so the controls start at the trim.
 */
export function startCommandsFor(
    startKind: "runway" | "cruise" | "cruise1000" | "cruise3000"): Float64Array {
  return startKind === "runway"
    ? Float64Array.of(0.0, 0.0, 0.0, 0.0)
    : Float64Array.from(TRIM_COMMAND);
}

/** What a phase law sees of the aircraft. */
export interface PhaseReadings {
  airspeed: number;      // m/s
  altitudeM: number;
  /** Terrain height under the aircraft, m (0 when no terrain is supplied). */
  terrainM: number;
  /** Height above terrain, m. */
  aglM: number;
  /** Lateral position in world metres (+Y is left of the runway +X line). */
  y: number;
  /** World lateral ground velocity, m/s (+Y is left). */
  lateralVelocity: number;
  bank: number;          // rad, positive right
  pitch: number;         // rad, positive nose up
  rateP: number;
  rateQ: number;
  rateR: number;
  /** True deck-pitch rate, rad/s, positive nose up (independent of bank). */
  deckPitchRate: number;
  vsMps: number;
  /** Heading change since this phase started, rad (positive = left turn in FLU). */
  turned: number;
  /** Heading, rad CCW from +x toward +y (left) in right-handed FLU. */
  heading: number;
  /** Heading rate, rad/s (positive = turning left in FLU). */
  headingRate: number;
  /** Ticks (10 ms) spent in this phase. */
  ticks: number;
  /** Angle of attack, rad (for stall detection). */
  alpha: number;
  /** Consecutive ticks this phase has demonstrated level flight. */
  levelTicks: number;
  /** Altitude at the start of this phase (for constant-ALT level hold). */
  phaseStartAltitudeM: number;
  /** Turn coordinator reading (0 = no turn). */
  turnCoordinator: number;
  /** Whether the aircraft is on the ground (wheels/hull contact). */
  onGround: boolean;
  /** Waypoint timer ticks spent in this phase. */
  waypointTicks: number;
  /** Deterministic gust/wind sample in body axes. */
  gust: GustDisturbance;
}

/** The relational pattern one maneuver element closes, for pattern learning. */
export interface ElementPattern {
  /** bank target minus current bank, rad; null when the element has no bank law. */
  readonly bankError: number | null;
  /** pitch target minus current pitch, rad; null for direct-stick elements. */
  readonly pitchError: number | null;
  /** speed target minus current airspeed, m/s; null when speed is not held. */
  readonly speedError: number | null;
  /** vertical-speed target minus current VSI, m/s; null when not held. */
  readonly vsError: number | null;
  /** heading target minus current heading, rad; null outside heading holds. */
  readonly headingError: number | null;
  /** remaining turn to the heading-hold landing, rad; null outside turns. */
  readonly turnRemaining: number | null;
  /** the instructor's slow pitch integral, rad (a real recurrent state). */
  readonly pitchIntegral: number;
  /** accumulated heading change in this element, rad. */
  readonly turned: number;
  /** +1 right, -1 left while a heading-hold roll-out is flying. */
  readonly turnDirection: number;
  readonly rateP: number;
  readonly rateQ: number;
  readonly rateR: number;
  readonly alpha: number;
  readonly hasBankTarget: boolean;
  readonly hasPitchTarget: boolean;
  readonly hasSpeedTarget: boolean;
  readonly hasVsTarget: boolean;
  readonly hasHeadingTarget: boolean;
  /** One-way latch: a pitch-capture element has handed off to normal hold. */
  readonly captureDone: boolean;
  /** Base throttle setting before the speed-hold correction. */
  readonly throttleBase: number;
}

/** Rudder jobs: a fixed deflection, top rudder in a bank, or anti-spin. */
export type RudderLaw = number | "top" | "antiSpin" | "proSpin";

/**
 * THE ELEMENT VOCABULARY — the intention tensor's element axis. Every
 * atomic chunk a maneuver decomposes into, one word each. The same word
 * in two maneuvers (the takeoff's climb and the stall recovery's climb)
 * is the SAME element: the goal axis contextualizes, the element word
 * carries the skill.
 */
export const ELEMENT_VOCABULARY = [
  "free flight",                       // reserved: the swarm's element-less flight
  "roll",                              // takeoff roll on the gear
  "rotate",                            // rotation and lift-off through ground effect
  "climb",                             // the held 15 deg climb
  "level off",                         // the smooth capture onto an altitude
  "cruise",                            // the hands-off level cruise
  "roll in",                           // rolling into the bank
  "turn",                              // the held-bank turn
  "roll out",                          // the heading-hold roll-out
  "settle",                            // settling level after the roll-out
  "stall entry",                       // shown, never taught, never graded
  "wait",                              // holding altitude into the stall break
  "break",                             // letting the nose drop through the stall
  "push",                              // the stall-recovery dive
  "drop wing",                         // the spin entry's dropped wing
  "spin",                              // the developed spin
  "opposite rudder",                   // anti-spin rudder to the stop
  "dive",                              // the spin-recovery dive
  "descend",                           // the held nose-down descent
  "climbing turn",                     // the bank held together with a climb
  "descending turn",                   // the bank held together with a descent
] as const;
export type ElementName = typeof ELEMENT_VOCABULARY[number];

/** The element axis bin a vocabulary word sits at. */
export function elementIdOf(name: ElementName): number {
  return ELEMENT_VOCABULARY.indexOf(name);
}

/** The vocabulary word at an element axis bin (the UI's element names). */
export function elementNameOf(id: number): string {
  return ELEMENT_VOCABULARY[Math.min(Math.max(id, 0),
                                     ELEMENT_VOCABULARY.length - 1)];
}

/** The control law an element flies: which channels it commands, and how. */
export interface ElementLaw {
  /** Hold this bank (rad) with the ailerons, if defined. */
  readonly bankTarget?: number;
  /** Carry the heading accumulator across this element (turn roll-in/out). */
  readonly carryTurn?: boolean;
  /** Roll out onto exactly entry-heading ± 180° (a heading hold). */
  readonly headingHold?: boolean;
  /** Roll out onto a RUNTIME heading (rad): the bank that closes the
   *  remaining turn onto the callback's heading. The target is read
   *  through a callback so a plan can MARK a heading at flight time
   *  (the mission's rally returns onto its flank heading, whatever the
   *  attack's natural arc overshot). */
  readonly headingTo?: () => number;
  /** Hold vertical speed (m/s) with the elevator, if defined. */
  readonly vsTarget?: number;
  /** Hold this altitude (m, absolute) with the elevator, if defined. */
  readonly altitudeTarget?: number;
  /** Hold this height above ground (m) with the elevator, if defined. */
  readonly altitudeTargetAgl?: number;
  /** Restored level-flight hold: stronger attitude/speed/turn control. */
  readonly levelHold?: boolean;
  /** Gentle pitch control for slow recovery pull-ups. */
  readonly gentlePitch?: boolean;
  /** Firm spin-recovery pullout: faster bounded pitch rate, no gentle clamp. */
  readonly firmPitch?: boolean;
  /** LEVEL-OFF CAPTURE: a firm nose-down that eases off with the pitch excess. */
  readonly pitchCapture?: boolean;
  /** Hold this airspeed (m/s) with the throttle, if defined. */
  readonly speedTarget?: number;
  /** Power-idle glide: pitch holds this airspeed (m/s) gently. */
  readonly glideSpeedMps?: number;
  /** Hold deck pitch (rad) with the elevator, if defined. */
  readonly pitchTarget?: number;
  /** Fixed aileron override (the spin entry). */
  readonly aileronOverride?: number;
  /** Fixed elevator override (stall-break neutrals, spin back pressure). */
  readonly elevatorOverride?: number;
  /** Permit the control law to drive into the stall (entry/spin phases). */
  readonly allowStall?: boolean;
  /** The spin's direction: -1 = left (default), +1 = right. Directs the
   *  pro-spin rudder and the dropped wing. */
  readonly spinSign?: number;
  /** The heading-hold roll-out's landing amount, rad — the standard
   *  180° turn when absent. The mission's split / attack / rally legs
   *  land on 45° and 90°. */
  readonly turnAmount?: number;
  readonly rudder: RudderLaw;
  readonly throttle: number;
}

/**
 * ONE ATOMIC ELEMENT of a maneuver — the smallest chunk a student is
 * intentionally asked to execute ("roll", "rotate", "climb", "level
 * off"). The INSTRUCTOR flies it with a control law and a decision-tree
 * exit; the STUDENT chooses it from memory (the intention tensor's
 * element axis) and is graded on its named goals.
 */
export abstract class FlightElement {
  /** The vocabulary word — the intention tensor's element axis bin. */
  abstract readonly name: ElementName;
  /** Stamp this element's readings into the student's memory. */
  abstract readonly stamp: boolean;
  /** The known goals this element is graded on (the report card's law). */
  goals: readonly ManeuverGoal[] = [];
  /** Hold the aircraft on the runway while in this element (the roll). */
  readonly pin: boolean = false;

  constructor(readonly law: ElementLaw) {}

  get elementId(): number {
    return elementIdOf(this.name);
  }

  /** The lesson waypoint name shown to the pilot (bank, keep turn, ...). */
  get label(): string {
    return this.name;
  }

  /** Compatibility alias for label. */
  get waypointLabel(): string {
    return this.label;
  }

  /** Per-waypoint timeout, seconds. Default 10 s; long waypoints override. */
  get timeoutS(): number {
    return DEFAULT_WAYPOINT_TIMEOUT_S;
  }

  get carryTurn(): boolean {
    return this.law.carryTurn === true;
  }

  get headingHold(): boolean {
    return this.law.headingHold === true;
  }

  /** Does this element command rotation off the gear? (the deck law) */
  get rotates(): boolean {
    return this.law.pitchTarget !== undefined
      || (this.law.elevatorOverride ?? 0.0) > 0.0;
  }

  /**
   * The element's PATTERN, not its path: the reference errors and maneuver
   * progress the instructor's control law actually closes. Pattern learning
   * trains on these relationships; it never needs the sample index.
   */
  pattern(r: PhaseReadings, cursor: PhaseCursor): ElementPattern {
    const headingBankTarget = (error: number): number =>
      clamp(-1.2 * error + 2.0 * r.headingRate, AILERON_LIMIT);
    const bankTarget = this.law.headingTo !== undefined
      ? headingBankTarget(wrapPi(this.law.headingTo() - r.heading))
      : this.law.headingHold === true
      ? headingBankTarget(wrapPi(cursor.turnDirection
          * (this.law.turnAmount ?? Math.PI) - r.turned))
      : this.law.bankTarget ?? null;
    const headingTarget = this.law.headingTo !== undefined
      ? this.law.headingTo()
      : this.law.headingHold === true
      ? cursor.turnDirection * (this.law.turnAmount ?? Math.PI)
      : null;
    const pitchTarget = this.law.elevatorOverride !== undefined
      ? null
      : this.commandedPitchTarget(r, cursor);
    return {
      bankError: bankTarget === null ? null : bankTarget - r.bank,
      pitchError: pitchTarget === null ? null : pitchTarget - r.pitch,
      speedError: this.law.speedTarget === undefined
        ? null : this.law.speedTarget - r.airspeed,
      vsError: this.law.vsTarget === undefined
        ? null : this.law.vsTarget - r.vsMps,
      headingError: headingTarget === null
        ? null : wrapPi(headingTarget - r.heading),
      turnRemaining: headingTarget === null
        ? null : wrapPi(headingTarget - r.heading),
      pitchIntegral: cursor.pitchIntegral,
      turned: r.turned,
      turnDirection: cursor.turnDirection,
      rateP: r.rateP,
      rateQ: r.rateQ,
      rateR: r.rateR,
      alpha: r.alpha,
      hasBankTarget: bankTarget !== null,
      hasPitchTarget: pitchTarget !== null,
      hasSpeedTarget: this.law.speedTarget !== undefined,
      hasVsTarget: this.law.vsTarget !== undefined,
      hasHeadingTarget: headingTarget !== null,
      captureDone: this.law.pitchCapture === true && cursor.captureDone,
      throttleBase: this.law.throttle,
    };
  }

  /** Element exit condition — the instructor's decision tree. */
  abstract done(r: PhaseReadings): boolean;

  /** Attitude/energy part of restored level flight: steady trim pitch,
   *  BANK 0, ASI 80 mph, VSI 0, TURN 0. */
  attitudeLevel(r: PhaseReadings): boolean {
    const levelPitch = levelAttitudeRad(r.airspeed, r.bank, r.altitudeM);
    return Math.abs(r.pitch - levelPitch) <= LEVEL_FLIGHT_TOLERANCES.pitchRad
      && Math.abs(r.rateQ) <= LEVEL_FLIGHT_TOLERANCES.pitchRateRadS
      && Math.abs(r.bank) <= LEVEL_FLIGHT_TOLERANCES.bankRad
      && Math.abs(r.airspeed - LEVEL_FLIGHT_SPEED_MPS)
        <= LEVEL_FLIGHT_TOLERANCES.speedMps
      && Math.abs(r.vsMps) <= LEVEL_FLIGHT_TOLERANCES.vsMps
      && Math.abs(r.turnCoordinator) <= LEVEL_FLIGHT_TOLERANCES.turn;
  }

  /** Constant-altitude part of restored level flight. Default: hold
   *  within the altitude band of the level-run anchor altitude. */
  levelAltitudeOk(r: PhaseReadings, anchorAltitudeM: number): boolean {
    if (this.law.altitudeTargetAgl !== undefined) {
      return Math.abs(r.aglM - this.law.altitudeTargetAgl)
        <= LEVEL_FLIGHT_TOLERANCES.altitudeM;
    }
    return Math.abs(r.altitudeM - anchorAltitudeM)
      <= LEVEL_FLIGHT_TOLERANCES.altitudeM;
  }

  /** Whether this tick demonstrates restored level flight. Final
   *  level-off/settle/cruise phases require 3 simulated seconds of
   *  consecutive level flight before the lesson can complete. */
  levelFlight(r: PhaseReadings): boolean {
    return this.attitudeLevel(r)
      && this.levelAltitudeOk(r, r.phaseStartAltitudeM);
  }

  /** Elevator pitch target for level-flight elements: trim attitude
   *  plus vertical-speed/altitude feedback. */
  protected levelPitchTarget(r: PhaseReadings,
                             cursor: PhaseCursor): number {
    const base = levelAttitudeRad(r.airspeed, r.bank, r.altitudeM);
    const altitudeTarget = this.law.altitudeTarget
      ?? (this.law.levelHold === true && this.law.altitudeTargetAgl === undefined
        ? cursor.phaseStartAltitudeM : undefined);
    const steepBank = Math.abs(r.bank) > 0.75;
    const vsGain = steepBank ? 0.10 : 0.010;
    const vsClamp = steepBank ? 0.55 : 0.040;
    const vsError = (this.law.vsTarget ?? 0.0) - r.vsMps;
    let vsIntegralPitch = 0.0;
    if (steepBank) {
      cursor.vsIntegral = clamp(cursor.vsIntegral
        + vsError * SCHOOL_DT, 20.0);
      vsIntegralPitch = clamp(0.012 * cursor.vsIntegral, 0.12);
    } else {
      cursor.vsIntegral *= 0.98;
    }
    const altitudeError = this.law.altitudeTargetAgl !== undefined
      ? this.law.altitudeTargetAgl - r.aglM
      : altitudeTarget !== undefined ? altitudeTarget - r.altitudeM : undefined;
    if (altitudeError !== undefined) {
      let altitudeIntegralPitch = 0.0;
      if (this.law.levelHold === true && !steepBank) {
        cursor.altitudeIntegral = clamp(cursor.altitudeIntegral
          + altitudeError * SCHOOL_DT, 200.0);
        altitudeIntegralPitch = 0.0;
      }
      return base + clamp(
        0.0012 * altitudeError + vsGain * vsError, vsClamp)
        + vsIntegralPitch + altitudeIntegralPitch;
    }
    return base + clamp(vsGain * vsError, vsClamp) + vsIntegralPitch;
  }

  /** The element's deck-pitch target, including a gentle power-idle
   *  glide speed hold (faster raises the nose, slower lowers it). */
  commandedPitchTarget(r: PhaseReadings,
                       cursor: PhaseCursor): number {
    let target: number;
    if (this.law.pitchTarget !== undefined) {
      target = this.law.pitchTarget;
      if (this.law.glideSpeedMps !== undefined) {
        target += clamp(0.010 * (r.airspeed - this.law.glideSpeedMps), 0.18);
      }
    } else {
      target = this.levelPitchTarget(r, cursor);
    }
    if (this.law.gentlePitch === true) {
      target = Math.min(target, SYLLABUS.recoveryPitch);
    }
    return Math.min(target, MAX_PITCH_RAD - 0.02);
  }

  /**
   * The instructor's raw deflection targets for this element: the shared
   * feedback law over the element's commanded channels.
   */
  targets(r: PhaseReadings, cursor: PhaseCursor,
          clampToLimits: boolean = true): Float64Array {
    // The bank being held: the element's, or — in a heading-hold
    // roll-out — the bank that closes the remaining turn onto ±180°.
    const headingBankTarget = (error: number): number =>
      clamp(-1.2 * error + 2.0 * r.headingRate, AILERON_LIMIT);
    const bankTarget = this.law.headingTo !== undefined
      ? headingBankTarget(wrapPi(this.law.headingTo() - r.heading))
      : this.law.headingHold === true
      ? headingBankTarget(wrapPi(cursor.turnDirection
          * (this.law.turnAmount ?? Math.PI) - r.turned))
      : this.law.bankTarget;
    // aileron: bank-hold (or a fixed deflection in the spin entry) with
    // TURN-KINEMATICS compensation: in a banked, nose-up turn the heading
    // rotation bleeds into the Euler bank (p = φ̇ − ψ̇ sinθ), so holding
    // bank needs continuous into-turn roll. The feedforward supplies that
    // roll and the damping acts on the true bank rate — the P loop then
    // holds the bank with no steady error.
    let aileron: number;
    if (this.law.aileronOverride !== undefined) {
      aileron = this.law.aileronOverride;
    } else if (bankTarget === undefined) {
      aileron = 0.0;
    } else {
      // The roll feedforward needs flying airspeed; near zero / deep
      // stall (qDyn tiny) it would divide by almost nothing and demand
      // huge aileron, so the plain bank-hold flies the roll there.
      const bankGain = this.law.levelHold === true ? 1.2 : 0.8;
      const rateGain = this.law.levelHold === true ? 0.4 : 0.9;
      // Right-handed FLU: p > 0 and positive aileron both roll RIGHT, so
      // roll-rate feedback is negative damping (rateP above target demands
      // left aileron).
      if (r.airspeed < 20.0 || Math.abs(r.alpha) > 0.25) {
        aileron = bankGain * (bankTarget - r.bank) - rateGain * r.rateP;
      } else {
        const qDyn = 0.5 * densityAt(r.altitudeM) * r.airspeed * r.airspeed;
        // Clp is negative in the DATCOM reference (roll-rate damping); the
        // feedforward needs its magnitude, so negate here, not in the table.
        const clpDamping = -SCHOOL_TABLES.clP;
        const kx = qDyn * SCHOOL_TABLES.wingArea * SCHOOL_TABLES.wingspan
          * SCHOOL_TABLES.wingspan * clpDamping
          / (2.0 * r.airspeed * SCHOOL_TABLES.inertiaX) + 0.05;
        const requiredP = r.headingRate * Math.sin(r.pitch);  // ψ̇·sin(pitch)
        const rollFF = requiredP * SCHOOL_TABLES.inertiaX * kx
          / (qDyn * SCHOOL_TABLES.wingArea * SCHOOL_TABLES.wingspan
             * SCHOOL_TABLES.clDa);
        aileron = bankGain * (bankTarget - r.bank)
          - rateGain * (r.rateP - requiredP) + rollFF;
      }
    }
    // Near or past the critical AoA, ailerons are neutral unless this
    // element explicitly commands a spin-entry deflection: rolling with
    // stalled ailerons aggravates the stall instead of levelling it.
    if (this.law.aileronOverride === undefined
        && this.law.allowStall !== true) {
      const critical = SCHOOL_TABLES.criticalAoa(r.airspeed);
      if (Math.abs(r.alpha) > 0.70 * critical) {
        aileron = 0.0;
      }
    }
    // elevator: gentle rate-limited pitch command, or an override.
    let elevator: number;
    if (this.law.elevatorOverride !== undefined) {
      elevator = this.law.elevatorOverride;
    } else {
      const levelPitch = levelAttitudeRad(r.airspeed, r.bank, r.altitudeM);
      const excess = r.pitch - levelPitch;
      const capture = this.law.pitchCapture === true && !cursor.captureDone;
      if (capture && Math.abs(excess) <= CAPTURE_DONE
          && Math.abs(r.rateQ) <= CAPTURE_RATE_DEAD) {
        // One-way transition into the normal hold; without the latch the
        // two laws chatter when rateQ sits on the boundary.
        cursor.captureDone = true;
      }
      // The pitch target: the element's commanded attitude, or — in the
      // "VSI 0" elements — the level trim at the CURRENT speed and bank.
      // A sinking flight path raises the nose slowly (outer VS loop).
      const targetPitch = this.commandedPitchTarget(r, cursor);
      const gentle = this.law.gentlePitch === true;
      const firm = this.law.firmPitch === true;
      const steepBank = Math.abs(r.bank) > 0.75;
      // Command a bounded pitch rate toward the target; never a big step.
      // Positive q is nose-down in this body convention.
      const maxRate = firm ? PITCH_RATE_FIRM
        : gentle ? PITCH_RATE_GENTLE
        : capture ? PITCH_RATE_LEVEL_OFF
        : steepBank ? 2.0 * PITCH_RATE_NORMAL : PITCH_RATE_NORMAL;
      const rateGain = firm ? 0.9 : gentle ? 0.35 : capture ? 0.55
        : steepBank ? 0.9 : 0.55;
      const pitchError = targetPitch - r.pitch;
      const desiredPitchRate = Math.max(-maxRate,
        Math.min(maxRate, rateGain * pitchError));
      // Trim feedforward holds the CURRENT AoA's trim, while the slow
      // rate command moves the attitude; this avoids a big elevator step
      // at phase changes and lets the integral trim the residual.
      const trimAlpha = Math.max(-0.20, Math.min(0.30, r.alpha));
      const rawStickFF = (SCHOOL_TABLES.cm0
        + SCHOOL_TABLES.cmAlpha * trimAlpha) / SCHOOL_TABLES.cmDe;
      const stickFF = targetPitch < r.pitch - 0.02
        ? 0.1 * rawStickFF : rawStickFF;
      // Anti-windup: only trim near the target, never during a long
      // pull-up or level-off transit.
      const integralGain = gentle ? 0.02 : capture ? 0.04 : 0.08;
      const integralLimit = gentle ? 0.03 : 0.06;
      if (Math.abs(pitchError) <= (gentle ? 0.08 : 0.12)) {
        cursor.pitchIntegral = clamp(cursor.pitchIntegral
          + integralGain * pitchError * SCHOOL_DT, integralLimit);
      } else {
        // Far from the target, unwind stale trim so it cannot hold the
        // aircraft nose-up against a large level-off error.
        cursor.pitchIntegral *= 0.95;
      }
      const rateKd = firm ? 0.85 : gentle ? 0.45 : capture ? 0.65
        : steepBank ? 0.9 : 0.65;
      elevator = stickFF
        + rateKd * (desiredPitchRate - r.deckPitchRate)
        + cursor.pitchIntegral;
      // Gentle recovery never pulls past its commanded 10 deg attitude.
      if (gentle && r.pitch > targetPitch - 0.02) {
        elevator = Math.min(elevator,
          -clamp(1.2 * (r.pitch - targetPitch + 0.02), 0.35));
      }
      if (gentle) {
        elevator = clamp(elevator, 0.15);
      }
    }
    // Hard gentle pitch envelope: NEVER exceed 20 deg nose-up. Explicit
    // override elements (stall/spin entries, anti-spin neutral yoke) are
    // absolute and are not rewritten by this guard.
    if (this.law.elevatorOverride === undefined) {
      const noseUpRate = Math.max(0.0, r.deckPitchRate);
      const predictedPitch = r.pitch + noseUpRate * 0.5;
      if (r.pitch > PITCH_GUARD_RAD || predictedPitch > PITCH_GUARD_RAD) {
        const overshoot = Math.max(0.0, r.pitch - (PITCH_GUARD_RAD - 0.02))
          + Math.max(0.0, predictedPitch - PITCH_GUARD_RAD);
        const guard = -clamp(0.8 * overshoot + 0.5 * noseUpRate, 0.35);
        elevator = Math.min(elevator, guard);
      }
    }
    // Stall protection for normal/recovery phases: do not keep pulling
    // past the ASI-dependent critical AoA (a hard pull-up out of a dive
    // would otherwise accelerate-stall the wing). Include a short
    // look-ahead on pitch rate so the inertia does not overshoot.
    if (this.law.allowStall !== true) {
      const critical = SCHOOL_TABLES.criticalAoa(r.airspeed);
      const predicted = r.alpha - r.rateQ * 0.25;
      if (r.alpha > 0.70 * critical || predicted > 0.85 * critical) {
        const over = Math.max(r.alpha - 0.70 * critical,
          predicted - 0.85 * critical);
        // Gentle, bounded nose-down assist — never a full-scale slam.
        elevator = Math.min(elevator,
          clamp(-2.0 * over + 0.25 * r.rateQ, 0.12));
      }
    }
    // rudder: fixed, top rudder (steep turns), anti-spin, or pro-spin entry
    let rudder: number;
    if (this.law.rudder === "top") {
      // Fully depressed opposite (top) rudder in the steep turn: right
      // rudder in a left bank, left rudder in a right bank.
      rudder = this.law.bankTarget === undefined ? 0.0
        : -Math.sign(this.law.bankTarget) * RUDDER_LIMIT;
    } else if (this.law.rudder === "antiSpin") {
      // Held full opposite rudder for the spin direction — never follows
      // the instantaneous rateR sign (which reverses as the spin stops).
      // spinSign -1 = left spin -> right rudder (+RUDDER_LIMIT);
      // spinSign +1 = right spin -> left rudder (-RUDDER_LIMIT).
      rudder = -(this.law.spinSign ?? -1.0) * RUDDER_LIMIT;
    } else if (this.law.levelHold === true && this.law.rudder === 0.0) {
      // Turn coordinator zero: damp residual yaw in the level hold.
      rudder = clamp(2.5 * r.rateR, 0.35);
    } else if (this.law.rudder === "proSpin") {
      // Full rudder WITH the spin's rotation: left spin = left rudder,
      // right spin = right rudder.
      rudder = (this.law.spinSign ?? -1.0) * RUDDER_LIMIT;
    } else {
      rudder = this.law.rudder;
    }
    // throttle: the element's setting, nudged by a speed hold when the
    // element asks for one — the instructor flies attitude on the yoke
    // and SPEED ON THE POWER, the way a real pilot does.
    const speedGain = this.law.levelHold === true ? 0.25 : 0.05;
    const throttle = this.law.speedTarget === undefined
      ? this.law.throttle
      : this.law.throttle + speedGain * (this.law.speedTarget - r.airspeed);
    const gust = gustCompensationOf(r.gust);
    if (this.law.elevatorOverride === undefined
        && this.law.gentlePitch !== true
        && this.law.pitchTarget === undefined) {
      elevator += gust.elevator;
    }
    if (this.law.aileronOverride === undefined) {
      aileron += gust.aileron;
    }
    if (this.law.rudder === 0.0 || this.law.rudder === "top") {
      // Takeoff's centerline law adds its own gust term; turns/steep turns
      // still get the shared lateral trim.
      if (this.law.rudder !== "top") rudder += gust.rudder;
    }
    if (this.law.gentlePitch === true) {
      aileron = clamp(aileron, 0.20);
      rudder = clamp(rudder, 0.20);
    }
    if (clampToLimits) {
      return Float64Array.of(
        clamp(aileron, AILERON_LIMIT),
        clamp(elevator, ELEVATOR_LIMIT),
        clamp(rudder, RUDDER_LIMIT),
        Math.max(0.0, Math.min(1.0, throttle)));
    }
    return Float64Array.of(aileron, elevator, rudder, throttle);
  }
}

/** Tracks which phase a flight is in and what it has accumulated there. */
export class PhaseCursor {
  index = 0;
  ticks = 0;
  /** Ticks spent in the current waypoint (reset on every phase advance). */
  waypointTicks = 0;
  /** Current waypoint's timeout in ticks (Infinity = untimed). */
  timeoutTicks = Infinity;
  turned = 0.0;
  pitchIntegral = 0.0;   // residual only — the stick feedforward carries the trim
  /** One-way latch: a pitch-capture element has handed off to normal hold. */
  captureDone = false;
  /** Turn direction while a heading-hold roll-out is flying (+1 left, −1 right,
   *  matching right-handed CCW heading). */
  turnDirection = 1;
  private lastHeading = 0.0;
  /** Consecutive level-flight ticks in the current phase. */
  levelTicks = 0;
  /** Integral of VSI error in a steep turn, m (anti-windup clamped). */
  vsIntegral = 0;
  /** Integral of altitude error in level hold, m*s (anti-windup clamped). */
  altitudeIntegral = 0;
  /** Integral of bank error in a steep turn, rad*s (anti-windup clamped). */
  bankIntegral = 0;
  /** Altitude at the start of the current phase. */
  phaseStartAltitudeM = 0;
  /** Altitude when the current consecutive level-flight run began. */
  levelAnchorAltitudeM = 0;

  constructor(readonly phases: readonly FlightElement[], body: RigidBody,
              startIndex = 0,
              private readonly terrainHeight?: (x: number, y: number) => number) {
    const [forward] = body.bodyAxes;
    this.lastHeading = Math.atan2(forward.y, forward.x);
    this.index = Math.min(startIndex, phases.length - 1);
    this.phaseStartAltitudeM = body.position.z;
    this.levelAnchorAltitudeM = body.position.z;
    this.resetWaypointTimeout();
  }

  get current(): FlightElement {
    return this.phases[Math.min(this.index, this.phases.length - 1)];
  }

  get finished(): boolean {
    return this.index >= this.phases.length;
  }

  /** Whether the current waypoint has used up its timeout. */
  get timedOut(): boolean {
    return !this.finished && this.waypointTicks >= this.timeoutTicks;
  }

  private resetWaypointTimeout(): void {
    this.waypointTicks = 0;
    if (this.finished) {
      this.timeoutTicks = Infinity;
      return;
    }
    const timeoutS = this.current.timeoutS;
    this.timeoutTicks = Number.isFinite(timeoutS) && timeoutS > 0
      ? Math.max(1, Math.round(timeoutS / SCHOOL_DT))
      : Infinity;
  }

  /** Advance per-tick bookkeeping; returns true when the phase completed. */
  advance(body: RigidBody): boolean {
    if (this.finished) {
      return false;
    }
    const [forward] = body.bodyAxes;
    const heading = Math.atan2(forward.y, forward.x);
    this.turned += wrapPi(heading - this.lastHeading);
    this.lastHeading = heading;
    this.ticks += 1;
    this.waypointTicks += 1;
    const element = this.current;
    const readings = this.readings(body);
    if (element.attitudeLevel(readings)) {
      if (this.levelTicks === 0) {
        this.levelAnchorAltitudeM = body.position.z;
      }
      if (element.levelAltitudeOk(readings, this.levelAnchorAltitudeM)) {
        this.levelTicks += 1;
      } else {
        this.levelTicks = 0;
        this.levelAnchorAltitudeM = body.position.z;
      }
    } else {
      this.levelTicks = 0;
    }
    if (element.done({ ...readings, levelTicks: this.levelTicks })) {
      const next = this.phases[this.index + 1];
      // A turn's 180 degrees span the roll-in, the turn, AND the roll-out
      // (which lands exactly on the target heading): elements flagged
      // carryTurn keep the heading accumulator.
      const carry = next !== undefined && next.carryTurn === true;
      if (next !== undefined && next.headingHold === true) {
        this.turnDirection = this.turned >= 0.0 ? 1 : -1;
      }
      this.index += 1;
      this.ticks = 0;
      this.levelTicks = 0;
      this.phaseStartAltitudeM = body.position.z;
      this.levelAnchorAltitudeM = body.position.z;
      this.pitchIntegral = 0.0;   // the stick feedforward retrims instantly
      this.vsIntegral = 0.0;
      this.bankIntegral = 0.0;
      this.altitudeIntegral = 0.0;
      this.captureDone = false;
      this.resetWaypointTimeout();
      if (!carry) {
        this.turned = 0.0;
      }
      return true;
    }
    return false;
  }

  /** The readings the current phase law and exit conditions see. */
  readings(body: RigidBody): PhaseReadings {
    const [forward, , up] = body.bodyAxes;
    const air = body.airVelocity();
    const speed = air.length();
    // alpha: air-relative velocity against the deck (positive = wind from below)
    const vFwd = air.dot(forward);
    const vUp = air.dot(up);
    const alpha = speed > 0.5 ? Math.atan2(-vUp, Math.max(vFwd, 1e-6)) : 0.0;
    const heading = Math.atan2(forward.y, forward.x);
    // Actual heading rate from the body rotation: df/dt = omega x forward.
    const [, left, upBody] = body.bodyAxes;
    const omega = forward.scale(body.rateP)
      .add(left.scale(body.rateQ)).add(upBody.scale(body.rateR));
    const df = omega.cross(forward);
    const horizontal2 = forward.x * forward.x + forward.y * forward.y;
    const turnRate = horizontal2 > 1e-6
      ? (forward.x * df.y - forward.y * df.x) / horizontal2
      : 0.0;
    const deckPitchRate = df.z / Math.max(0.2, Math.sqrt(Math.max(
      0.0, 1.0 - forward.z * forward.z)));
    // Turn coordinator reads positive for a right turn; FLU rateR > 0 is left.
    const turnCoordinator = Math.max(-1.0, Math.min(1.0,
      (-body.rateR / Math.max(0.2, Math.cos(body.deckPitch)))
      / (3.0 * Math.PI / 60.0)));
    const terrainM = this.terrainHeight === undefined
      ? 0.0 : this.terrainHeight(body.position.x, body.position.y);
    return {
      airspeed: speed,
      altitudeM: body.position.z,
      terrainM,
      aglM: body.position.z - terrainM,
      y: body.position.y,
      lateralVelocity: body.velocity.y,
      bank: bankRadTargetOf(body),
      pitch: pitchOf(body),
      rateP: body.rateP,
      rateQ: body.rateQ,
      rateR: body.rateR,
      deckPitchRate,
      vsMps: body.velocity.z,
      turned: this.turned,
      heading,
      headingRate: turnRate,
      ticks: this.ticks,
      alpha,
      levelTicks: this.levelTicks,
      phaseStartAltitudeM: this.phaseStartAltitudeM,
      turnCoordinator,
      onGround: body.onGround,
      waypointTicks: this.waypointTicks,
      gust: gustDisturbanceOf(body),
    };
  }

  /** The instructor's raw deflection targets for the current element.
   *  `clampToLimits = false` returns the unclamped demand for training. */
  phaseTargets(body: RigidBody, clampToLimits: boolean = true):
    Float64Array {
    return this.current.targets(this.readings(body), this, clampToLimits);
  }
}

/**
 * One standard maneuver: a spawn state plus the phase procedure that flies
 * it. `desire`/`targets` carry the lesson's intent (the will handshake is
 * a later milestone). There is NO timeout: a flight lives until the
 * element chain is complete or the wheels touch the ground.
 */
export class Lesson {
  readonly phases: readonly FlightElement[];
  readonly durationCap: number;
  /** The intention tensor's goal axis bin: which higher-level goal this
   * maneuver realizes ("take off from the runway"). Follow-instructor (0)
   * and free flight (1) are reserved; the curriculum starts at 2. */
  readonly goalId: number;
  /** The HSI bearing the maneuver turns onto (the turn lessons' ±180°);
   * null = no bearing target, the needle reads centered. */
  readonly targetBearing: number | null;

  /** Deterministic gust seed for this lesson (assigned by FlightSchool
   *  from the training-run seed, or passed explicitly). */
  gustSeed = 0;
  /** Deterministic C172-bounded wind/gust condition for demonstrations. */
  windScenario: WindScenario = CALM_WIND_SCENARIO;

  constructor(readonly name: string, readonly desire: number,
              readonly targets: readonly number[],
              phases: readonly FlightElement[], options: {
                durationCap?: number,
                startKind?: "runway" | "cruise" | "cruise1000" | "cruise3000",
                startAltitudeM?: number,
                startSpeedMps?: number,
                goalId?: number,
                targetBearing?: number | null,
                gustSeed?: number,
              } = {}) {
    this.phases = phases;
    this.durationCap = options.durationCap ?? Infinity;
    this.startKind = options.startKind ?? "cruise";
    this.startAltitudeM = options.startAltitudeM ?? null;
    this.startSpeedMps = options.startSpeedMps ?? null;
    this.goalId = options.goalId ?? 1;
    this.targetBearing = options.targetBearing ?? null;
    this.gustSeed = options.gustSeed ?? 0;
  }
  readonly startKind: "runway" | "cruise" | "cruise1000" | "cruise3000";
  /** Explicit airborne start altitude (metres); null uses the standard 3000 ft. */
  readonly startAltitudeM: number | null;
  /** Explicit airborne start speed (m/s); null uses the 80 mph exercise start. */
  readonly startSpeedMps: number | null;

  /** The classroom start state for this maneuver. */
  spawn(): RigidBody {
    // Airborne exercises normally start from the same 80 mph trim, except
    // maneuvers whose entry speed is higher (e.g. 60 deg steep turns must
    // enter above the 2 g stall speed ~87 mph).
    const speed = this.startSpeedMps ?? SYLLABUS.exerciseStartMps;
    const altitude = this.startAltitudeM ?? SYLLABUS.stallAltM;
    const trim = cruiseTrimAlpha(speed, altitude);
    const gusts = new GustField(this.gustSeed, this.windScenario);
    switch (this.startKind) {
      case "runway":
        return new RigidBody(new Vec3(0.0, 0.0, SYLLABUS.runwayM),
                              new Vec3(0.0, 0.0, 0.0),
                              0.0, 0.0, 0.0, null, gusts);
      default:
        return new RigidBody(new Vec3(0.0, 0.0, altitude),
                              new Vec3(speed, 0.0, 0.0),
                              0.0, -trim, 0.0, null, gusts);
    }
  }
}

export interface DemoTickOptions {
  timeEpoch?: number;
  /** The demonstration's own recurrent signal context — its sensors'
   *  running codes, the goal's element, the patch bins. The
   *  demonstration owns it, exactly the way the student's network
   *  owns its own. */
  context: TensorContext;
  /** The PREVIOUS decision tick's element and situation bus state, so
   *  the demonstration can stamp the goal tensor's state transition
   *  (the element the plan advanced FROM, under the situation it
   *  advanced from). Null on the first decision tick. */
  prevDecision?: { elementId: number; situation: number } | null;
}

export interface DemoTickResult {
  stamped: boolean;
  /** The situation bus state the stamp landed at (when stamped). */
  situation?: number;
}

/** Advance one fixed tick; returns false when the flight has ended.
 *  The machine is sealed (physics/aircraft.ts): `commands` is a COPY of
 *  the hand's own input state, the actuators are not exposed at all. */
export interface Stepper {
  step(): boolean;
  readonly body: RigidBody;
  readonly commands: Float64Array;
  readonly lesson: Lesson;
  readonly cursor: PhaseCursor;
  readonly seconds: number;
  readonly finished: boolean;
}

/** The hand's decisions as the controls panel shows them
 *  (see ClassroomFlight.handInputs): the commands are the aircraft's own
 *  (Aircraft.commands); these are the choices on top of them. */
export interface HandInputs {
  /** The student's last per-channel decision (the commanded lever level
   *  0..6, or -1 for hold), or null while the instructor eases (no
   *  decisions happen). */
  readonly choices: Int32Array | null;
  /** Whether a decision window just opened — the 5 Hz brain beat. */
  readonly fresh: boolean;
  /** Player key directions per channel (-1/0/+1) for AERT lights. */
  readonly playerDirections?: readonly number[] | null;
  readonly trim?: number;
  /** Player flap selector detent (0..3) and wheel-brake demands (0..1). */
  readonly flapSelector?: number;
  readonly brakeLeft?: number;
  readonly brakeRight?: number;
}

/** Shared tick machinery: phase advance, the pin, ground contact.
 *  The machine is ONE Aircraft (physics/aircraft.ts) — the instructor
 *  and the student both fly this same class; the flight class is only
 *  the hand at its controls. */
abstract class ClassroomFlight implements Stepper {
  readonly aircraft: Aircraft;
  readonly cursor: PhaseCursor;
  tick = 0;
  protected ended = false;
  private failureReasonValue: string | null = null;
  private failedWaypointValue: string | null = null;
  protected readonly steps: number;
  /** Auxiliary targets commanded by the Player, if any; AI/instructor neutral. */
  protected auxiliaryTargets: AuxiliaryControlTargets | undefined = undefined;

  constructor(readonly lesson: Lesson, protected readonly school: FlightSchool,
              protected readonly policy: ServoPolicy,
              timeCapSeconds?: number) {
    // The maneuver's start: the SAME spawn for the instructor and the
    // student — level flight at 80 mph (the runway for takeoff), wings
    // level, nose at the trim.
    this.aircraft = new Aircraft(lesson.spawn());
    this.cursor = new PhaseCursor(lesson.phases, this.aircraft.body);
    // NO TIMEOUT by default: the flight lives until the scenario's
    // element chain is complete or the wheels touch the ground. A cap is
    // an explicit opt-in for the headless tools only (SchoolSession's
    // examCap).
    this.steps = timeCapSeconds === undefined
      ? Infinity
      : Math.floor(timeCapSeconds / school.dt);
  }

  /** The physical body of the flight's one aircraft. */
  get body(): RigidBody {
    return this.aircraft.body;
  }

  get seconds(): number {
    return this.tick * this.school.dt;
  }

  get finished(): boolean {
    return this.ended;
  }

  /** Whether the flight failed (e.g. a waypoint timeout). */
  get failed(): boolean {
    return this.failureReasonValue !== null;
  }

  /** Failure reason, or null when the flight did not fail. */
  get failureReason(): string | null {
    return this.failureReasonValue;
  }

  /** The waypoint label that failed, if any. */
  get failedWaypoint(): string | null {
    return this.failedWaypointValue;
  }

  /** The hand's own input state — a COPY (the machine is sealed). */
  get commands(): Float64Array {
    return Float64Array.from(this.handCommands());
  }

  protected abstract handCommands(): Float64Array;

  abstract step(): boolean;

  /**
   * What the hand at the controls is INPUTTING right now — the controls
   * panel's truth, so the viewer can SEE the student's inputs as they
   * happen:
   *  - the commanded targets live on the aircraft itself
   *    (Aircraft.commands — the hand's inputs);
   *  - choices: the student's LAST per-channel decision — the commanded
   *    lever level (0..6) or hold (-1) — null while the instructor's
   *    hand eases its smooth demonstration path (no decisions happen);
   *  - fresh: whether a decision window just opened — the 5 Hz brain
   *    beat made visible.
   */
  abstract get handInputs(): HandInputs;

  /** One physics tick with the phase bookkeeping and the runway pin. */
  /** One tick of the shared machine: the physics, the runway pin, the
   *  cursor's advance, the ground check. Returns whether this
   *  aircraft is still flying (false = grounded, or its plan
   *  complete). Used for the flight's own aircraft AND the shadow
   *  instructor's twin. */
  protected stepAircraft(aircraft: Aircraft, cursor: PhaseCursor,
                         commands: Float64Array,
                         auxiliary?: AuxiliaryControlTargets): boolean {
    const alive = stepMachine(this.school, aircraft, cursor, commands,
      auxiliary);
    if (cursor.timedOut && !this.failed) {
      this.failureReasonValue = "waypoint-timeout";
      this.failedWaypointValue = cursor.current.label;
      this.ended = true;
      return false;
    }
    return alive;
  }

  protected tickPhysics(commands: Float64Array,
                        auxiliary?: AuxiliaryControlTargets): boolean {
    const alive = this.stepAircraft(this.aircraft, this.cursor, commands,
      auxiliary ?? this.auxiliaryTargets);
    this.tick += 1;
    if (!alive || this.tick >= this.steps) {
      this.ended = true;
      return false;
    }
    return true;
  }

}

/** The instructor demonstrates the lesson once; stamps land per phase. */
export class DemoFlight extends ClassroomFlight {
  readonly hand: InstructorHand;
  stamped = 0;
  /** The demonstration's own recurrent signal context — its sensors'
   *  running codes (the recurrence), carried decision to decision
   *  exactly the way the student's network carries its own. */
  readonly context: TensorContext;
  /** The last STAMPED decision (element + situation bus), so the next
   *  stamp can record the goal tensor's state transition. */
  private lastDecision: { elementId: number; situation: number } | null = null;

  constructor(school: FlightSchool, lesson: Lesson, policy: ServoPolicy,
              private readonly timeEpoch = 0) {
    super(lesson, school, policy);
    this.context = new TensorContext(lesson.phases[0].elementId);
    // Parked on the runway, the hand starts neutral-idle; already flying,
    // it starts at the trim.
    this.hand = new InstructorHand(startCommandsFor(lesson.startKind));
  }

  protected handCommands(): Float64Array {
    return this.hand.commands;
  }

  /** The instructor's hand: smooth eased inputs, no decisions to show. */
  get handInputs(): HandInputs {
    return { choices: null, fresh: false };
  }
  step(): boolean {
    if (this.ended) {
      return false;
    }
    const dt = this.school.dt;
    // The element's control law runs every tick (the hand chases live
    // targets); the stamp decision happens at decision ticks, reading
    // the same raw.
    const raw = this.cursor.phaseTargets(this.body);
    // THE PULSE CADENCE: the sensors are stunned one decision per
    // arrival, so they fire every SECOND decision (PULSE_EVERY) — and
    // the demonstration stamps at exactly that rhythm, or it would
    // stamp a path the student's own cadence never walks.
    if (this.tick % DECISION_EVERY === 0
        && (this.tick / DECISION_EVERY) % PULSE_EVERY === 0) {
      const demo = this.school.demoTick(this.policy, this.lesson, this.cursor,
                                       this.body, this.aircraft.surfacePositions,
                                       raw, { timeEpoch: this.timeEpoch,
                                              context: this.context,
                                              prevDecision: this.lastDecision });
      this.stamped += demo.stamped ? 1 : 0;
      if (demo.stamped) {
        this.lastDecision = { elementId: this.cursor.current.elementId,
                             situation: demo.situation! };
      }
    }
    const rates = this.cursor.current.stamp ? undefined : InstructorHand.entry();
    const smooth = this.hand.easeToward(raw, dt, rates);
    return this.tickPhysics(Float64Array.from(smooth));
  }
}
/**
 * One recorded tick of a student's repeat, for goal scoring. The same
 * readings the phase laws see, snapshotted at each decision tick with the
 * phase the student's own cursor was in.
 */
export interface GoalSample {
  readonly phaseIndex: number;
  readonly airspeed: number;
  readonly altitudeM: number;
  readonly bank: number;
  readonly pitch: number;
  readonly vsMps: number;
  readonly turned: number;
  readonly heading: number;
  readonly alpha: number;
  readonly rateQ: number;
  readonly rateR: number;
  readonly turnCoordinator: number;
  readonly onGround: boolean;
  readonly phaseStartAltitudeM: number;
}

/** The student's repeat, recorded at every decision tick. */
export class GoalTrace {
  readonly samples: GoalSample[] = [];

  record(phaseIndex: number, r: PhaseReadings): void {
    this.samples.push({
      phaseIndex, airspeed: r.airspeed, altitudeM: r.altitudeM,
      bank: r.bank, pitch: r.pitch, vsMps: r.vsMps, turned: r.turned,
      heading: r.heading, alpha: r.alpha, rateQ: r.rateQ,
      rateR: r.rateR, turnCoordinator: r.turnCoordinator,
      onGround: r.onGround,
      phaseStartAltitudeM: r.phaseStartAltitudeM,
    });
  }

  ofPhase(phaseIndex: number): readonly GoalSample[] {
    return this.samples.filter((s) => s.phaseIndex === phaseIndex);
  }

  lastOfPhase(phaseIndex: number): GoalSample | null {
    const ofPhase = this.ofPhase(phaseIndex);
    return ofPhase.length === 0 ? null : ofPhase[ofPhase.length - 1];
  }

  /** The flight's final sample (null before the first decision tick). */
  last(): GoalSample | null {
    return this.samples.length === 0 ? null : this.samples[this.samples.length - 1];
  }
}

/** A goal judge: what fraction (0..1) of the goal the repeat earned. */
export type GoalJudge = (trace: GoalTrace, phaseIndex: number) => number;

/** One known, named goal of a maneuver. */
export interface ManeuverGoal {
  readonly label: string;
  readonly judge: GoalJudge;
}

/**
 * The repeat flies pure memory: the student flies exactly what it
 * remembers from the demonstration. The exploration lottery (5% random
 * commands) turned out to cost more than it gave — one random jab
 * mid-rotation or mid-turn is enough to fail a hold goal, and a retry
 * after a re-demonstration differs anyway when the student's own flight
 * diverges from the demo it watched.
 */
export const REPEAT_EPSILON = 0.0;

/** Number of 0.2 s goal samples in a 3 s sustained level hold. */
export const LEVEL_HOLD_SAMPLES =
  Math.max(1, Math.round(LEVEL_FLIGHT_TOLERANCES.holdTicks / DECISION_EVERY));

/** Whether a recorded goal sample is restored level flight at altitudeM
 *  (null = hold whatever altitude the level run has settled on). */
export function levelFlightSampleOk(s: GoalSample,
                                    altitudeM: number | null): boolean {
  const levelPitch = levelAttitudeRad(s.airspeed, s.bank, s.altitudeM);
  return Math.abs(s.pitch - levelPitch) <= LEVEL_FLIGHT_TOLERANCES.pitchRad
    && Math.abs(s.rateQ) <= LEVEL_FLIGHT_TOLERANCES.pitchRateRadS
    && Math.abs(s.bank) <= LEVEL_FLIGHT_TOLERANCES.bankRad
    && Math.abs(s.airspeed - LEVEL_FLIGHT_SPEED_MPS)
      <= LEVEL_FLIGHT_TOLERANCES.speedMps
    && Math.abs(s.vsMps) <= LEVEL_FLIGHT_TOLERANCES.vsMps
    && Math.abs(s.turnCoordinator) <= LEVEL_FLIGHT_TOLERANCES.turn
    && (altitudeM === null
      || Math.abs(s.altitudeM - altitudeM) <= LEVEL_FLIGHT_TOLERANCES.altitudeM);
}

/** Goal helpers: the band-hold and the phase-event shapes. */
export const GoalChecks = {
  /** The fraction of a phase's samples that satisfy the band check. */
  hold: (label: string, ok: (s: GoalSample) => boolean): ManeuverGoal => ({
    label,
    judge: (trace, phaseIndex) => {
      const ofPhase = trace.ofPhase(phaseIndex);
      if (ofPhase.length === 0) {
        return 0.0;
      }
      let good = 0;
      for (const s of ofPhase) {
        if (ok(s)) {
          good += 1;
        }
      }
      return good / ofPhase.length;
    },
  }),
  /** All-or-nothing on the phase's last recorded sample. */
  atPhaseEnd: (label: string, ok: (s: GoalSample) => boolean): ManeuverGoal => ({
    label,
    judge: (trace, phaseIndex) => {
      const s = trace.lastOfPhase(phaseIndex);
      return s !== null && ok(s) ? 1.0 : 0.0;
    },
  }),
  /** All-or-nothing on the flight's last recorded sample. */
  atFlightEnd: (label: string, ok: (s: GoalSample) => boolean): ManeuverGoal => ({
    label,
    judge: (trace) => {
      const s = trace.last();
      return s !== null && ok(s) ? 1.0 : 0.0;
    },
  }),
  /**
   * Sustained condition: full credit requires requiredSamples consecutive
   * decision-tick samples satisfying ok (default 15 = 3 s at 0.2 s/sample).
   * Partial credit is the longest run divided by the requirement.
   */
  sustained: (label: string, ok: (s: GoalSample) => boolean,
              requiredSamples: number = LEVEL_HOLD_SAMPLES): ManeuverGoal => ({
    label,
    judge: (trace, phaseIndex) => {
      const ofPhase = trace.ofPhase(phaseIndex);
      if (ofPhase.length === 0) {
        return 0.0;
      }
      let run = 0;
      let best = 0;
      for (const s of ofPhase) {
        if (ok(s)) {
          run += 1;
          if (run > best) {
            best = run;
          }
        } else {
          run = 0;
        }
      }
      return Math.min(1.0, best / Math.max(1, requiredSamples));
    },
  }),
  /**
   * All-or-nothing on the first sample anywhere in the repeat that meets
   * the trigger — used for "rotate at 60-65 mph": the first nose-up is the
   * rotation, and its airspeed is the grade.
   */
  firstWhere: (label: string, trigger: (s: GoalSample) => boolean,
               ok: (s: GoalSample) => boolean): ManeuverGoal => ({
    label,
    judge: (trace) => {
      for (const s of trace.samples) {
        if (trigger(s)) {
          return ok(s) ? 1.0 : 0.0;
        }
      }
      return 0.0;
    },
  }),
};

// ============================================================================
// THE ATOMIC ELEMENTS — one small class per chunk of a maneuver, each
// owning its vocabulary word (the tensor's element axis), its control
// law parameters, its exit condition, and its named goals.
// ============================================================================

/** Shared runway centerline steering law for roll and rotation: lateral
 *  offset, heading, yaw rate and deterministic lateral gust feedforward,
 *  all bounded to the mechanical rudder stop. */
export function runwaySteeringRudder(r: PhaseReadings): number {
  const gust = gustCompensationOf(r.gust);
  return clamp(0.09 * r.y + 1.8 * r.heading + 0.45 * r.rateR
    + gust.rudder, RUDDER_LIMIT);
}

/**
 * TAKEOFF ROLL: full throttle, yoke neutral, wings level on the gear —
 * roll on the ground until rotation speed.
 */
export class RunwayRollElement extends FlightElement {
  readonly name: ElementName = "roll";
  readonly stamp = true;
  readonly pin = true;

  constructor() {
    super({ bankTarget: 0.0, elevatorOverride: 0.0, rudder: 0.0, throttle: 1.0 });
  }

  override get label(): string {
    return "roll";
  }

  override get timeoutS(): number {
    return 30.0;
  }

  readonly goals = [
    GoalChecks.hold(
      "roll on the runway, wings level, nose on the wheels",
      (s) => s.onGround && Math.abs(s.pitch) <= 0.06
             && Math.abs(s.bank) <= GOAL_TOLERANCES.wingsLevel),
    GoalChecks.atPhaseEnd(
      "accelerate to 62 mph on the roll",
      (s) => s.airspeed >= 0.98 * SYLLABUS.rotateMps),
  ];

  override targets(r: PhaseReadings, cursor: PhaseCursor,
                   clampToLimits: boolean = true): Float64Array {
    const out = super.targets(r, cursor, clampToLimits);
    const rudder = runwaySteeringRudder(r);
    out[2] = clampToLimits ? clamp(rudder, RUDDER_LIMIT) : rudder;
    return out;
  }

  done(r: PhaseReadings): boolean {
    return r.airspeed >= SYLLABUS.rotateMps;
  }
}

/**
 * ROTATION: at 62 mph (60-65 band) pull the yoke and HOLD THE PULL through ground
 * effect — the deck comes up to the 15° climb attitude while the wing
 * starts to carry.
 */
export class RotateElement extends FlightElement {
  readonly name: ElementName = "rotate";
  readonly stamp = true;
  readonly pin = true;

  constructor() {
    super({ pitchTarget: SYLLABUS.pitchClimb, bankTarget: 0.0,
            rudder: 0.0, throttle: 1.0, allowStall: true });
  }

  override get label(): string {
    return "rotate";
  }

  override get timeoutS(): number {
    return 30.0;
  }

  readonly goals = [
    GoalChecks.firstWhere(
      "rotate at 60-65 mph (target 62 mph)",
      (s) => s.pitch > 0.01 && s.airspeed >= 55.0 / 2.23694,
      (s) => s.airspeed >= 60.0 / 2.23694
             && s.airspeed <= 65.0 / 2.23694),
    GoalChecks.hold("hold 15° pitch through ground effect to 100 ft",
      (s) => Math.abs(s.pitch - SYLLABUS.pitchClimb) <= GOAL_TOLERANCES.pitchHold),
    GoalChecks.atPhaseEnd("lift off to 100 ft",
      (s) => s.altitudeM >= SYLLABUS.runwayM + SYLLABUS.liftOffToM - 2.0),
  ];

  override targets(r: PhaseReadings, cursor: PhaseCursor,
                   clampToLimits: boolean = true): Float64Array {
    const out = super.targets(r, cursor, clampToLimits);
    const rudder = runwaySteeringRudder(r);
    out[2] = clampToLimits ? clamp(rudder, RUDDER_LIMIT) : rudder;
    // Once airborne, a small cross-track bank keeps the liftoff track on
    // the runway centerline (wheels level while still rolling on the gear).
    if (r.altitudeM > SYLLABUS.runwayM + 0.2) {
      const bankTarget = clamp(0.04 * r.y + 0.35 * r.lateralVelocity, 0.35);
      out[0] = clamp(out[0] + 1.2 * (bankTarget - r.bank) - 0.4 * r.rateP,
        AILERON_LIMIT);
    }
    // On the gear the nose strut resists pitch-up: add a bounded pull so
    // the elevator can unload it and establish the climb attitude.
    const pull = clamp(SYLLABUS.pitchClimb - r.pitch, 0.28);
    out[1] = clampToLimits
      ? clamp(out[1] + pull, ELEVATOR_LIMIT)
      : out[1] + pull;
    return out;
  }

  done(r: PhaseReadings): boolean {
    return r.altitudeM >= SYLLABUS.runwayM + SYLLABUS.liftOffToM;
  }
}

/**
 * CLIMB: hold the climb attitude, wings level, full throttle — the
 * takeoff's 15° climb to 1000 ft; stall/spin recovery uses the same
 * gentle element with a 10° target back to 3000 ft.
 */
export class ClimbElement extends FlightElement {
  readonly name: ElementName = "climb";
  readonly stamp = true;
  private readonly pitchTarget: number;
  private readonly altitudeName: string;
  private readonly timeoutSeconds: number;
  readonly goals: readonly ManeuverGoal[];

  constructor(private readonly toAltitudeM: number,
              options: { pitchTarget?: number; gentle?: boolean;
                         altitudeName?: string; timeoutS?: number } = {}) {
    const pitchTarget = options.pitchTarget ?? SYLLABUS.pitchClimb;
    super({ pitchTarget, gentlePitch: options.gentle === true,
            bankTarget: 0.0, rudder: 0.0, throttle: 1.0,
            allowStall: options.gentle === true });
    this.pitchTarget = pitchTarget;
    this.altitudeName = options.altitudeName
      ?? `${Math.round(toAltitudeM * 3.28084)} ft`;
    // Conservative physical climb budget: at least 1 m/s average climb
    // from runway altitude plus a 30 s entry/trim margin.
    this.timeoutSeconds = options.timeoutS
      ?? Math.max(30.0, (toAltitudeM - SYLLABUS.runwayM) / 1.0 + 30.0);
    const pitchDeg = Math.round(pitchTarget * 180.0 / Math.PI);
    this.goals = [
      GoalChecks.hold(
        `climb at ${pitchDeg}° to ${this.altitudeName}, wings level`,
        (s) => Math.abs(s.pitch - pitchTarget) <= GOAL_TOLERANCES.pitchHold
               && Math.abs(s.bank) <= GOAL_TOLERANCES.wingsLevel),
      GoalChecks.atPhaseEnd(
        `reach ${this.altitudeName} in the climb`,
        (s) => Math.abs(s.altitudeM - this.toAltitudeM) <= 25.0),
    ];
  }

  override get timeoutS(): number {
    return this.timeoutSeconds;
  }

  done(r: PhaseReadings): boolean {
    return r.altitudeM >= this.toAltitudeM - LEVEL_OFF_LEAD_S * r.vsMps
           && r.vsMps >= -0.2;
  }
}

/**
 * LEVEL OFF: break the climb with the firm, gradually-released nose-down
 * and settle onto the target altitude, smooth — 1000 ft after takeoff,
 * 3000 ft after the stall/spin recovery.
 */
export class LevelOffElement extends FlightElement {
  readonly name: ElementName = "level off";
  readonly stamp = true;
  private readonly atAltitudeM: number;
  private readonly altitudeName: string;

  constructor(atAltitudeM: number, altitudeName: string) {
    super({ pitchCapture: true, vsTarget: 0.0, bankTarget: 0.0,
            speedTarget: LEVEL_FLIGHT_SPEED_MPS,
            altitudeTarget: atAltitudeM, levelHold: true,
            rudder: 0.0, throttle: SYLLABUS.cruiseThrottle });
    this.atAltitudeM = atAltitudeM;
    this.altitudeName = altitudeName;
    this.goals = [
      GoalChecks.sustained(
        `level off at ${altitudeName}: wings level, VSI ~0, 80 mph, hold 3 s`,
        (s) => levelFlightSampleOk(s, this.atAltitudeM)),
    ];
  }

  override get timeoutS(): number {
    return 20.0;
  }

  override levelAltitudeOk(r: PhaseReadings,
                           _anchorAltitudeM: number): boolean {
    return Math.abs(r.altitudeM - this.atAltitudeM)
      <= LEVEL_FLIGHT_TOLERANCES.altitudeM;
  }

  done(r: PhaseReadings): boolean {
    // 3 simulated seconds of restored level flight at the target altitude.
    return r.levelTicks >= LEVEL_FLIGHT_TOLERANCES.holdTicks;
  }
}

/** LEVEL CRUISE: hands-off, 85 mph, 2300 RPM, wings level, VSI 0. */
export class CruiseElement extends FlightElement {
  readonly name: ElementName = "cruise";
  readonly stamp = true;

  constructor() {
    super({ vsTarget: 0.0, bankTarget: 0.0, levelHold: true,
            speedTarget: SYLLABUS.cruiseSpeedMps,
            rudder: 0.0, throttle: SYLLABUS.cruiseThrottle });
  }

  readonly goals = [
    GoalChecks.sustained("hold altitude (VSI ~0) for 3 s",
      (s) => Math.abs(s.vsMps) <= GOAL_TOLERANCES.vsLevel),
    GoalChecks.sustained("wings level for 3 s",
      (s) => Math.abs(s.bank) <= GOAL_TOLERANCES.wingsLevel),
    GoalChecks.sustained("hold 80 mph for 3 s",
      (s) => Math.abs(s.airspeed - SYLLABUS.cruiseSpeedMps)
             <= GOAL_TOLERANCES.speedHold),
    GoalChecks.sustained("hold level flight for 3 s",
      (s) => levelFlightSampleOk(s, s.phaseStartAltitudeM)),
  ];

  done(r: PhaseReadings): boolean {
    return r.levelTicks >= LEVEL_FLIGHT_TOLERANCES.holdTicks;
  }
}

/** ROLL IN: roll to the target bank and start the turn. */
export class RollInElement extends FlightElement {
  readonly name: ElementName = "roll in";
  readonly stamp = true;
  private readonly minEntrySpeedMps: number | null;

  constructor(bank: number, speedTarget: number, throttle: number,
              rudder: RudderLaw, vsTarget: number = 0.0,
              pitchTarget?: number) {
    super({ bankTarget: bank, carryTurn: false, vsTarget,
            speedTarget, rudder, throttle, pitchTarget,
            allowStall: Math.abs(bank) > 0.8 });
    const target = Math.abs(bank);
    // A steep turn needs energy before the bank loads the wing: hold
    // wings level at full power until 90% of the steep-turn speed.
    this.minEntrySpeedMps = target > 0.8 ? speedTarget * 0.95 : null;
    const bankDeg = Math.round(target * 180.0 / Math.PI);
    const label = Math.abs(target - SYLLABUS.bankSteep) < 0.05
      ? `roll into the ${bankDeg}° steep-turn bank`
      : `roll into the ${bankDeg}° bank (20-30° band)`;
    this.goals = [
      GoalChecks.atPhaseEnd(label,
        (s) => Math.abs(s.bank) >= 0.9 * target
               && Math.abs(s.bank) <= 1.3 * target),
    ];
  }

  override get label(): string {
    return "bank";
  }

  override get timeoutS(): number {
    return this.minEntrySpeedMps === null ? DEFAULT_WAYPOINT_TIMEOUT_S : 90.0;
  }

  override targets(r: PhaseReadings, cursor: PhaseCursor,
                   clampToLimits: boolean = true): Float64Array {
    if (this.minEntrySpeedMps !== null
        && r.airspeed < this.minEntrySpeedMps) {
      const out = super.targets(r, cursor, clampToLimits);
      const aileron = clamp(-1.2 * r.bank - 0.9 * r.rateP, AILERON_LIMIT);
      out[0] = aileron;
      out[3] = 1.0;
      return out;
    }
    return super.targets(r, cursor, clampToLimits);
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(r.bank) >= 0.95 * Math.abs(this.law.bankTarget!);
  }
}

/** TURN: hold the bank, nose on the horizon, through the full 180°. */
export class TurnElement extends FlightElement {
  readonly name: ElementName = "turn";
  readonly stamp = true;
  private readonly leadOut: number;
  private readonly speedTarget: number;
  private readonly steep: boolean;

  constructor(bank: number, speedTarget: number, throttle: number,
              rudder: RudderLaw, leadOut: number, steep: boolean) {
    super({ bankTarget: bank, carryTurn: true, vsTarget: 0.0,
            speedTarget, rudder, throttle, allowStall: steep });
    this.leadOut = leadOut;
    this.speedTarget = speedTarget;
    this.steep = steep;
    const speedMph = Math.round(speedTarget * 2.23694);
    this.goals = [
      steep
        ? GoalChecks.hold("hold the bank at 60° (steep turn)",
            (s) => Math.abs(s.bank) >= 0.85 * SYLLABUS.bankSteep
                   && Math.abs(s.bank) <= 1.15 * SYLLABUS.bankSteep)
        : GoalChecks.hold("hold the bank in the 20-30° band",
            (s) => Math.abs(s.bank) >= 0.9 * SYLLABUS.bankTurn
                   && Math.abs(s.bank) <= 1.3 * SYLLABUS.bankTurn),
      GoalChecks.hold(
        steep
          ? "hold altitude through the steep turn (elevator + top rudder)"
          : "hold altitude through the turn (elevator)",
        (s) => Math.abs(s.vsMps) <= (steep ? 1.5 : 1.0) * GOAL_TOLERANCES.vsTurn),
      GoalChecks.hold(
        steep ? `hold ~${speedMph} mph through the steep turn`
              : "hold ~85 mph through the turn",
        (s) => Math.abs(s.airspeed - (steep ? speedTarget : 85.0 / 2.23694))
               <= (steep ? 8.0 : 4.0)),
    ];
  }

  override get label(): string {
    return "keep turn";
  }

  override get timeoutS(): number {
    return 60.0;
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(r.turned) >= SYLLABUS.turnAmount - this.leadOut;
  }
}

/** ROLL OUT: the heading-hold roll-out onto exactly ±180°, wings level.
 *  The roll-out COMPLETES the turn — it carries the heading accumulator
 *  and lands on the target — so the 180° goal is graded here, at the
 *  end of the element that finishes the maneuver. */
export class RollOutElement extends FlightElement {
  readonly name: ElementName = "roll out";
  readonly stamp = true;

  constructor(speedTarget: number = SYLLABUS.cruiseSpeedMps,
              throttle: number = SYLLABUS.cruiseThrottle,
              vsTarget: number = 0.0, pitchTarget?: number) {
    super({ headingHold: true, carryTurn: true, vsTarget,
            bankTarget: 0.0, levelHold: true,
            speedTarget, rudder: 0.0, throttle, pitchTarget });
    this.goals = [
      GoalChecks.atPhaseEnd("roll out to a full 180°",
        (s) => Math.abs(s.turned) >= 0.87 * SYLLABUS.turnAmount
               && Math.abs(s.turned) <= 1.06 * SYLLABUS.turnAmount),
      GoalChecks.atPhaseEnd("wings level on the roll-out heading",
        (s) => Math.abs(s.bank) <= GOAL_TOLERANCES.wingsLevel),
      GoalChecks.sustained("hold level flight for 3 s after roll-out",
        (s) => levelFlightSampleOk(s, null)),
    ];
  }

  override get label(): string {
    return "level off";
  }

  override get timeoutS(): number {
    return 45.0;
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(wrapPi(Math.PI - Math.abs(r.turned))) <= 0.014
           && Math.abs(r.bank) <= 0.022
           && r.levelTicks >= LEVEL_FLIGHT_TOLERANCES.holdTicks;
  }
}

/** HEAD TO: capture and hold an ABSOLUTE target heading. Unlike the
 *  relative 180° turn lessons, this is a closed-loop heading skill: it
 *  stays engaged with heading feedback until the target is reached and
 *  the wings are level, then settles. */
export class HeadToElement extends FlightElement {
  readonly name: ElementName = "turn";
  readonly stamp = true;
  private readonly capture: boolean;

  constructor(readonly targetHeading: number,
              options: { capture?: boolean } = {}) {
    super({ headingTo: () => targetHeading, vsTarget: 0.0,
            speedTarget: SYLLABUS.cruiseSpeedMps,
            rudder: 0.0, throttle: SYLLABUS.cruiseThrottle });
    this.capture = options.capture === true;
    const headingDeg = Math.round(
      ((targetHeading * 180.0 / Math.PI) % 360 + 360) % 360);
    this.goals = this.capture
      ? [
        GoalChecks.atPhaseEnd(
          `capture the ${headingDeg}° target heading`,
          (s) => Math.abs(wrapPi(targetHeading - s.heading)) <= 0.03),
        GoalChecks.atPhaseEnd("wings level on the target heading",
          (s) => Math.abs(s.bank) <= GOAL_TOLERANCES.wingsLevel),
      ]
      : [
        GoalChecks.atPhaseEnd(
          `roll into the turn toward the ${headingDeg}° target heading`,
          (s) => Math.abs(s.bank) >= 0.10),
      ];
  }

  override get label(): string {
    return this.capture ? "capture target heading"
      : "bank/turn toward target heading";
  }

  override get timeoutS(): number {
    return this.capture ? 60.0 : 15.0;
  }

  done(r: PhaseReadings): boolean {
    if (!this.capture) {
      return Math.abs(r.bank) >= 0.20;
    }
    return Math.abs(wrapPi(this.targetHeading - r.heading)) <= 0.02
      && Math.abs(r.bank) <= 0.03;
  }
}

/** SETTLE: hold level and let the aircraft settle after the roll-out. */
export class SettleElement extends FlightElement {
  readonly name: ElementName = "settle";
  readonly stamp = true;

  constructor() {
    super({ vsTarget: 0.0, bankTarget: 0.0, levelHold: true,
            speedTarget: SYLLABUS.cruiseSpeedMps,
            rudder: 0.0, throttle: SYLLABUS.cruiseThrottle });
    this.goals = [
      GoalChecks.sustained(
        "hold level flight at 80 mph, wings level, VSI ~0 for 3 s",
        (s) => levelFlightSampleOk(s, s.phaseStartAltitudeM)),
    ];
  }

  override get label(): string {
    return "level off";
  }

  override get timeoutS(): number {
    return 15.0;
  }

  done(r: PhaseReadings): boolean {
    // 3 simulated seconds of restored level flight after the maneuver.
    return r.levelTicks >= LEVEL_FLIGHT_TOLERANCES.holdTicks;
  }
}

/** DESCEND: nose below the horizon at the descent attitude, speed on
 *  the power, wings level, down to the target altitude. */
export class DescendElement extends FlightElement {
  readonly name: ElementName = "descend";
  readonly stamp = true;
  private readonly altitudeName: string;

  constructor(private readonly toAltitudeM: number,
              altitudeName?: string) {
    super({ pitchTarget: SYLLABUS.pitchDescend, bankTarget: 0.0,
            rudder: 0.0, throttle: SYLLABUS.descendThrottle,
            speedTarget: SYLLABUS.cruiseSpeedMps });
    this.altitudeName = altitudeName
      ?? `${Math.round(toAltitudeM * 3.28084)} ft`;
    this.goals = [
      GoalChecks.hold("descend nose-down, wings level",
        (s) => s.pitch <= -0.01
               && Math.abs(s.bank) <= GOAL_TOLERANCES.wingsLevel),
      GoalChecks.hold("hold ~85 mph in the descent",
        (s) => Math.abs(s.airspeed - 85.0 / 2.23694) <= 4.0),
      GoalChecks.atPhaseEnd(`reach ${this.altitudeName} in the descent`,
        (s) => Math.abs(s.altitudeM - this.toAltitudeM) <= 25.0),
    ];
  }

  override get timeoutS(): number {
    return 90.0;
  }

  done(r: PhaseReadings): boolean {
    return r.altitudeM <= this.toAltitudeM + LEVEL_OFF_LEAD_S * (-r.vsMps)
           && r.vsMps <= -0.2;
  }
}

/**
 * CLIMBING TURN: the bank and the climb held together through the full
 * 180° — the vertical speed on the elevator, the speed on the power.
 */
export class ClimbingTurnElement extends FlightElement {
  readonly name: ElementName = "climbing turn";
  readonly stamp = true;
  private readonly leadOut: number;

  constructor(bank: number, private readonly vsTarget: number,
              speedTarget: number, throttle: number, rudder: RudderLaw,
              leadOut: number, private readonly steep: boolean,
              pitchTarget?: number) {
    super({ bankTarget: bank, carryTurn: true, vsTarget,
            speedTarget, rudder, throttle, pitchTarget,
            allowStall: steep });
    this.leadOut = leadOut;
    const speedMph = Math.round(speedTarget * 2.23694);
    this.goals = [
      steep
        ? GoalChecks.hold("hold the bank at 60° (steep climbing turn)",
            (s) => Math.abs(s.bank) >= 0.85 * SYLLABUS.bankSteep
                   && Math.abs(s.bank) <= 1.15 * SYLLABUS.bankSteep)
        : GoalChecks.hold("hold the bank in the 20-30° band",
            (s) => Math.abs(s.bank) >= 0.9 * SYLLABUS.bankTurn
                   && Math.abs(s.bank) <= 1.3 * SYLLABUS.bankTurn),
      GoalChecks.hold(
        steep ? "hold positive VSI through the steep climbing turn"
              : "hold the climb attitude through the turn",
        (s) => steep ? s.vsMps > 0.0 : s.pitch > 0.05),
      GoalChecks.hold(
        steep ? "hold ~90 mph through the steep climbing turn"
              : `hold ~${speedMph} mph through the climbing turn`,
        (s) => Math.abs(s.airspeed
          - (steep ? 90.0 / 2.23694 : speedTarget))
          <= (steep ? 7.0 : 4.0)),
      ...(steep ? [GoalChecks.hold(
        "hold a positive nose attitude in the steep climbing turn",
        (s) => s.pitch >= 0.06 && s.pitch <= 0.40)] : []),
    ];
  }

  override get label(): string {
    return "keep turn";
  }

  override get timeoutS(): number {
    return 60.0;
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(r.turned) >= SYLLABUS.turnAmount - this.leadOut;
  }
}

/**
 * DESCENDING TURN: the bank and a steady descent held together through
 * the full 180° — power low, the speed on the throttle, the nose below
 * the horizon the whole way round.
 */
export class DescendingTurnElement extends FlightElement {
  readonly name: ElementName = "descending turn";
  readonly stamp = true;
  private readonly leadOut: number;

  constructor(bank: number, private readonly vsTarget: number,
              speedTarget: number, throttle: number, rudder: RudderLaw,
              leadOut: number, private readonly steep: boolean,
              pitchTarget?: number) {
    super({ bankTarget: bank, carryTurn: true, vsTarget,
            speedTarget, rudder, throttle, pitchTarget,
            allowStall: steep });
    this.leadOut = leadOut;
    const speedMph = Math.round(speedTarget * 2.23694);
    this.goals = [
      steep
        ? GoalChecks.hold("hold the bank at 60° (steep descending turn)",
            (s) => Math.abs(s.bank) >= 0.85 * SYLLABUS.bankSteep
                   && Math.abs(s.bank) <= 1.15 * SYLLABUS.bankSteep)
        : GoalChecks.hold("hold the bank in the 20-30° band",
            (s) => Math.abs(s.bank) >= 0.9 * SYLLABUS.bankTurn
                   && Math.abs(s.bank) <= 1.3 * SYLLABUS.bankTurn),
      GoalChecks.hold("hold the descent through the turn",
        (s) => s.vsMps <= this.vsTarget * 0.5),
      GoalChecks.hold(
        steep ? "hold ~85 mph (85-100 mph band) through the steep descending turn"
              : "hold ~85 mph through the descending turn",
        (s) => steep
          ? s.airspeed >= 83.0 / 2.23694 && s.airspeed <= 103.0 / 2.23694
          : Math.abs(s.airspeed - 85.0 / 2.23694) <= 4.0),
    ];
  }

  override get label(): string {
    return "keep turn";
  }

  override get timeoutS(): number {
    return 60.0;
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(r.turned) >= SYLLABUS.turnAmount - this.leadOut;
  }
}

/** STALL ENTRY: idle, yoke straight (aileron strictly neutral), nose-up
 *  entry deep enough to really stall, decelerating to the C172 clean
 *  stall (~53 KCAS / 61 mph). Shown only. */
export class StallEntryElement extends FlightElement {
  readonly name: ElementName = "stall entry";
  readonly stamp = false;

  constructor() {
    super({ pitchTarget: 18.0 * Math.PI / 180.0,
            aileronOverride: 0.0, rudder: 0.0,
            throttle: SYLLABUS.idleThrottle, allowStall: true });
    this.goals = [
      GoalChecks.hold("hold wings level and neutral controls into the stall",
        (s) => Math.abs(s.bank) <= 0.25),
      GoalChecks.atPhaseEnd("decelerate to the clean stall (~61 mph)",
        (s) => s.airspeed <= SYLLABUS.stallEntryMps * 1.02
               && s.airspeed >= 0.85 * SYLLABUS.stallEntryMps),
    ];
  }

  override get label(): string {
    return "stall entry";
  }

  override get timeoutS(): number {
    return 20.0;
  }

  done(r: PhaseReadings): boolean {
    return r.airspeed <= SYLLABUS.stallEntryMps;
  }
}

/** WAIT: with no arguments, neutral controls at idle until the stalled
 *  nose drops through 0 deg. With an explicit alpha threshold/aft
 *  elevator, the spin-entry wait keeps holding into the break. Shown only. */
export class StallWaitElement extends FlightElement {
  readonly name: ElementName = "wait";
  readonly stamp = false;
  private readonly alphaThreshold: number | null;

  constructor(alphaThreshold?: number, aftElevator?: number) {
    const spinWait = alphaThreshold !== undefined || aftElevator !== undefined;
    super({
      vsTarget: spinWait && aftElevator === undefined ? 0.0 : undefined,
      elevatorOverride: spinWait ? (aftElevator ?? 0.0) : 0.0,
      aileronOverride: 0.0,
      rudder: 0.0,
      throttle: SYLLABUS.idleThrottle, allowStall: true,
    });
    this.alphaThreshold = spinWait ? (alphaThreshold ?? 0.30) : null;
    this.goals = spinWait
      ? [
        GoalChecks.hold("hold neutral controls into the spin entry",
          (s) => Math.abs(s.bank) <= 0.6),
        GoalChecks.atPhaseEnd("wait for the wing drop (high alpha / sink)",
          (s) => s.alpha >= 0.20 || s.vsMps < -1.0),
      ]
      : [
        GoalChecks.atPhaseEnd("let the nose drop with neutral controls",
          (s) => s.pitch <= 0.05),
      ];
  }

  override get label(): string {
    return "wait";
  }

  override get timeoutS(): number {
    return 15.0;
  }

  done(r: PhaseReadings): boolean {
    if (this.alphaThreshold !== null) {
      return r.alpha >= this.alphaThreshold || r.vsMps < -3.0;
    }
    return r.pitch <= 0.0;
  }
}

/** BREAK / NEUTRAL DIVE: neutral controls (aileron/elevator/rudder
 *  neutral, idle) while the nose drops and speed builds to 80 mph. */
export class StallBreakElement extends FlightElement {
  readonly name: ElementName = "break";
  readonly stamp = false;

  constructor() {
    super({ elevatorOverride: 0.0, aileronOverride: 0.0,
            rudder: 0.0,
            throttle: SYLLABUS.idleThrottle, allowStall: true });
    this.goals = [
      GoalChecks.hold("hold wings and yoke neutral through the stall break",
        (s) => Math.abs(s.bank) <= 0.35),
      GoalChecks.atPhaseEnd("let the nose drop with neutral controls",
        (s) => s.pitch <= 0.05),
      GoalChecks.atPhaseEnd("build speed to 80 mph with neutral controls",
        (s) => s.airspeed >= 0.97 * SYLLABUS.stallRecoveryMps),
    ];
  }

  override get label(): string {
    return "wait/break";
  }

  override get timeoutS(): number {
    return 20.0;
  }

  done(r: PhaseReadings): boolean {
    return r.pitch <= 0.0 && r.airspeed >= SYLLABUS.stallRecoveryMps;
  }
}

/** PUSH: the gentle recovery pull at idle until the nose reaches the 0 deg
 *  level attitude; only after this phase does full throttle apply. */
export class PushElement extends FlightElement {
  readonly name: ElementName = "push";
  readonly stamp = true;

  constructor(private readonly firm: boolean = false) {
    super({ pitchTarget: 0.0, gentlePitch: !firm, firmPitch: firm,
            bankTarget: 0.0, rudder: 0.0,
            throttle: SYLLABUS.idleThrottle, allowStall: true });
    this.goals = [
      GoalChecks.atPhaseEnd(
        firm ? "pull firmly to 0° level attitude"
          : "gently pull to 0° level attitude",
        (s) => Math.abs(s.pitch) <= (firm ? 0.08 : 0.05)),
    ];
  }

  override get timeoutS(): number {
    return 20.0;
  }

  done(r: PhaseReadings): boolean {
    const pitchTolerance = this.firm ? 0.05 : 0.02;
    const rateTolerance = this.firm ? 0.15 : 0.10;
    return Math.abs(r.pitch) <= pitchTolerance
      && Math.abs(r.rateQ) <= rateTolerance
      && Math.abs(r.bank) <= 0.35
      && r.alpha < SCHOOL_TABLES.criticalAoa(r.airspeed) * 0.85;
  }
}

/** DROP WING: the spin entry's stalled, dropping wing. Yoke opposite the
 *  spin (max right for left spin, max left for right spin), NO rudder.
 *  Shown only. */
export class DropWingElement extends FlightElement {
  readonly name: ElementName = "drop wing";
  readonly stamp = false;

  constructor(private readonly spinSign: number = -1.0) {
    // Yoke OPPOSITE the spin: a right yoke drops the left aileron,
    // raising the left wing panel's AoA past critical so the left wing
    // stalls and drops (left spin); a left yoke drops the right aileron.
    super({ aileronOverride: -spinSign * 0.13,
            elevatorOverride: 0.24, allowStall: true,
            rudder: 0.0, spinSign,
            throttle: SYLLABUS.idleThrottle });
    this.goals = [
      GoalChecks.atPhaseEnd("drop the wing into the spin",
        (s) => Math.abs(s.bank) >= 0.10 || Math.abs(s.rateR) >= 0.20),
      GoalChecks.atPhaseEnd("start the spin rotation",
        (s) => Math.abs(s.rateR) >= 0.20),
    ];
  }

  done(r: PhaseReadings): boolean {
    // spinSign −1 = left spin (rateR > 0 in right-handed FLU).
    return -this.spinSign * r.rateR >= 0.6 || r.ticks >= 400;
  }
}

/** SPIN: hold until the spin develops and rotates 180°. Shown only. */
export class SpinElement extends FlightElement {
  readonly name: ElementName = "spin";
  readonly stamp = false;

  constructor(private readonly spinSign: number = -1.0) {
    super({ aileronOverride: -spinSign * 0.13,
            elevatorOverride: 0.24, allowStall: true,
            rudder: 0.0, spinSign,
            throttle: SYLLABUS.idleThrottle });
    this.goals = [
      GoalChecks.hold("hold the developed spin rotation",
        (s) => Math.abs(s.rateR) >= 0.4),
      GoalChecks.atPhaseEnd("rotate 180° in the spin",
        (s) => Math.abs(s.turned) >= 0.70 * Math.PI),
    ];
  }

  override get timeoutS(): number {
    return 15.0;
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(r.turned) >= Math.PI || r.ticks >= 1200;
  }
}

/**
 * OPPOSITE RUDDER: full anti-spin rudder and HOLD it until the rotation
 * stops. Yoke MUST stay strictly neutral (aileron 0, elevator 0).
 */
export class OppositeRudderElement extends FlightElement {
  readonly name: ElementName = "opposite rudder";
  readonly stamp = true;

  constructor(spinSign: number = -1.0) {
    super({ elevatorOverride: 0.0, aileronOverride: 0.0,
            rudder: "antiSpin", spinSign, allowStall: true,
            throttle: SYLLABUS.idleThrottle });
  }

  readonly goals = [
    GoalChecks.atPhaseEnd(
      "opposite rudder until the rotation stops",
      (s) => Math.abs(s.rateR) <= GOAL_TOLERANCES.spinStopped),
    GoalChecks.atPhaseEnd("wings roll level as the rotation stops",
      (s) => Math.abs(s.bank) <= 0.7),
  ];

  override get timeoutS(): number {
    return 30.0;
  }

  done(r: PhaseReadings): boolean {
    return Math.abs(r.rateR) <= 0.1 && Math.abs(r.rateP) <= 0.25
      && Math.abs(r.bank) <= 0.6;
  }
}

/** DIVE: rotation stopped, nose going down — keep yoke and rudder neutral
 *  at idle while airspeed builds to 70-80 mph before gently pulling up. */
export class DiveElement extends FlightElement {
  readonly name: ElementName = "dive";
  readonly stamp = true;

  constructor() {
    super({ elevatorOverride: 0.0, bankTarget: 0.0,
            rudder: 0.0,
            throttle: SYLLABUS.idleThrottle, allowStall: true });
  }

  readonly goals = [
    GoalChecks.hold("let the nose drop at idle, wings rolling level",
      (s) => s.vsMps < -1.0),
    GoalChecks.atPhaseEnd("build speed to 70-80 mph",
      (s) => s.airspeed >= 0.95 * SYLLABUS.recoverySpeedMps),
  ];

  override get label(): string {
    return "dive";
  }

  done(r: PhaseReadings): boolean {
    return r.ticks >= DECISION_EVERY
      && r.airspeed >= SYLLABUS.recoverySpeedMps
      && Math.abs(r.bank) <= 0.35;
  }
}

/** FREE FLIGHT: the runway start with no element chain to complete —
 *  the pinned runway phase keeps the machine alive through takeoff,
 *  flight, and touchdown; the flight ends only on the ground at a full
 *  stop (SoloFlight's freeFlight end condition). */
export class FreeFlightElement extends FlightElement {
  readonly name: ElementName = "free flight";
  readonly stamp = false;
  override readonly pin = true;

  constructor() {
    super({ bankTarget: 0.0, vsTarget: 0.0, levelHold: true,
            speedTarget: SYLLABUS.cruiseSpeedMps,
            rudder: 0.0, throttle: SYLLABUS.cruiseThrottle });
  }

  override get rotates(): boolean {
    return true;
  }

  override get timeoutS(): number {
    return Infinity;
  }

  done(): boolean {
    return false;
  }
}

/** The synthetic Free Flight: Runway lesson (not part of the curriculum
 *  map): starts on the runway at rest with a pinned, never-finishing phase. */
export function makeFreeFlightLesson(gustSeed = 0): Lesson {
  return new Lesson("free_flight", DESIRE_LEVEL, [0.0, 0.0, 0.0],
    [new FreeFlightElement()],
    { startKind: "runway", goalId: GOAL_FREE_FLIGHT, gustSeed });
}

/** The synthetic Free Flight: 1500ft lesson: starts airborne at 1500 ft
 *  in trimmed cruise flight, then flies freely and lands to a stop. */
export function makeFreeFlight1500Lesson(gustSeed = 0): Lesson {
  return new Lesson("free_flight_1500", DESIRE_LEVEL, [0.0, 0.0, 0.0],
    [new FreeFlightElement()],
    {
      startKind: "cruise3000",
      startAltitudeM: SYLLABUS.climb1500M,
      startSpeedMps: SYLLABUS.cruiseSpeedMps,
      goalId: GOAL_FREE_FLIGHT,
      gustSeed,
    });
}

/**
 * The student repeats the maneuver alone: pure memory replay, the stick
 * spring active, scored 0-6 against the lesson's NAMED GOALS. Every
 * taught phase contributes its decision-tick weight (the demonstration's
 * own tick count in that phase), and each goal's judge earns a fraction
 * of it — so a skipped, blown, or never-reached phase costs exactly its
 * share of the grade.
 */
export class ExamFlight extends ClassroomFlight {
  protected commandsNow: Float64Array;
  readonly trace = new GoalTrace();
  private readonly spec: LessonGoalSpec;
  private readonly savedEpsilon: number;
  /**
   * The element the student has CHOSEN to execute right now — the
   * intentional "currently climb" of the two-level goal/element plan.
   * Starts at the maneuver's first element (the repeat is of the WHOLE
   * maneuver, from the same level-flight start the instructor had).
   */
  chosenIndex: number;
  /**
   * THE TENSOR NETWORK: the eight tensors as dispatcher nodes —
   * input message -> reward -> stun (logsig timer) -> queue; on the
   * timer's fire: noise -> Haar -> Gaussian -> threshold -> message
   * -> send. One network per flight, sharing the student's brain.
   */
  protected readonly network: TensorNetwork;
  /** The maneuver's TAUGHT elements, in chain order — the transition
   *  candidates (entries are shown but never taught). */
  protected readonly candidates: number[];
  /** The last decision the controls tensor chose, per channel — the
   *  panel's view of the student's inputs. */
  protected lastChoices: Int32Array | null = null;

  constructor(school: FlightSchool, lesson: Lesson, policy: ServoPolicy,
              protected readonly rng: NumpyPcg64, examCapSeconds?: number,
              learnEnabled: boolean = true) {
    // THE REPEAT: the whole maneuver, from the SAME start the instructor
    // had — the lesson's spawn (level flight at 80 mph, trim controls;
    // the runway for takeoff) and the same neutral commands.
    super(lesson, school, policy, examCapSeconds);
    this.savedEpsilon = policy.epsilon;
    policy.epsilon = REPEAT_EPSILON;   // fly what it remembers
    this.commandsNow = Float64Array.from(startCommandsFor(lesson.startKind));
    this.spec = learnEnabled
      ? school.goalSpec(lesson)
      : { goals: [], phaseIndices: [], nominal: [] };
    this.chosenIndex = this.cursor.index;
    this.candidates = lesson.phases.filter((phase) => phase.stamp)
      .map((phase) => phase.elementId);
    this.network = new TensorNetwork(policy,
      lesson.phases[this.chosenIndex].elementId, this.rng);
  }

  protected handCommands(): Float64Array {
    return this.commandsNow;
  }

  /** The student's inputs: the LAST decision per channel (push / ease /
   *  hold) with the decision window's beat — the commanded targets are
   *  the aircraft's own (Aircraft.commands). What the panel shows. */
  get handInputs(): HandInputs {
    return {
      choices: this.lastChoices,
      fresh: this.tick % DECISION_EVERY < DECISION_EVERY / 2,
    };
  }
  /** The element the student is executing now (for narration + grading). */
  get chosenElement(): FlightElement {
    return this.lesson.phases[Math.min(this.chosenIndex,
                                       this.lesson.phases.length - 1)];
  }

  /** THE UI's STATE VIEW — the AI state log's snapshot of this
   *  flight's tensor network. */
  stateView(): TensorStateView {
    return this.network.stateView();
  }

  /** The goal score this repeat earned, 0-6. A failed flight (waypoint
   *  timeout) never scores as a success. */
  get goalScore(): number {
    if (this.failed) {
      return 0.0;
    }
    let earned = 0.0;
    let nominal = 0.0;
    for (let i = 0; i < this.spec.goals.length; i++) {
      earned += this.spec.goals[i].judge(this.trace, this.spec.phaseIndices[i])
        * this.spec.nominal[i];
      nominal += this.spec.nominal[i];
    }
    return nominal === 0.0 ? 0.0 : QUALITY_CAP * earned / nominal;
  }

  /** Per-goal fractions for the report card, in curriculum order. */
  goalVerdicts(): Array<{ label: string; fraction: number }> {
    return this.spec.goals.map((goal, i) => ({
      label: goal.label,
      fraction: goal.judge(this.trace, this.spec.phaseIndices[i]),
    }));
  }

  release(): void {
    if (!this.ended) {
      this.ended = true;
    }
    // The epsilon ALWAYS goes back to what it was — a flight that
    // ended naturally (ended already true) restores it just the same
    // as one dropped mid-air.
    this.policy.epsilon = this.savedEpsilon;
  }

  step(): boolean {
    if (this.ended) {
      return false;
    }
    const dt = this.school.dt;
    if (this.tick % DECISION_EVERY === 0) {
      // THE PULSATING INTENTION. The panel pulses in every decision; the
      // tensors take turns firing — stunned by their signals, relaxing,
      // gossiping their states — so the system never runs a feedback
      // loop: it oscillates. Sense, intend, act.
      const sense = this.school.instruments.senseReading(this.body,
                                                        this.aircraft.surfacePositions,
                                                        this.lesson.targetBearing);
      // One decision window of the whole cascade: the sensors gossip
      // their situation codes onto the bus; the goal tensor (once its
      // refractory and its stun relax) fires the state transition; the
      // controls tensor (unless the intention change startled it)
      // fires the command.
      const decision = this.network.decide(this.lesson.goalId, sense,
                                            this.candidates, this.rng);
      // The intention, as a phase index (monotone forward — the
      // transition never regresses down the chain).
      if (decision.elementId !== this.chosenElement.elementId) {
        let index = this.chosenIndex;
        while (index < this.lesson.phases.length - 1
               && this.lesson.phases[index].elementId !== decision.elementId) {
          index += 1;
        }
        this.chosenIndex = index;
      }
      if (decision.acted) {
        this.commandsNow = this.policy.commandFrom(this.commandsNow,
                                                  decision.actions);
        this.lastChoices = decision.actions;
      }
      // Grade the chosen element's flying against its named goals.
      this.trace.record(this.chosenIndex,
                        this.cursor.readings(this.body));
    }
    const more = this.tickPhysics(this.commandsNow);
    this.commandsNow = springStickTowardNeutral(this.commandsNow, dt);
    if (!more) {
      this.release();
    }
    return more;
  }

}

/**
 * THE SHADOW FLIGHT — the instructor flies a TWIN aircraft of the same
 * lesson beside the student, hands on controls in parallel: every
 * decision tick the student's tensors are compared against the
 * instructor's (the classes the teacher would fire, the lever the
 * instructor commands, the element the instructor is in) and the
 * ERROR WAVE is taught upstream (network.teach — the sign-flipping
 * error neurons pumping their local, idiotic gradient into each
 * tensor's own cells). The student's own flying is graded exactly
 * the way the exam's is, so the flock's selection can rank it.
 *
 * The flight ends when the INSTRUCTOR completes the lesson (the
 * teaching data is gone), or the student's own flight ends — its
 * grade is the trace it earned.
 */
export class ShadowFlight extends ExamFlight {
  /** THE INSTRUCTOR'S TWIN — SHARED across the flock (one instructor
   *  flies once beside every student of the round; the flight only
   *  reads it). Owns its own when constructed without one. */
  private readonly twin: InstructorTwin;
  /** The classroom epoch the teach pulses fire at. */
  private readonly timeEpoch: number;
  /** The student's own recent decisions (WHAT FIRED each window) —
   *  the per-observation Hebbian credit's eligibility window. */
  private readonly recentTraces: FiredTrace[] = [];
  /** Optional whole-model brain (UnifiedManoeuvreBrain): when present
   *  it is the authority at the controls and learns from the twin. */
  private readonly patternBrain: PatternBrain | null;

  constructor(school: FlightSchool, lesson: Lesson, policy: ServoPolicy,
              rng: NumpyPcg64, timeEpoch: number,
              twin?: InstructorTwin, examCapSeconds?: number,
              patternBrain?: PatternBrain | null) {
    super(school, lesson, policy, rng, examCapSeconds);
    this.timeEpoch = timeEpoch;
    this.twin = twin ?? new InstructorTwin(lesson);
    this.patternBrain = patternBrain ?? null;
    this.patternBrain?.reset(startCommandsFor(lesson.startKind));
  }

  step(): boolean {
    if (this.ended) {
      return false;
    }
    const dt = this.school.dt;
    // The instructor's tick: the raw targets and the stampable actions
    // (computed pre-ease), then its own flight.
    const teaching = this.twin.observe();
    if (this.patternBrain !== null) {
      const controlsBefore = Float64Array.from(this.commandsNow);
      const prediction = this.patternBrain.predict(this.tick, this.aircraft,
        this.school.world, this.cursor, controlsBefore, dt);
      this.commandsNow = Float64Array.from(prediction.controls);
      this.chosenIndex = Math.min(this.cursor.index,
        this.lesson.phases.length - 1);
      if (this.tick % DECISION_EVERY === 0) {
        const rawTargets = this.twin.rawTargets;
        if (rawTargets !== null
            && this.patternBrain.learnFromInstructor !== undefined) {
          this.patternBrain.learnFromInstructor(this.tick, this.aircraft,
            this.school.world, this.cursor, rawTargets, dt);
        }
        this.trace.record(this.chosenIndex, this.cursor.readings(this.body));
      }
    } else if (this.tick % DECISION_EVERY === 0) {
      // The student's decision, exactly the exam's.
      const sense = this.school.instruments.senseReading(
        this.body, this.aircraft.surfacePositions,
        this.lesson.targetBearing);
      const decision = this.network.decide(this.lesson.goalId, sense,
                                            this.candidates, this.rng);
      if (decision.elementId !== this.chosenElement.elementId) {
        let index = this.chosenIndex;
        while (index < this.lesson.phases.length - 1
               && this.lesson.phases[index].elementId !== decision.elementId) {
          index += 1;
        }
        this.chosenIndex = index;
      }
      if (decision.acted) {
        this.commandsNow = this.policy.commandFrom(this.commandsNow,
                                                  decision.actions);
        this.lastChoices = decision.actions;
      }
      // THE TEACHING COMPARISON: the instructor's lever against the
      // student's, the teacher's classes against the student's fired
      // ones, the instructor's element against the student's — the
      // error wave's fuel, computed at the same decision tick. The
      // wave teaches the CORRECT cells (the backpropagation half);
      // its returned error size is the Hebbian half's per-observation
      // credit: the student's own WHAT-FIRED trace is promoted when
      // it matched the instructor and cancelled when it deviated.
      const error = this.network.teach(teaching.elementId,
        teaching.actions, this.timeEpoch);
      this.recentTraces.push(decision.trace);
      if (this.recentTraces.length > 10) {
        this.recentTraces.shift();
      }
      this.policy.reinforce(this.recentTraces,
        0.5 * (1.0 - 2.0 * error), this.timeEpoch);
      this.trace.record(this.chosenIndex, this.cursor.readings(this.body));
    }
    const instructorFlying = this.twin.step(this.school);
    const studentFlying = this.tickPhysics(this.commandsNow);
    this.commandsNow = springStickTowardNeutral(this.commandsNow, dt);
    if (!instructorFlying || !studentFlying) {
      this.release();
      return false;
    }
    return true;
  }
}

/**
 * THE SOLO FLIGHT — the classroom's ONE aircraft, with the controls
 * dropdown deciding whose hands are on its levers (the sticky per-
 * aircraft choice, switchable any tick):
 *
 *   ai            — the AI flies (the exam's own path);
 *   instructor    — the instructor's hand flies the AI's current
 *                   intent: the element the AI chose, continued to its
 *                   completion, then the AI's next intent (the
 *                   machine's cursor follows the AI's decisions —
 *                   adoptIntent jumps it forward);
 *   both-suggest  — the AI suggests (it still decides every window,
 *                   for its own learning and the state log), the
 *                   instructor's hand applies the correct controls,
 *                   and the error wave teaches the AI continuously;
 *   both-guarded  — the AI flies; the guardian watches; a dangerous
 *                   state takes the levers (suggest mode while the
 *                   instructor recovers the machine), a sustained safe
 *                   stretch hands them back.
 *
 * The instructor's TWIN aircraft flies invisibly beside in every mode:
 * the ideal-path reference (the delta column) and the error wave's
 * teaching source (exactly the shadow flight's proven pattern). The
 * network ALWAYS decides — the AI state log stays live whatever is
 * at the controls.
 */
/** Optional deltified policy adapter used by the classroom's AI line /
 *  controls. Implemented in the app layer (lesson pattern tracker). */
export interface PatternBrain {
  reset(initial?: ArrayLike<number>): void;
  predict(tick: number, aircraft: Aircraft, world: World,
          cursor: PhaseCursor, controlsBefore: ArrayLike<number>,
          dt: number): { controls: Float64Array; elementId: number };
  /** Optional instructor-driven learning using the same unified rules
   *  as offline training (Pair: Instructor / Pair: AI practice). */
  learnFromInstructor?(tick: number, aircraft: Aircraft, world: World,
                       cursor: PhaseCursor,
                       rawTargets: ArrayLike<number>, dt: number): void;
  /** The latest per-channel lever decisions for the direction grid:
   *  destination stop per channel, or ACTION_HOLD when already there. */
  readonly choices?: Int32Array | null;
}

export const FREE_FLIGHT_STOP_SPEED_MPS = 0.5;
export const FREE_FLIGHT_STOP_HOLD_TICKS = 50;
export const FREE_FLIGHT_TIME_CAP_S = 30 * 60;
export type FreeFlightState =
  | "runway-roll" | "rotate" | "climb-to-1000" | "air-time"
  | "land-on-runway" | "stopped" | "failed";
export type FreeFlightFailure =
  | "time-cap" | "out-of-bounds" | "crashed" | "sunk";
export { RUNWAY, isOnRunway };

export class SoloFlight extends ExamFlight {
  private readonly twin: InstructorTwin;
  private readonly timeEpoch: number;
  private patternBrain: PatternBrain | null;
  private studentBrain: PatternBrain | null;
  private secondSeatKind: "none" | "instructor" | "player" | "model"
    = "none";
  private basePicControlsValue: Float64Array;
  private lastPlayerCorrection = new Float64Array(4);
  private studentProposal: Float64Array | null = null;
  private patternControls: Float64Array | null = null;
  private patternPreviousControls: Float64Array;
  private readonly freeFlight: boolean;
  private stopTicks = 0;
  private landedStoppedState = false;
  private freeFlightStateValue: FreeFlightState = "runway-roll";
  private freeFlightElapsed = 0.0;
  private freeFlightCheckpoint = false;
  private freeFlightFailure: FreeFlightFailure | null = null;
  /** THE CONTROLLER at the machine's controls — the polymorphic socket
   *  (all mode logic lives in the AircraftController classes, never
   *  here). Swapped whole when the controls dropdown changes. */
  private controller: AircraftController;
  /** THE STUDENT'S BRAIN — the show's ONE encapsulated tensor AI,
   *  carried attempt to attempt (beginFlight resets its runtime, the
   *  memory persists). Also the suggestion engine and the state
   *  log's subject in every mode. */
  private readonly ai: AiPilot;
  /** The instructor's hand — the chain hand, re-seated by the
   *  controller swaps so the yoke never jumps. */
  private readonly instructor: InstructorPilot;
  /** Solo: Player's keyboard pilot, re-seated on a mode swap. */
  private readonly player = new PlayerPilot();
  /** Pair: Player's additive keyboard offsets on top of the AI. */
  private readonly playerOverlay = new PlayerOverlay();
  private mode: ControlMode;
  /** The student's exploration, saved for the attempt (a repeat flies
   *  what it remembers). */
  private readonly savedExploration: number;

  constructor(school: FlightSchool, lesson: Lesson, ai: AiPilot,
              rng: NumpyPcg64, timeEpoch: number, mode: ControlMode,
              twin?: InstructorTwin, patternBrain?: PatternBrain,
              examCapSeconds?: number, learnEnabled: boolean = true,
              freeFlight: boolean = false,
              studentBrain?: PatternBrain | null,
              secondSeatKind: "none" | "instructor" | "player" | "model"
                = studentBrain ? "model" : "none") {
    // THE ATTEMPT CAP — the show's safety: an attempt that never
    // completes (an AI stuck on the runway, a cursor that cannot
    // advance) ends after 2.2x the demonstration's length, graded
    // for whatever it earned. The endless classroom never hangs. The
    // inherited exam machinery (its own epsilon and network) is inert
    // here: the solo flight's brain is the AiPilot.
    super(school, lesson, new ServoPolicy(), rng,
          freeFlight ? undefined
            : examCapSeconds ?? school.demoSeconds(lesson) * 2.2 + 5.0,
          learnEnabled);
    this.freeFlight = freeFlight;
    if (freeFlight && lesson.startKind !== "runway") {
      this.freeFlightStateValue = "air-time";
      this.freeFlightCheckpoint = true;
    }
    this.timeEpoch = timeEpoch;
    this.mode = mode;
    this.twin = twin ?? new InstructorTwin(lesson);
    this.ai = ai;
    this.patternBrain = patternBrain ?? null;
    this.studentBrain = studentBrain ?? null;
    this.secondSeatKind = secondSeatKind;
    this.basePicControlsValue = Float64Array.from(
      startCommandsFor(lesson.startKind));
    this.patternPreviousControls = Float64Array.from(
      startCommandsFor(lesson.startKind));
    this.patternBrain?.reset(startCommandsFor(lesson.startKind));
    this.studentBrain?.reset(startCommandsFor(lesson.startKind));
    // A fresh attempt over the same memory: the runtime resets at the
    // maneuver's first element, and the repeat flies what it remembers.
    ai.beginFlight(lesson.phases[this.chosenIndex].elementId);
    this.savedExploration = ai.exploration;
    ai.setExploration(REPEAT_EPSILON);
    this.instructor = new InstructorPilot(
      startCommandsFor(lesson.startKind), false);
    this.controller = controllerFor(this.aircraft, mode, ai,
                                    this.instructor, undefined, this.player);
  }

  /** The controls dropdown: swap the whole controller — the machine,
   *  its cursor, and the brain keep running seamlessly through the
   *  swap. */
  set controlsMode(mode: ControlMode) {
    if (mode === this.mode) {
      return;
    }
    this.mode = mode;
    this.playerOverlay.reset();
    this.controller = controllerFor(this.aircraft, mode, this.ai,
      this.instructor,
      { commands: this.commandsNow, body: this.body }, this.player);
  }

  get controlsMode(): ControlMode {
    return this.mode;
  }

  /** Swap the PIC and/or learning-only whole-model brains live. */
  setBrains(patternBrain: PatternBrain | null,
            studentBrain: PatternBrain | null): void {
    this.setPicBrain(patternBrain);
    this.setSecondSeat(studentBrain === null ? "none" : "model", studentBrain);
  }

  setPicBrain(patternBrain: PatternBrain | null): void {
    this.patternBrain = patternBrain;
    this.patternBrain?.reset(this.basePicControlsValue);
  }

  setSecondSeat(kind: "none" | "instructor" | "player" | "model",
                studentBrain: PatternBrain | null): void {
    this.secondSeatKind = kind;
    this.studentBrain = kind === "model" ? studentBrain : null;
    this.studentBrain?.reset(this.basePicControlsValue);
    this.studentProposal = null;
    this.playerOverlay.reset();
    this.lastPlayerCorrection.fill(0);
  }

  get secondSeatIsPlayer(): boolean {
    return this.secondSeatKind === "player";
  }

  /** Base PIC commands before any Second Seat Player overlay. */
  get basePicControls(): Float64Array {
    return Float64Array.from(this.basePicControlsValue);
  }

  /** Latest bounded Second Seat Player correction offsets. */
  get playerCorrection(): Float64Array {
    return Float64Array.from(this.lastPlayerCorrection);
  }

  setStudentBrain(studentBrain: PatternBrain | null): void {
    this.setSecondSeat(studentBrain === null ? "none" : "model", studentBrain);
  }

  /** The PIC's base lever commands at this tick (the blue plot line). */
  get picControls(): Float64Array {
    return Float64Array.from(this.basePicControlsValue);
  }

  /** The learning-only Student's proposed levers (the orange plot line),
   *  or null when Student = None. Never sent to the aircraft. */
  get studentControls(): Float64Array | null {
    if (this.secondSeatKind === "instructor") {
      return Float64Array.from(this.twin.hand.commands);
    }
    if (this.secondSeatKind === "player") {
      // Final corrected controls (not a learned model proposal).
      return Float64Array.from(this.commandsNow);
    }
    if (this.secondSeatKind !== "model") {
      return null;
    }
    return this.studentProposal === null ? null
      : Float64Array.from(this.studentProposal);
  }

  get freeFlightMode(): boolean {
    return this.freeFlight;
  }

  get landedStopped(): boolean {
    return this.landedStoppedState;
  }

  get freeFlightLanded(): boolean {
    return this.landedStoppedState;
  }

  get freeFlightFailed(): boolean {
    return this.freeFlightFailure !== null;
  }

  get freeFlightFailureReason(): FreeFlightFailure | null {
    return this.freeFlightFailure;
  }

  get freeFlightState(): FreeFlightState {
    return this.freeFlightStateValue;
  }

  get freeFlightElapsedSeconds(): number {
    return this.freeFlightElapsed;
  }

  get freeFlightCheckpointReached(): boolean {
    return this.freeFlightCheckpoint;
  }

  /** The instructor's hand is physically on the levers right now. */
  get instructorHolds(): boolean {
    return this.controller.heldByInstructor;
  }

  /** The ideal-path reference beside the machine (the delta column). */
  get twinAircraft(): Aircraft {
    return this.twin.aircraft;
  }

  get twinFlying(): boolean {
    return this.twin.flying;
  }

  /** The instructor's eased ideal levers at this tick — the reference
   *  line of the 10 ms control trace (a copy: the hand stays sealed). */
  get instructorControls(): Float64Array {
    return Float64Array.from(this.twin.hand.commands);
  }

  /** The AI's own proposed levers at this tick — the student's line of
   *  the 10 ms control trace, whether or not its hands fly. */
  get aiControls(): Float64Array {
    if (this.mode === "player") {
      return Float64Array.from(this.commandsNow);
    }
    return this.patternControls !== null
      ? Float64Array.from(this.patternControls)
      : this.ai.commandedControls;
  }

  /** THE UI's STATE VIEW — the AI state log's snapshot of the
   *  student's tensor brain. */
  override stateView(): TensorStateView {
    return this.ai.stateView;
  }

  /** The attempt's epilogue hands the student's exploration back. */
  override release(): void {
    this.ai.setExploration(this.savedExploration);
    super.release();
  }

  /** The hand at the controls: the AI's decisions while it flies; the
   *  instructor eases (no discrete decisions) while it holds. */
  override get handInputs(): HandInputs {
    if (this.mode === "player") {
      const auxiliary = this.player.auxiliaryTargets;
      return { choices: null, fresh: false,
               playerDirections: this.player.directions,
               trim: this.player.trim,
               flapSelector: auxiliary.flapSelector,
               brakeLeft: auxiliary.brakeLeft,
               brakeRight: auxiliary.brakeRight };
    }
    if (this.secondSeatKind === "player") {
      const auxiliary = this.playerOverlay.auxiliaryTargets;
      return { choices: this.patternBrain?.choices ?? this.ai.choices,
               fresh: this.tick % DECISION_EVERY < DECISION_EVERY / 2,
               playerDirections: this.playerOverlay.directions,
               trim: this.playerOverlay.trim,
               flapSelector: auxiliary.flapSelector,
               brakeLeft: auxiliary.brakeLeft,
               brakeRight: auxiliary.brakeRight };
    }
    return this.controller.heldByInstructor
      ? { choices: null, fresh: false }
      : { choices: this.patternBrain?.choices ?? this.ai.choices,
          fresh: this.tick % DECISION_EVERY < DECISION_EVERY / 2 };
  }

  /** One tick: the controller produces the control inputs, the machine
   *  consumes them through its own input method, the twin flies
   *  beside. No mode branches — the controller IS the mode. */
  override step(): boolean {
    if (this.ended) {
      return false;
    }
    const dt = this.school.dt;
    const sighting: PilotSighting = {
      dt,
      tick: this.tick,
      body: this.body,
      groundM: this.school.world.terrainHeight(this.body.position.x,
                                               this.body.position.y),
      cursor: this.cursor,
      sense: this.school.instruments.senseReading(this.body,
        this.aircraft.surfacePositions, this.lesson.targetBearing),
      teaching: this.twin.observe(),
      epoch: this.timeEpoch,
      goalId: this.lesson.goalId,
      candidates: this.candidates,
    };
    const heldBefore = this.controller.heldByInstructor;
    const controlsBefore = Float64Array.from(this.commandsNow);
    const playerFlies = this.mode === "player";
    this.commandsNow = this.controller.step(sighting, this.commandsNow);
    if (this.patternBrain !== null && !playerFlies) {
      if (!this.controller.heldByInstructor) {
        // Match the instructor pattern's recurrent pitch-integral state.
        this.cursor.phaseTargets(this.body);
      }
      const prediction = this.patternBrain.predict(this.tick,
        this.aircraft, this.school.world, this.cursor,
        controlsBefore, dt);
      this.patternControls = Float64Array.from(prediction.controls);
      if (!this.controller.heldByInstructor) {
        this.commandsNow = Float64Array.from(prediction.controls);
        this.patternPreviousControls = Float64Array.from(
          prediction.controls);
      }
      if ((this.mode === "ai" || this.mode === "both-suggest"
          || this.mode === "both-guarded")
          && this.tick % DECISION_EVERY === 0
          && this.patternBrain.learnFromInstructor !== undefined) {
        const rawTargets = this.twin.rawTargets;
        if (rawTargets !== null) {
          this.patternBrain.learnFromInstructor(this.tick, this.aircraft,
            this.school.world, this.cursor, rawTargets, dt);
        }
      }
    }
    if (this.studentBrain !== null) {
      const proposal = this.studentBrain.predict(this.tick, this.aircraft,
        this.school.world, this.cursor, controlsBefore, dt);
      this.studentProposal = Float64Array.from(proposal.controls);
      // Second Seat Student i learns continuously from the PIC's actual
      // lever commands (PIC stays fully in control; AI never learns).
      if (this.tick % DECISION_EVERY === 0
          && this.studentBrain.learnFromInstructor !== undefined) {
        this.studentBrain.learnFromInstructor(this.tick, this.aircraft,
          this.school.world, this.cursor,
          Float64Array.from(this.commandsNow), dt);
      }
    }
    this.basePicControlsValue = Float64Array.from(this.commandsNow);
    this.lastPlayerCorrection.fill(0);
    if (this.secondSeatKind === "player" && this.mode !== "player") {
      this.commandsNow = this.playerOverlay.step(sighting, this.commandsNow);
      this.lastPlayerCorrection = this.playerOverlay.correction;
    }
    if (this.mode === "player") {
      this.auxiliaryTargets = this.player.auxiliaryTargets;
    } else if (this.secondSeatKind === "player") {
      this.auxiliaryTargets = this.playerOverlay.auxiliaryTargets;
    } else {
      this.auxiliaryTargets = undefined;
    }
    // The AI's claim drives the grading only — never the machine's
    // cursor (the instructor flies the TRUE element; the early-yoke
    // bug was exactly a speculative cursor adoption).
    const intent = this.ai.lastIntent;
    if (this.patternBrain !== null || playerFlies) {
      this.chosenIndex = Math.min(this.cursor.index,
        this.lesson.phases.length - 1);
      if (this.tick % DECISION_EVERY === 0) {
        this.trace.record(this.chosenIndex, this.cursor.readings(this.body));
      }
    } else if (intent !== null && this.tick % DECISION_EVERY === 0) {
      if (intent.elementId !== this.chosenElement.elementId) {
        let index = this.chosenIndex;
        while (index < this.lesson.phases.length - 1
               && this.lesson.phases[index].elementId !== intent.elementId) {
          index += 1;
        }
        this.chosenIndex = index;
      }
      this.trace.record(this.chosenIndex, this.cursor.readings(this.body));
    }
    if (this.freeFlight) {
      // FREE FLIGHT MISSION STATE MACHINE: runway roll -> rotate ->
      // climb to 1000 ft checkpoint -> air time -> runway landing ->
      // full stop (or failed: crash / out-of-bounds / 30 min cap).
      this.twin.step(this.school);
      const machineFlying = this.stepAircraft(this.aircraft, this.cursor,
        this.commandsNow, this.auxiliaryTargets);
      this.tick += 1;
      if (!(this.patternBrain !== null && !this.controller.heldByInstructor)) {
        this.commandsNow = this.controller.relax(this.commandsNow, dt);
      }
      const outcome = this.advanceFreeFlight(dt);
      if (outcome !== "flying") {
        this.release();
        return false;
      }
      if (!machineFlying) {
        this.release();
        return false;
      }
      return true;
    }
    const twinFlying = this.twin.step(this.school);
    const machineFlying = this.tickPhysics(this.commandsNow);
    if (!(this.patternBrain !== null && !this.controller.heldByInstructor)) {
      this.commandsNow = this.controller.relax(this.commandsNow, dt);
    }
    if (!machineFlying || !twinFlying) {
      this.release();
      return false;
    }
    return true;
  }

  /** One tick of the Free Flight mission state machine. Returns
   *  "flying" while alive, or "landed"/"failed" when the mission ends. */
  private advanceFreeFlight(dt: number): "flying" | "landed" | "failed" {
    this.freeFlightElapsed += dt;
    const body = this.body;
    const onGround = body.onGround;
    const airborne = !onGround;
    const horizontal = Math.hypot(body.velocity.x, body.velocity.y);
    if (body.sunk) {
      return this.failFreeFlight("sunk");
    }
    if (body.crashed) {
      return this.failFreeFlight("crashed");
    }
    if (!this.school.world.isInsideBounds(body.position)) {
      return this.failFreeFlight("out-of-bounds");
    }
    if (this.freeFlightElapsed >= FREE_FLIGHT_TIME_CAP_S) {
      return this.failFreeFlight("time-cap");
    }
    switch (this.freeFlightStateValue) {
      case "runway-roll":
        if (airborne) {
          this.freeFlightStateValue = "climb-to-1000";
        } else if (this.aircraft.asi >= SYLLABUS.rotateMps) {
          this.freeFlightStateValue = "rotate";
        }
        break;
      case "rotate":
        if (airborne) {
          this.freeFlightStateValue = "climb-to-1000";
        }
        break;
      case "climb-to-1000":
        if (airborne && body.position.z >= SYLLABUS.climbToM) {
          this.freeFlightCheckpoint = true;
          this.freeFlightStateValue = "air-time";
        } else if (!airborne) {
          // Landing before the 1000 ft checkpoint is not a completed
          // mission; allow a retry from the ground.
          this.freeFlightStateValue = this.aircraft.asi >= SYLLABUS.rotateMps
            ? "rotate" : "runway-roll";
        }
        break;
      case "air-time":
        if (!airborne) {
          this.freeFlightStateValue = "land-on-runway";
          this.stopTicks = 0;
        }
        break;
      case "land-on-runway":
        if (airborne) {
          this.freeFlightStateValue = "air-time";
          this.stopTicks = 0;
        } else if (horizontal <= FREE_FLIGHT_STOP_SPEED_MPS) {
          this.stopTicks += 1;
        } else {
          this.stopTicks = 0;
        }
        if (this.stopTicks >= FREE_FLIGHT_STOP_HOLD_TICKS) {
          // Crash state is the physics damage model's decision (checked
          // above); a stopped aircraft simply latches landed on its actual
          // contact state without teleporting momentum to zero.
          if (!body.onGround || body.crashed) {
            return body.crashed ? this.failFreeFlight("crashed") : "flying";
          }
          this.freeFlightStateValue = "stopped";
          this.landedStoppedState = true;
          return "landed";
        }
        break;
      case "stopped":
        return "landed";
      case "failed":
        return "failed";
    }
    if (this.freeFlightStateValue !== "land-on-runway"
        && airborne && body.position.z >= SYLLABUS.climbToM) {
      this.freeFlightCheckpoint = true;
      this.freeFlightStateValue = "air-time";
    }
    return "flying";
  }

  private failFreeFlight(reason: FreeFlightFailure):
    "flying" | "landed" | "failed" {
    this.freeFlightStateValue = "failed";
    this.freeFlightFailure = reason;
    return "failed";
  }
}

export interface LessonGoalSpec {
  readonly goals: readonly ManeuverGoal[];
  /** The phase each goal grades (the judge receives it). */
  readonly phaseIndices: readonly number[];
  /** The demonstration's decision-tick count in that phase — the weight. */
  readonly nominal: readonly number[];
}

export interface TeachReport {
  counts: Map<string, number>;
  rounds: number;
  failed: string[];
  graduate: ServoPolicy;
}

/**
 * Runs the curriculum against a student's servo tensor: demonstrations,
 * first exams, then corrective drill rounds until graduation (or the cap).
 * All flights are handed out one at a time so the browser can run the
 * classroom live (SchoolSession); teach() is the headless fast path.
 */
export class FlightSchool {
  readonly instruments: FlightInstruments;
  readonly world: World;
  readonly imprintAmount = 1.0;
  readonly dt = SCHOOL_DT;
  /** Base gust seed for this classroom; each lesson derives its own. */
  readonly gustSeed: number;
  graduate: ServoPolicy | null = null;
  readonly lessons = new Map<string, Lesson>();
  /** Browser runtimes default to the non-blocking fallback: lesson
   *  preparation never runs a synchronous DemoFlight dry-run on the UI
   *  thread when precomputed instructor metadata is missing. Node tools
   *  and tests keep the synchronous dry-run unless they opt out. */
  readonly synchronousDryRun: boolean;
  private readonly prepared = new Map<string, {
    phaseTicks: number[];
    fallback: boolean;
  }>();
  private readonly goalSpecs = new Map<string, LessonGoalSpec>();

  constructor(instruments: FlightInstruments, world?: World,
              options: {
                readonly gustSeed?: number;
                readonly instructorData?: InstructorDataFile | null;
                readonly instructorPath?: string;
                readonly halfExtent?: number;
                readonly collision?: CollisionWorld;
                readonly synchronousDryRun?: boolean;
              } = {}) {
    this.instruments = instruments;
    this.world = world ?? new World({
      halfExtent: options.halfExtent ?? 800.0,
      collision: options.collision,
    });
    this.gustSeed = options.gustSeed ?? 0;
    const hasBrowserWindow =
      (globalThis as { window?: unknown }).window !== undefined;
    this.synchronousDryRun = options.synchronousDryRun ?? !hasBrowserWindow;
    this.defineCurriculum();
    for (const [name, lesson] of this.lessons) {
      lesson.gustSeed = deriveGustSeed(this.gustSeed, name);
    }
    const instructorData = options.instructorData !== undefined
      ? options.instructorData
      : options.instructorPath !== undefined
        ? loadInstructorDataFromFile(options.instructorPath)
        : getInstructorData();
    if (instructorData !== null) {
      this.loadInstructorData(instructorData);
    }
  }

  /** Seed cached per-lesson `phaseTicks` from precomputed instructor data. */
  loadInstructorData(data: InstructorDataFile): void {
    for (const [name, record] of Object.entries(data.lessons)) {
      const lesson = this.lessons.get(name);
      if (lesson !== undefined && record.phaseTicks.length === lesson.phases.length) {
        this.prepared.set(name, {
          phaseTicks: [...record.phaseTicks], fallback: false,
        });
      }
    }
  }

  private defineCurriculum(): void {
    const S = SYLLABUS;
    const lessons: [string, number, readonly number[], FlightElement[],
                   { startKind: Lesson["startKind"],
                     startAltitudeM?: number,
                     startSpeedMps?: number,
                     goalId?: number,
                     targetBearing?: number | null }][] = [];

    // Goal ids on the intention tensor's goal axis: follow-instructor (0)
    // and free flight (1) are reserved; the curriculum takes 2 upward.
    let goalId = 2;
    const nextGoalId = (): number => goalId++;

    // --- TAKEOFF: roll on the ground to 62 mph, rotate and hold the pull
    // through ground effect to 100 ft, climb at 15° to 1000 ft, level off
    // smoothly there. The student is taught the elements roll -> rotate
    // -> climb -> level off, and chooses each from memory. ---------------
    lessons.push(["takeoff", DESIRE_CLIMB, [0.1, 0.0, 1.0], [
      new RunwayRollElement(),
      new RotateElement(),
      new ClimbElement(S.climbToM, { altitudeName: "1000 ft" }),
      new LevelOffElement(S.climbToM, "1000 ft"),
    ], { startKind: "runway", goalId: nextGoalId() }]);

    // --- LEVEL CRUISE: the 80-90 mph / 2300 RPM hands-off lesson. -------
    lessons.push(["level_cruise", DESIRE_LEVEL, [0.0, 0.0, 0.0], [
      new CruiseElement(),
    ], { startKind: "cruise1000", goalId: nextGoalId() }]);

    // --- CLIMB 1000 -> 1500 FT: from a 1000 ft start, the held 15° climb
    // at full power up to 1500 ft, then the smooth level-off. ----------
    lessons.push(["climb_to_5000", DESIRE_CLIMB, [0.0, 0.0, 1.0], [
      new ClimbElement(S.climb1500M, { altitudeName: "1500 ft" }),
      new LevelOffElement(S.climb1500M, "1500 ft"),
    ], { startKind: "cruise3000", startAltitudeM: S.climbToM,
         goalId: nextGoalId() }]);

    // --- DESCEND 1500 -> 1000 FT: from a 1500 ft start, nose below the
    // horizon at the descent attitude, speed on the power, down to
    // 1000 ft, level off there. -----------------------------------------
    lessons.push(["descend_to_1000", DESIRE_DESCEND, [0.0, 0.0, -1.0], [
      new DescendElement(S.climbToM, "1000 ft"),
      new LevelOffElement(S.climbToM, "1000 ft"),
    ], { startKind: "cruise3000", startAltitudeM: S.climb1500M,
         goalId: nextGoalId() }]);

    // --- TURNS: 180° at 25° bank, nose held on the horizon. The roll-out
    // is a HEADING HOLD that lands on entry heading ± 180°. The student
    // repeats the WHOLE maneuver from the same level-flight start as the
    // instructor. The HSI target is the 180°-off bearing. ---------------
    const turnElements = (bank: number): FlightElement[] => [
      new RollInElement(bank, S.cruiseSpeedMps, S.cruiseThrottle, 0.0),
      new TurnElement(bank, S.cruiseSpeedMps, S.cruiseThrottle, 0.0,
                      S.turnLeadOut, false),
      new RollOutElement(),
    ];
    lessons.push(["turn_left_180", DESIRE_LEFT, [0.0, -S.bankTurn, 0.0],
                  turnElements(-S.bankTurn),
                  { startKind: "cruise1000",
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["turn_right_180", DESIRE_RIGHT, [0.0, S.bankTurn, 0.0],
                  turnElements(S.bankTurn),
                  { startKind: "cruise1000",
                    goalId: nextGoalId(), targetBearing: Math.PI }]);

    // --- HEAD TO: the absolute-heading skill. The classroom demonstrates
    // it onto heading 090°; the unified network stores the target heading
    // as the `waypoint_bearing` parameter so plans can request any
    // absolute heading and keep the skill engaged until it is captured.
    lessons.push(["head_to", DESIRE_LEVEL, [0.0, 0.0, 0.0], [
      new HeadToElement(Math.PI / 2, { capture: false }),
      new HeadToElement(Math.PI / 2, { capture: true }),
      new SettleElement(),
    ], { startKind: "cruise1000",
         goalId: nextGoalId(), targetBearing: Math.PI / 2 }]);

    // --- CLIMBING TURNS: 180° at 25° bank WHILE CLIMBING at full power —
    // the vertical speed held on the elevator, the speed on the power.
    // Descending turns: the same 180° at 25° bank while DESCENDING at
    // reduced power, nose below the horizon the whole way round. -----
    const climbingTurnElements = (bank: number): FlightElement[] => [
      new RollInElement(bank, S.climbSpeedMps, 1.0, 0.0, 0.0, S.pitchClimb),
      new ClimbingTurnElement(bank, 4.0, S.climbSpeedMps, 1.0, 0.0,
                              S.turnLeadOut, false, S.pitchClimb),
      new RollOutElement(),
    ];
    const descendingTurnElements = (bank: number): FlightElement[] => [
      new RollInElement(bank, S.cruiseSpeedMps, S.descendThrottle, 0.0, 0.0,
                        S.pitchDescend),
      new DescendingTurnElement(bank, -4.0, S.cruiseSpeedMps, S.descendThrottle,
                                0.0, S.turnLeadOut, false, S.pitchDescend),
      new RollOutElement(),
    ];
    lessons.push(["climbing_turn_left_180", DESIRE_CLIMB,
                  [0.0, -S.bankTurn, 1.0],
                  climbingTurnElements(-S.bankTurn),
                  { startKind: "cruise1000",
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["climbing_turn_right_180", DESIRE_CLIMB,
                  [0.0, S.bankTurn, 1.0],
                  climbingTurnElements(S.bankTurn),
                  { startKind: "cruise1000",
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["descending_turn_left_180", DESIRE_DESCEND,
                  [0.0, -S.bankTurn, -1.0],
                  descendingTurnElements(-S.bankTurn),
                  { startKind: "cruise3000",
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["descending_turn_right_180", DESIRE_DESCEND,
                  [0.0, S.bankTurn, -1.0],
                  descendingTurnElements(S.bankTurn),
                  { startKind: "cruise3000",
                    goalId: nextGoalId(), targetBearing: Math.PI }]);

    // --- STEEP TURNS: 180° at 60° bank with top rudder. A 2 g level turn
    // needs ENERGY: enter at cruise, full throttle, speed rides up to the
    // steep-turn band (~107 mph). The student repeats the WHOLE maneuver
    // from the same level-flight start as the instructor. --------------
    const steepElements = (bank: number): FlightElement[] => [
      new RollInElement(bank, S.steepSpeedMps, 1.0, "top"),
      new TurnElement(bank, S.steepSpeedMps, 1.0, "top",
                      S.steepLeadOut, true),
      new RollOutElement(),
    ];
    lessons.push(["steep_turn_left_180", DESIRE_LEFT, [0.0, -S.bankSteep, 0.0],
                  steepElements(-S.bankSteep),
                  { startKind: "cruise1000", startSpeedMps: S.steepSpeedMps,
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["steep_turn_right_180", DESIRE_RIGHT, [0.0, S.bankSteep, 0.0],
                  steepElements(S.bankSteep),
                  { startKind: "cruise1000", startSpeedMps: S.steepSpeedMps,
                    goalId: nextGoalId(), targetBearing: Math.PI }]);

    // --- STEEP CLIMBING / DESCENDING TURNS: the same 180° at 60° bank
    // with top rudder, but while CLIMBING at full power (what the
    // machine can give at 2 g) or DESCENDING at idle — power at the
    // stop either way, the vertical speed on the elevator. ---------
    const steepClimbingTurnElements = (bank: number): FlightElement[] => [
      new RollInElement(bank, S.steepClimbSpeedMps, 1.0, "top",
                        S.steepClimbVsMps),
      new ClimbingTurnElement(bank, S.steepClimbVsMps, S.steepClimbSpeedMps,
                              1.0, "top", S.steepLeadOut, true),
      new RollOutElement(),
    ];
    const steepDescendingTurnElements = (bank: number): FlightElement[] => [
      new RollInElement(bank, S.steepSpeedMps, S.idleThrottle, "top", -6.0),
      new DescendingTurnElement(bank, -6.0, S.steepSpeedMps, S.idleThrottle,
                                "top", S.steepLeadOut, true),
      new RollOutElement(),
    ];
    lessons.push(["steep_climbing_turn_left_180", DESIRE_CLIMB,
                  [0.0, -S.bankSteep, 1.0],
                  steepClimbingTurnElements(-S.bankSteep),
                  { startKind: "cruise1000",
                    startSpeedMps: S.steepClimbSpeedMps,
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["steep_climbing_turn_right_180", DESIRE_CLIMB,
                  [0.0, S.bankSteep, 1.0],
                  steepClimbingTurnElements(S.bankSteep),
                  { startKind: "cruise1000",
                    startSpeedMps: S.steepClimbSpeedMps,
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["steep_descending_turn_left_180", DESIRE_DESCEND,
                  [0.0, -S.bankSteep, -1.0],
                  steepDescendingTurnElements(-S.bankSteep),
                  { startKind: "cruise3000", startSpeedMps: S.steepSpeedMps,
                    goalId: nextGoalId(), targetBearing: Math.PI }]);
    lessons.push(["steep_descending_turn_right_180", DESIRE_DESCEND,
                  [0.0, S.bankSteep, -1.0],
                  steepDescendingTurnElements(S.bankSteep),
                  { startKind: "cruise3000", startSpeedMps: S.steepSpeedMps,
                    goalId: nextGoalId(), targetBearing: Math.PI }]);

    // --- STALL RECOVERY: from the standard 3000 ft / 80 mph start, the
    // instructor stalls it and recovers slowly: glide down to 70 mph,
    // then gently nose up at 10° and level off at 3000 ft. The student
    // repeats the WHOLE maneuver from the same start. The ENTRY is
    // never taught.
    lessons.push(["stall_recovery", DESIRE_RECOVER, [0.0, 0.0, 1.0], [
      new StallEntryElement(),
      new StallBreakElement(),
      new PushElement(),
      new ClimbElement(S.stallAltM,
        { pitchTarget: S.recoveryPitch, gentle: true,
          altitudeName: "3000 ft" }),
      new LevelOffElement(S.stallAltM, "3000 ft"),
    ], { startKind: "cruise3000",
         goalId: nextGoalId() }]);

    // --- SPIN RECOVERY, LEFT: from the standard 3000 ft / 80 mph start, the
    // instructor spins it (LEFT) and recovers: opposite rudder to the
    // stop, gentle glide at 70 mph, gentle climb at 10° (never more),
    // back to 3000 ft level. The student repeats the WHOLE maneuver from
    // the same start. The ENTRY is never taught. The spin is LEFT. ------
    lessons.push(["spin_recovery_left", DESIRE_RECOVER, [0.0, 0.0, 1.0], [
      new StallEntryElement(),
      new StallWaitElement(0.32, 0.24),
      new DropWingElement(-1.0),
      new SpinElement(-1.0),
      new OppositeRudderElement(-1.0),
      new DiveElement(),
      new PushElement(true),
      new ClimbElement(S.stallAltM,
        { pitchTarget: S.recoveryPitch, gentle: true,
          altitudeName: "3000 ft" }),
      new LevelOffElement(S.stallAltM, "3000 ft"),
    ], { startKind: "cruise3000",
         goalId: nextGoalId() }]);

    // --- SPIN RECOVERY, RIGHT: the same recovery from a RIGHT spin —
    // the wing drops right, the rotation is clockwise, and the rudder
    // that stops it is the LEFT pedal. From the standard 3000 ft start;
    // the student repeats the WHOLE maneuver from the same start; the
    // ENTRY is never taught. ------------------------------------------
    lessons.push(["spin_recovery_right", DESIRE_RECOVER, [0.0, 0.0, 1.0], [
      new StallEntryElement(),
      new StallWaitElement(0.32, 0.24),
      new DropWingElement(1.0),
      new SpinElement(1.0),
      new OppositeRudderElement(1.0),
      new DiveElement(),
      new PushElement(true),
      new ClimbElement(S.stallAltM,
        { pitchTarget: S.recoveryPitch, gentle: true,
          altitudeName: "3000 ft" }),
      new LevelOffElement(S.stallAltM, "3000 ft"),
    ], { startKind: "cruise3000",
         goalId: nextGoalId() }]);

    // --- THE COMPREHENSIVE FLIGHT (the last lesson): one continuous
    // chain, flown start to finish without a break — takeoff from the
    // runway, the climb to 3000 ft, a left then a right 180° turn, a
    // left then a right steep turn, a stall recovery, a LEFT spin
    // recovery, and a RIGHT spin recovery. Every element is one already
    // taught in its own lesson; the higher-level goal is flying the
    // WHOLE flight in sequence. Everything after the climb happens at
    // 3000 ft. ---------------------------------------------------------
    const spinRecoveryLeg = (spinSign: number): FlightElement[] => [
      new StallEntryElement(),
      new StallWaitElement(0.32, 0.24),
      new DropWingElement(spinSign),
      new SpinElement(spinSign),
      new OppositeRudderElement(spinSign),
      new DiveElement(),
      new PushElement(true),
      new ClimbElement(S.stallAltM,
        { pitchTarget: S.recoveryPitch, gentle: true,
          altitudeName: "3000 ft" }),
      new LevelOffElement(S.stallAltM, "3000 ft"),
    ];
    lessons.push(["comprehensive", DESIRE_CLIMB, [0.1, 0.0, 1.0], [
      new RunwayRollElement(),
      new RotateElement(),
      new ClimbElement(S.stallAltM, { altitudeName: "3000 ft" }),
      new LevelOffElement(S.stallAltM, "3000 ft"),
      ...turnElements(-S.bankTurn),
      ...turnElements(S.bankTurn),
      ...steepElements(-S.bankSteep),
      ...steepElements(S.bankSteep),
      new StallEntryElement(),
      new StallBreakElement(),
      new PushElement(),
      new ClimbElement(S.stallAltM,
        { pitchTarget: S.recoveryPitch, gentle: true,
          altitudeName: "3000 ft" }),
      new LevelOffElement(S.stallAltM, "3000 ft"),
      ...spinRecoveryLeg(-1.0),   // the LEFT spin recovery
      ...spinRecoveryLeg(1.0),    // the RIGHT spin recovery
    ], { startKind: "runway",
         goalId: nextGoalId() }]);

    for (const [name, desire, targets, phases, options] of lessons) {
      this.lessons.set(name, new Lesson(name, desire, targets, phases, options));
    }
  }

  /** Physics crash or water sinking ends a classroom flight; a safe
   *  wheels-on-ground roll does not. */
  grounded(body: RigidBody): boolean {
    return body.crashed || body.sunk;
  }

  /**
   * One instructor demonstration tick: the element's control law produces
   * the raw deflection targets (always returned to fly); the
   * anti-poisoning gates decide what is stamped. Element-aware: entry
   * elements never stamp (the stall/spin entry must never be taught).
   *
   * This is the INSTRUCTION FLIGHT, governed by the higher-level goal
   * "listen to the instructor and do what they ask": the instructor chose
   * the element and the actions; the student records what it watches —
   * filed under the maneuver's goal and the element being flown, at the
   * sense reading the panel shows, so the solo repeat finds it.
   *
   * The stamp law mirrors how a real student learns from the instructor's
   * hands:
   * - A control the instructor is MOVING stamps the LEVEL the lever is
   *   passing through — so the student, whose own hand crosses the same
   *   levels at the same speed, can chase it.
   * - A control the instructor is HOLDING AWAY from the cruise trim
   *   stamps the held level: the student's stick springs toward trim,
   *   so "hold" only means hold when the hand re-commands the level. A
   *   parked climb pull or a held spin correction is taught as the
   *   level the lever is parked at.
   * - Only a genuinely hands-off reading (everything at trim) stamps the
   *   hold-all reflex.
   */
  demoTick(policy: ServoPolicy, lesson: Lesson, cursor: PhaseCursor,
           body: RigidBody, positions: ArrayLike<number>,
           rawTargets: Float64Array,
           options: DemoTickOptions): DemoTickResult {
    const element = cursor.current;
    const raw = rawTargets;
    if (!element.stamp) {
      return { stamped: false };
    }
    const sense = this.instruments.senseReading(body, positions,
                                               lesson.targetBearing);
    let actions = FlightSchool.movingLevels(raw, positions);
    if (!actions.some((a) => a !== ACTION_HOLD)) {
      actions = FlightSchool.heldLevels(positions);
    }
    const situation = policy.imprint(lesson.goalId, element.elementId, sense,
                                     actions, options.context,
                                     this.imprintAmount,
                                     options.timeEpoch ?? 0);
    // The goal tensor's state transition: what the plan advanced FROM,
    // under the situation it advanced from (the previous decision).
    if (options.prevDecision !== undefined
        && options.prevDecision !== null
        && options.prevDecision.elementId !== element.elementId) {
      policy.stampTransition(lesson.goalId, options.prevDecision.elementId,
                             options.prevDecision.situation, lesson.goalId,
                             element.elementId, this.imprintAmount,
                             options.timeEpoch ?? 0);
    }
    return { stamped: true, situation };
  }

  /** What the instructor's resting hands teach: the HELD STOP of every
   *  lever parked at a stop away from its trim's stop — the student's
   *  own stick springs toward trim, so "hold" only means hold when the
   *  hand re-commands the stop (a turn's back-pressure, a held spin
   *  correction). A lever resting AT its trim's stop teaches nothing:
   *  hands-off is the spring's own job. */
  static heldLevels(positions: ArrayLike<number>): Int32Array {
    const actions = new Int32Array(4).fill(ACTION_HOLD);
    let holding = false;
    for (let surface = 0; surface < 4; surface++) {
      const parkedLevel = levelOf(surface, positions[surface]);
      const trimLevel = levelOf(surface, TRIM_COMMAND[surface]);
      if (parkedLevel !== trimLevel) {
        actions[surface] = parkedLevel;
        holding = true;
      }
    }
    if (!holding) {
      return new Int32Array(4).fill(ACTION_HOLD);   // hold-all
    }
    return actions;
  }

  /** Instructor deflections -> the lever stops the hand is driving
   *  TOWARD, in the command vocabulary itself: a lever is MOVING while
   *  its destination reads at a different stop than the lever does —
   *  the stamp is the DESTINATION stop (at motion onset the lever is
   *  still back at the trim, and stamping "stay here" would teach the
   *  student to park). The student drives toward the same stop at the
   *  same hand speed and crosses the same panels on the way. */
  static movingLevels(targets: Float64Array,
                              positions: ArrayLike<number>): Int32Array {
    const actions = new Int32Array(4).fill(ACTION_HOLD);
    for (let surface = 0; surface < 4; surface++) {
      const destination = levelOf(surface, targets[surface]);
      if (destination !== levelOf(surface, positions[surface])) {
        actions[surface] = destination;
      }
    }
    return actions;
  }

  /**
   * One demonstration pass per lesson, cached: the per-phase decision-tick
   * counts (the goal weights) and, when the student's repeat starts inside
   * the maneuver, the handoff state at that phase boundary.
   */
  private prepareLesson(lesson: Lesson): {
    phaseTicks: number[];
    fallback: boolean;
  } {
    const cached = this.prepared.get(lesson.name);
    if (cached !== undefined) {
      return cached;
    }
    if (!this.synchronousDryRun) {
      const fallback = {
        phaseTicks: lesson.phases.map(() => 1),
        fallback: true,
      };
      this.prepared.set(lesson.name, fallback);
      return fallback;
    }
    const flight = new DemoFlight(this, lesson, new ServoPolicy());
    const phaseTicks = lesson.phases.map(() => 0);
    const idleLimitTicks = Math.round(INSTRUCTOR_IDLE_LIMIT_S / this.dt);
    let prevCommands: Float64Array | null = null;
    let idleTicks = 0;
    let ticks = 0;
    while (ticks < DEMO_MAX_TICKS && idleTicks < idleLimitTicks && flight.step()) {
      ticks += 1;
      const cmds = flight.hand.commands;
      if (hasInstructorMoved(prevCommands, cmds)) {
        prevCommands = Float64Array.from(cmds);
        idleTicks = 0;
      } else {
        idleTicks += 1;
      }
      if (flight.tick % DECISION_EVERY === 0) {
        const index = Math.min(flight.cursor.index, lesson.phases.length - 1);
        phaseTicks[index] += 1;
      }
    }
    const result = { phaseTicks, fallback: false };
    this.prepared.set(lesson.name, result);
    return result;
  }

  /** The demonstration's length in seconds — the basis of the headless
   *  exam caps (a repeat gets a fair multiple of the demo's own time). */
  demoSeconds(lesson: Lesson): number {
    const prepared = this.prepareLesson(lesson);
    if (prepared.fallback) {
      // Emergency cap for a missing-metadata browser session: generous
      // enough for the maneuver, never a synchronous dry-run.
      return Math.max(30.0, lesson.phases.length * 8.0);
    }
    const decisions = prepared.phaseTicks.reduce((sum, n) => sum + n, 0);
    return decisions * DECISION_EVERY * this.dt;
  }

  /** The lesson's known goals with their phase weights, in curriculum order. */
  goalSpec(lesson: Lesson): LessonGoalSpec {
    const cached = this.goalSpecs.get(lesson.name);
    if (cached !== undefined) {
      return cached;
    }
    const { phaseTicks } = this.prepareLesson(lesson);
    const goals: ManeuverGoal[] = [];
    const phaseIndices: number[] = [];
    const nominal: number[] = [];
    for (let i = 0; i < lesson.phases.length; i++) {
      const phase = lesson.phases[i];
      if (phase.goals === undefined) {
        continue;
      }
      const weight = Math.max(phaseTicks[i], 1);
      for (const goal of phase.goals) {
        goals.push(goal);
        phaseIndices.push(i);
        nominal.push(weight);
      }
    }
    const spec: LessonGoalSpec = { goals, phaseIndices, nominal };
    this.goalSpecs.set(lesson.name, spec);
    return spec;
  }

  /** How well the student repeats the maneuver, graded 0-6 on the goals. */
  studentQuality(policy: ServoPolicy, lesson: Lesson): number {
    const exam = new ExamFlight(this, lesson, policy,
                                new NumpyPcg64(RNG0_STATE, RNG0_INC));
    for (let tick = 0;
         tick < MAX_HEADLESS_FLIGHT_TICKS && exam.step(); tick++) {
      /* run to completion */
    }
    return exam.goalScore;
  }

  /** Imprint the curriculum, then run the show-and-repeat loop to the end. */
  teach(policy: ServoPolicy, options: {
    lessons?: readonly string[];
    bar?: number;
    maxAttempts?: number;
    examCap?: number | "auto";
  } = {}): TeachReport {
    // The headless fast path bounds the student's repeats (a lost student
    // must not fly forever in a script); the live classroom has no cap.
    const session = new SchoolSession(this, policy,
                                      { ...options, examCap: options.examCap ?? "auto" });
    session.runToCompletion();
    this.graduate = session.graduate;
    return {
      counts: session.counts,
      rounds: session.rounds,
      failed: session.failed,
      graduate: session.graduate!,
    };
  }
}

/** Where a session flight sits in the classroom loop. */
export type SessionStage = "demo" | "repeat" | "done";

/** One flight handed out by a SchoolSession. */
export interface SchoolFlight {
  readonly flight: DemoFlight | ExamFlight;
  readonly lesson: Lesson;
  readonly stage: SessionStage;
  /** How many times the instructor has demonstrated THIS lesson so far. */
  readonly attempt: number;
}

/**
 * The element being flown right now — the instructor's current element on
 * a demonstration, the student's CHOSEN element on a repeat: the
 * "currently climb" of the lesson's two-level plan.
 */
export function currentElementName(flight: SchoolFlight): string {
  return flight.stage === "demo"
    ? flight.flight.cursor.current.name
    : (flight.flight as ExamFlight).chosenElement.name;
}

/** One goal's verdict on a repeat, for the report card. */
export interface GoalReportRow {
  readonly label: string;
  readonly fraction: number;
}

/**
 * The classroom loop, resumable one flight at a time so the browser can
 * run it live. Per lesson, exactly the format a flight school runs:
 *
 *   1. the instructor demonstrates the maneuver,
 *   2. the student repeats it alone,
 *   3. the repeat is graded against the maneuver's known goals —
 *      at or above the bar: on to the next maneuver,
 *      below the bar: back to step 1 (the instructor shows it again),
 *      until the lesson passes or its attempt cap is reached.
 *
 * The loop interleaves: instructor, student, instructor, student — never
 * a block of demonstrations followed by a block of exams.
 *
 * Two endings exist. Bounded (loop: false, the headless default) the
 * course graduates and the session is done — teach() and the freeze tools
 * rely on this. Endless (loop: true, the browser classroom) the school
 * NEVER closes: when the curriculum runs out it wraps and keeps teaching,
 * the student's memory carrying over lap to lap, and skipLesson() moves
 * to the next maneuver on demand.
 */
export class SchoolSession {
  readonly school: FlightSchool;
  readonly policy: ServoPolicy;
  readonly bar: number;
  readonly maxAttempts: number;
  /** The endless classroom flag (see the constructor options). */
  readonly loop: boolean;
  /** The headless repeats' time cap, seconds (undefined = none). */
  private readonly examCap: number | "auto" | undefined;
  /** The classroom's lesson order (the boot terminal's table rows). */
  readonly names: readonly string[];
  /** Demonstration stamps absorbed per lesson. */
  readonly counts = new Map<string, number>();
  /** The student's latest goal score per lesson, 0-6. */
  readonly scores = new Map<string, number>();
  /** How many demonstrations each lesson has had (1 = passed first try). */
  readonly attempts = new Map<string, number>();
  /** The latest repeat's per-goal fractions per lesson (the report card). */
  readonly goalReports = new Map<string, GoalReportRow[]>();
  /** Explicit flight failure reasons per lesson (e.g. waypoint-timeout). */
  readonly failureReports = new Map<string, string>();
  /** Lessons the student passed, in passing order. */
  readonly passed: string[] = [];
  graduate: ServoPolicy | null = null;
  /** How many times the class went back to step 1. */
  rounds = 0;
  /** How many times the endless classroom wrapped the curriculum
   *  (loop mode: 0 during the first lap, 1 once it begins again…). */
  laps = 0;
  failed: string[] = [];
  private stage: SessionStage = "demo";
  private index = 0;
  private pending: SchoolFlight | null = null;
  /** The classroom's TIME: one fresh epoch per demonstration, handed out
   *  monotonically across the whole school career. The neurons' EMA
   *  stacks decay in this time — each new demonstration sinks every
   *  older stamp one layer down, and the older lessons still count by
   *  their neuron's EMA (the static tail store keeps them from ever
   *  cliffing away, neurons.ts). */
  private demoEpoch = 0;
  /** The classroom's dice: one stream shared by every repeat, so attempt
   *  two explores differently from attempt one. */
  private readonly rng = new NumpyPcg64(RNG0_STATE, RNG0_INC);

  constructor(school: FlightSchool, policy: ServoPolicy, options: {
    lessons?: readonly string[];
    bar?: number;
    maxAttempts?: number;
    loop?: boolean;
    /** A time cap on the student's repeats, seconds — an explicit
     *  opt-in for the HEADLESS tools only (teach, the freeze). The live
     *  classroom has NO timeout: a flight lives until the scenario's
     *  element chain is complete or the wheels touch the ground.
     *  "auto" = a fair multiple of each lesson's own demo length. */
    examCap?: number | "auto";
  } = {}) {
    this.school = school;
    this.policy = policy;
    this.bar = options.bar ?? DEFAULT_PASS_SCORE;
    this.maxAttempts = options.maxAttempts ?? GRADUATION_ATTEMPTS;
    /** The endless classroom: the curriculum wraps instead of graduating,
     *  `done` never comes. runToCompletion()/teach() must not be used
     *  with it — they would not end. */
    this.loop = options.loop ?? false;
    this.examCap = options.examCap;
    this.names = options.lessons ?? [...school.lessons.keys()];
    for (const name of this.names) {
      if (!school.lessons.has(name)) {
        throw new Error(`unknown lesson: ${name}`);
      }
      this.counts.set(name, 0);
      this.attempts.set(name, 0);
    }
  }

  get done(): boolean {
    return this.stage === "done";
  }

  /** Absorb the previous flight and hand out the next one (null = done). */
  nextFlight(): SchoolFlight | null {
    this.absorbPending();
    return this.advance();
  }

  /** Absorb the pending flight's result NOW — the live show's
   *  direct-selection mode grades a finished flight without handing out
   * the next one. */
  absorbFlight(): void {
    this.absorbPending();
  }

  /** Run every remaining flight headlessly (the teach() fast path). */
  runToCompletion(): void {
    let next = this.nextFlight();
    for (let flights = 0;
         flights < MAX_SESSION_FLIGHTS && next !== null; flights++) {
      for (let tick = 0;
           tick < MAX_SESSION_FLIGHT_TICKS && next.flight.step(); tick++) {
        /* fly */
      }
      next = this.nextFlight();
    }
  }

  /** Skip to the next maneuver NOW (the next-maneuver button): the
   *  current flight is dropped ungraded — whatever the demonstration
   *  already stamped stays in the student's memory — and the next
   *  lesson's demonstration begins. Never a stop: in loop mode the
   *  curriculum wraps, bounded mode it may end the course. */
  skipLesson(): void {
    this.pending = null;
    this.advanceLesson();
  }

  /** Jump to the chosen maneuver NOW (the maneuver dropdown): the current
   *  flight is dropped ungraded and the named lesson's demonstration
   *  begins — the SAME student, same policy, same neurons, every weight
   *  carried over untouched. Only a fresh session (page reload, the
   *  restart button) ever starts a new student. */
  switchLesson(name: string): void {
    const index = this.names.indexOf(name);
    if (index < 0) {
      throw new Error(`unknown lesson: ${name}`);
    }
    this.pending = null;
    this.index = index;
    this.stage = "demo";
  }

  /** The lesson the next flight will be about (for narration before it starts). */
  get currentLessonName(): string | null {
    return this.stage === "done" ? null : this.names[this.index] ?? null;
  }

  /** The current lesson's headless exam cap (undefined = live, no cap). */
  private examCapFor(lesson: Lesson): number | undefined {
    return this.examCap === "auto"
      ? this.school.demoSeconds(lesson) * 2.2 + 5.0
      : this.examCap;
  }

  private absorbPending(): void {
    const pending = this.pending;
    if (pending === null) {
      return;
    }
    this.pending = null;
    const name = pending.lesson.name;
    if (pending.stage === "demo") {
      this.counts.set(name, this.counts.get(name)!
                      + (pending.flight as DemoFlight).stamped);
      this.stage = "repeat";
      return;
    }
    // The student's repeat: grade it against the maneuver's goals.
    const repeat = pending.flight as ExamFlight;
    const timedOut = repeat.failureReason === "waypoint-timeout";
    const score = timedOut ? 0.0 : repeat.goalScore;
    this.scores.set(name, score);
    this.goalReports.set(name, repeat.goalVerdicts());
    if (timedOut) {
      this.failureReports.set(name,
        `waypoint-timeout: ${repeat.failedWaypoint ?? "unknown"}`);
    }
    if (!timedOut && score >= this.bar) {
      this.passed.push(name);
      this.advanceLesson();
      return;
    }
    this.rounds += 1;                     // back to step 1
    if (!this.loop && this.attempts.get(name)! >= this.maxAttempts) {
      this.failed.push(name);
      this.advanceLesson();
    } else {
      this.stage = "demo";
    }
  }

  private advanceLesson(): void {
    this.index += 1;
    this.stage = "demo";
    if (this.index === this.names.length) {
      if (this.loop) {
        this.wrapLap();
      } else {
        this.finish();
      }
    }
  }

  /** The endless classroom wraps: the curriculum starts over and school
   *  keeps going — same student, memory carrying over, one lap deeper. */
  private wrapLap(): void {
    const graduate = new ServoPolicy();
    graduate.restore(this.policy.snapshot());
    this.graduate = graduate;
    this.school.graduate = graduate;
    this.laps += 1;
    this.index = 0;
  }

  private advance(): SchoolFlight | null {
    if (this.stage === "done") {
      return null;
    }
    const name = this.names[this.index];
    const lesson = this.school.lessons.get(name)!;
    if (this.stage === "demo") {
      const attempt = this.attempts.get(name)! + 1;
      this.attempts.set(name, attempt);
      // Every demonstration lands in the school's NEXT epoch: the
      // student's memory is time-ordered, and lessons learned earlier
      // sink deeper — but their EMA keeps them counting.
      return this.hand(new DemoFlight(this.school, lesson, this.policy,
                                      this.demoEpoch++),
                       lesson, "demo", attempt);
    }
    return this.hand(new ExamFlight(this.school, lesson, this.policy, this.rng,
                                    this.examCapFor(lesson)),
                     lesson, "repeat", this.attempts.get(name)!);
  }

  private hand(flight: DemoFlight | ExamFlight, lesson: Lesson,
               stage: SessionStage, attempt: number): SchoolFlight {
    this.pending = { flight, lesson, stage, attempt };
    return this.pending;
  }

  private finish(): void {
    // The graduate the flock copies is the classroom's result: the
    // demonstration reflexes plus whatever the loop re-taught.
    const graduate = new ServoPolicy();
    graduate.restore(this.policy.snapshot());
    this.graduate = graduate;
    this.school.graduate = graduate;
    this.stage = "done";
  }
}
