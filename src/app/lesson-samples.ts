/**
 * Stage A lesson transitions, sampled at the simulator's 20 ms cadence.
 *
 * The primary target is the instructor's CONTINUOUS four-lever command,
 * not a discrete servo class. Each sample also carries the measured
 * perception before and after that command. This gives the lesson policy
 * a control error and gives its dynamics model a causal target:
 *   (perception, controls) -> next perception.
 *
 * DELTIFYING ARCHITECTURE: every learned input is a difference, never an
 * absolute reading. `pattern` and `dynamicsFeatures` are built from
 * `DeltaTerm`s (A(t)-B(t), A(t)-A(t-1), A(t)-B(t-1)) plus relational
 * reference errors (target - reading). The dynamics target is likewise
 * the perception delta `next - current`, not the next absolute frame.
 *
 * The simulator has no tactile force sensors. For this offline fixture
 * only, clearly-labelled synthetic force channels are derived from the
 * measured actuator positions and dynamic pressure; live inference still
 * treats absent force channels as unknown rather than inventing them.
 */
import {
  FlightSchool, InstructorTwin,
  type ElementPattern,
} from "../learning/school.js";
import { ACTION_HOLD } from "../learning/servo-tensor.js";
import { stopCount } from "../learning/instruments.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { withSyntheticForces } from "../brain/adapters/synthetic-force.js";
import { type SensorFrame } from "../brain/adapters/sensor-frame.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { featuresFromFrame } from "../brain/learning/pretraining.js";
import {
  crossChannelTerms, temporalTerms, temporalCrossTerms, temporalPairTerms,
  Deltifier, type ChannelSnapshot, type DeltaTermSpec,
} from "../brain/tensors/delta.js";
import { SURFACE_LIMITS } from "../physics/surfaces.js";

export const SERVO_CHANNELS = 4;
export const CONTROL_LABELS = [
  "Steering X", "Steering Y", "Rudder", "Throttle",
] as const;

/** The perception vector learned as the effect of the four controls. */
export const PERCEPTION_LABELS = [
  "ASI", "VSI", "ALT", "HEAD", "PITCH", "BANK", "RPM",
  "Tactile Feedback Steering X", "Tactile Feedback Steering Y",
  "Tactile Feedback Rudder",
] as const;

/** Only these seven instrument channels constrain the policy's secondary
 *  loss. Tactile outputs are still learned by the dynamics model. */
export const SECONDARY_PERCEPTION_COUNT = 7;

const PERCEPTION_SCALES = [
  40.0, 8.0, 2000.0, Math.PI, 0.35, 0.7, 2700.0,
  100.0, 100.0, 100.0,
] as const;

const PERCEPTION_SENSORS = [
  "airspeed", "vertical_speed", "altitude", "heading", "pitch", "bank",
  "rpm", "roll_force", "pitch_force", "rudder_force",
] as const;

/** Channel names used by the deltifier (stable, ASCII, no units). */
export const DELTA_PERCEPTION_KEYS = [
  "asi", "vsi", "alt", "head", "pitch", "bank", "rpm",
  "tactile_x", "tactile_y", "tactile_r",
] as const;

export const DELTA_CONTROL_KEYS = [
  "control_x", "control_y", "control_rudder", "control_throttle",
] as const;

export const DELTA_CHANNELS = [
  ...DELTA_PERCEPTION_KEYS, ...DELTA_CONTROL_KEYS,
] as const;

/** The simulator's fixed physics tick (20 ms = 50 Hz). Sampling is
 *  bounded by this clock; a finer 2 ms cadence would require re-freezing
 *  the golden physics clock. */
export const SAMPLE_INTERVAL_MS = 20;

/**
 * Pattern features: same-time cross-channel differences among the ten
 * perception channels, temporal differences of each perception and
 * control channel, and a few cross-time different-reading pairs. No
 * absolute reading or constant flag is ever an input.
 */
export const PATTERN_CROSS_TIME_PAIRS: readonly (readonly [string, string])[] = [
  ["pitch", "bank"], ["bank", "pitch"],
  ["alt", "vsi"], ["vsi", "alt"],
  ["asi", "pitch"], ["pitch", "asi"],
  ["head", "bank"], ["bank", "head"],
  ["rpm", "asi"], ["asi", "rpm"],
];

export const PATTERN_DELTA_TERMS: readonly DeltaTermSpec[] = [
  ...crossChannelTerms(DELTA_PERCEPTION_KEYS),
  ...temporalTerms(DELTA_PERCEPTION_KEYS, 1),
  ...temporalTerms(DELTA_CONTROL_KEYS, 1),
  ...temporalPairTerms(PATTERN_CROSS_TIME_PAIRS, 1),
];

/** Dynamics features: cross-channel deltas among perception + controls,
 *  temporal deltas of every channel, and cross-time perception(t) minus
 *  control(t-1) differences. */
export const DYNAMICS_DELTA_TERMS: readonly DeltaTermSpec[] = [
  ...crossChannelTerms(DELTA_CHANNELS),
  ...temporalTerms(DELTA_CHANNELS, 1),
  ...temporalCrossTerms(DELTA_PERCEPTION_KEYS, DELTA_CONTROL_KEYS, 1),
];

export const PATTERN_CONTEXT_LENGTH = 12;

/** Deltas of normalized channels live in [-2, 2]; scale by 1/2 so every
 *  learned input stays in the same [-1, 1] range as the old readings. */
export const DELTA_FEATURE_SCALE = 0.5;

/** Vocabulary retained for consumers of the old discrete servo fixture. */
export const SERVO_LABELS: readonly string[] = [
  "hold",
  ...Array.from({ length: Math.max(...Array.from(
    { length: SERVO_CHANNELS }, (_, channel) => stopCount(channel))) },
  (_, level) => `stop ${level}`),
];

export function servoLabelOf(action: number): number {
  return action === ACTION_HOLD ? 0 : action + 1;
}

export interface LessonSample {
  /** Measured legacy tensor features for trusted intermediate targets. */
  readonly features: readonly number[];
  /** The instructor's actual continuous lever commands, physical units. */
  readonly controls: readonly number[];
  /** Lever positions before this transition (the recurrent control input). */
  readonly previousControls: readonly number[];
  /** Observable maneuver context: which element/phase is being flown. */
  readonly elementId: number;
  readonly phaseIndex: number;
  readonly phaseTicks: number;
  /** Normalized perception at the command's start, in PERCEPTION_LABELS. */
  readonly perception: readonly number[];
  /** Normalized perception at the previous tick, for temporal deltas. */
  readonly previousPerception: readonly number[] | null;
  /** Normalized perception after one 20 ms application of the command. */
  readonly nextPerception: readonly number[];
  /** Delta-only policy input: cross/temporal differences + reference errors. */
  readonly pattern: readonly number[];
  /** Delta-only dynamics input: perception + control differences at t. */
  readonly dynamicsFeatures: readonly number[];
  /** The discrete observation is retained for diagnostics only. */
  readonly actions: readonly number[];
}

export interface LessonDataset {
  readonly lesson: string;
  readonly labels: readonly string[];
  readonly samples: readonly LessonSample[];
}

/** Normalize a physical lever command to the regressor's [-1, 1] range. */
export function normalizedControl(channel: number, value: number): number {
  const [low, high] = SURFACE_LIMITS[channel];
  return Math.max(-1.0, Math.min(1.0,
    2.0 * (value - low) / (high - low) - 1.0));
}

export function normalizedControls(controls: ArrayLike<number>): number[] {
  return Array.from({ length: SERVO_CHANNELS }, (_, channel) =>
    normalizedControl(channel, controls[channel]));
}

/** Read the requested perception inputs in a stable normalized order. */
export function perceptionFromFrame(frame: SensorFrame): number[] {
  return PERCEPTION_SENSORS.map((name, index) => {
    const reading = frame.get(name);
    // Missing tactile sensors are an honest neutral fixture value here;
    // the live ControlsTensor continues to report them as unknown.
    return reading === undefined || !reading.valid ? 0.0
      : Math.max(-1.0, Math.min(1.0, reading.value
        / PERCEPTION_SCALES[index]));
  });
}

/**
 * Attach the offline tactile fixture. Force is proportional to measured
 * surface deflection and dynamic pressure, with a small speed floor so
 * ground/runway transitions remain represented. No live sensor is changed.
 */
function withLessonTactile(frame: SensorFrame): SensorFrame {
  if (frame.isValid("roll_force") && frame.isValid("pitch_force")
      && frame.isValid("rudder_force")) {
    return frame;
  }
  const speed = Math.max(0.0, frame.value("airspeed"));
  const pressure = Math.max(0.05, Math.min(2.0, (speed / 40.0) ** 2));
  const actuator = (name: string): number => frame.get(name)?.value ?? 0.0;
  return withSyntheticForces(frame, {
    rollForceN: actuator("aileron_position") * 100.0 * pressure,
    pitchForceN: actuator("elevator_position") * 120.0 * pressure,
    rudderForceN: actuator("rudder_position") * 90.0 * pressure,
  });
}

function bounded(value: number, scale: number): number {
  return Math.max(-1.0, Math.min(1.0, value / scale));
}

function channelSnapshot(perception: readonly number[],
                        controls: readonly number[]):
  Record<string, number | null> {
  const snapshot: Record<string, number | null> = {};
  DELTA_PERCEPTION_KEYS.forEach((key, index) => {
    snapshot[key] = perception[index] ?? null;
  });
  DELTA_CONTROL_KEYS.forEach((key, index) => {
    snapshot[key] = controls[index] ?? null;
  });
  return snapshot;
}

/** Flatten one pattern sample into the delta-only policy input:
 *  cross/temporal deltas of perception + controls + relational reference
 *  errors. No absolute reading or constant flag is included. */
function patternVector(
  deltas: readonly number[],
  pattern: ElementPattern,
  pitch: number,
): number[] {
  const error = (value: number | null, scale: number): number =>
    value === null ? 0.0 : bounded(value, scale);
  return [
    ...deltas,
    error(pattern.bankError, 0.7),
    error(pattern.pitchError, 0.35),
    error(pattern.speedError, 40.0),
    error(pattern.vsError, 8.0),
    error(pattern.headingError, Math.PI),
    error(pattern.turnRemaining, Math.PI),
    bounded(pattern.pitchIntegral, 0.15),
    bounded(pattern.turned, Math.PI),
    bounded(pattern.rateP, 2.0),
    bounded(pattern.rateQ, 2.0),
    bounded(pattern.rateR, 2.0),
    bounded(pattern.alpha - pitch, 0.35),
  ];
}

function observeLessonFrame(twin: InstructorTwin, school: FlightSchool,
                            lessonName: string, tick: number): SensorFrame {
  return withLessonTactile(observeAircraft(twin.aircraft, school.world,
    episodeId(`boot-${lessonName}`), frameId(`${lessonName}-${tick}`),
    tick, school.dt));
}

/** Evaluate the configured lag-0/lag-1 delta terms for one snapshot pair.
 *  Unknown sides produce null, which the vector maps to 0. */
export function evaluateDeltaTerms(
  terms: readonly DeltaTermSpec[],
  current: ChannelSnapshot,
  previous: ChannelSnapshot | null,
): Array<number | null> {
  return terms.map((term) => {
    const left = current[term.left];
    const source = term.lagTicks === 0 ? current : previous;
    const right = source === null || source === undefined
      ? undefined : source[term.right];
    if (left === undefined || left === null || !Number.isFinite(left)
        || right === undefined || right === null || !Number.isFinite(right)) {
      return null;
    }
    return left - right;
  });
}

/** Delta-only dynamics input for arbitrary controls (used during policy
 *  backprop so the secondary gradient flows through the deltas). */
export function dynamicsFeaturesFor(
  perception: readonly number[],
  controls: readonly number[],
  previousPerception: readonly number[] | null,
  previousControls: readonly number[],
): number[] {
  const current = channelSnapshot(perception, controls);
  const previous = previousPerception === null ? null
    : channelSnapshot(previousPerception, previousControls);
  return evaluateDeltaTerms(DYNAMICS_DELTA_TERMS, current, previous)
    .map((value) => (value ?? 0.0) * DELTA_FEATURE_SCALE);
}

/** Chain rule from a dynamics feature gradient to the four current
 *  control channels: each delta term contributes +g to its left channel
 *  and -g to its lag-0 right channel. */
export function dynamicsControlGradient(
  dFeatures: readonly number[],
): number[] {
  const dControls = new Array<number>(SERVO_CHANNELS).fill(0.0);
  for (let index = 0; index < DYNAMICS_DELTA_TERMS.length; index++) {
    const term = DYNAMICS_DELTA_TERMS[index];
    const gradient = dFeatures[index] ?? 0.0;
    const controlKeys: readonly string[] = DELTA_CONTROL_KEYS;
    const scaled = gradient * DELTA_FEATURE_SCALE;
    const leftControl = controlKeys.indexOf(term.left);
    if (leftControl >= 0) {
      dControls[leftControl] += scaled;
    }
    if (term.lagTicks === 0) {
      const rightControl = controlKeys.indexOf(term.right);
      if (rightControl >= 0) {
        dControls[rightControl] -= scaled;
      }
    }
  }
  return dControls;
}

/** Fly the instructor once, recording EVERY 20 ms transition. */
export function buildLessonDataset(school: FlightSchool, lessonName: string,
                                   ticks = 200): LessonDataset {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`lesson-samples: unknown lesson ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const samples: LessonSample[] = [];
  const patternDeltifier = new Deltifier(PATTERN_DELTA_TERMS);
  let previousPerception: readonly number[] | null = null;
  let previousControls: readonly number[] = normalizedControls(
    twin.hand.commands);
  for (let tick = 0; tick < ticks && twin.flying; tick++) {
    const decision = twin.observe();
    const before = observeLessonFrame(twin, school, lessonName, tick);
    const leverBefore = Array.from(twin.hand.commands);
    const phaseIndex = twin.cursor.index;
    const phaseTicks = twin.cursor.ticks;
    const perception = perceptionFromFrame(before);
    const previousControlsNormalized = normalizedControls(leverBefore);
    const pattern = twin.cursor.current.pattern(
      twin.cursor.readings(twin.aircraft.body), twin.cursor);
    const patternObservation = patternDeltifier.observe(tick,
      channelSnapshot(perception, previousControlsNormalized));
    twin.step(school);
    const appliedControls = Array.from(twin.hand.commands);
    const appliedNormalized = normalizedControls(appliedControls);
    const after = observeLessonFrame(twin, school, lessonName, tick + 1);
    samples.push({
      features: featuresFromFrame(before),
      controls: appliedControls,
      previousControls: leverBefore,
      elementId: decision.elementId,
      phaseIndex,
      phaseTicks,
      perception,
      previousPerception,
      nextPerception: perceptionFromFrame(after),
      pattern: patternVector(
        patternObservation.vector(PATTERN_DELTA_TERMS)
          .map((value) => value * DELTA_FEATURE_SCALE),
        pattern, perception[4]),
      dynamicsFeatures: dynamicsFeaturesFor(
        perception, appliedNormalized, previousPerception,
        previousControls),
      actions: Array.from(decision.actions),
    });
    previousPerception = perception;
    previousControls = appliedNormalized;
  }
  return { lesson: lessonName, labels: CONTROL_LABELS, samples };
}
