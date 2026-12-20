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
  Deltifier, type ChannelSnapshot, type DeltaTermSpec,
} from "../brain/tensors/delta.js";
import { DEFAULT_TENSOR_MAP, type TensorMap }
  from "../brain/tensors/tensor-map.js";
import { SURFACE_LIMITS } from "../physics/surfaces.js";

/** The active tensor map (JSON-configurable, configuration-as-code). */
export const TENSOR_MAP = DEFAULT_TENSOR_MAP;
const MAP = TENSOR_MAP;

export const SERVO_CHANNELS = MAP.outputs.length;
export const CONTROL_LABELS: readonly string[] =
  MAP.outputs.map((output) => output.label);

/** The perception vector learned as the effect of the four controls. */
export const PERCEPTION_LABELS: readonly string[] = [
  ...MAP.inputs.instruments, ...MAP.inputs.tactile,
].map((channel) => channel.label);

/** Only these seven instrument channels constrain the policy's secondary
 *  loss. Tactile outputs are still learned by the dynamics model. */
export const SECONDARY_PERCEPTION_COUNT = MAP.inputs.instruments.length;

const PERCEPTION_SCALES: readonly number[] = [
  ...MAP.inputs.instruments, ...MAP.inputs.tactile,
].map((channel) => channel.scale);

const PERCEPTION_SENSORS: readonly string[] = [
  ...MAP.inputs.instruments, ...MAP.inputs.tactile,
].map((channel) => channel.sensor);

/** Channel names used by the deltifier (stable, ASCII, no units). */
export const DELTA_PERCEPTION_KEYS: readonly string[] = [
  ...MAP.inputs.instruments, ...MAP.inputs.tactile,
].map((channel) => channel.id);

export const DELTA_CONTROL_KEYS: readonly string[] =
  MAP.outputs.map((output) => output.id);

export const DELTA_CHANNELS: readonly string[] = [
  ...DELTA_PERCEPTION_KEYS, ...DELTA_CONTROL_KEYS,
];

/** Desired/goal channels (normalised to the same units as their actual
 *  counterparts) so the tensor bank contains goal deltas as well as
 *  internal system deltas. */
export const DELTA_GOAL_KEYS: readonly string[] =
  MAP.inputs.goal.map((goal) => goal.id);

export const GOAL_DELTA_ACTUALS: readonly string[] =
  MAP.inputs.goal.map((goal) => goal.actual);

/** The simulator's fixed physics tick (20 ms = 50 Hz). Sampling is
 *  bounded by this clock; a finer 2 ms cadence would require re-freezing
 *  the golden physics clock. */
export const SAMPLE_INTERVAL_MS = 20;

export const PATTERN_CROSS_TIME_PAIRS: readonly (readonly [string, string])[] =
  MAP.bank("pattern_internal").config.crossTimePairs ?? [];

/** Internal system deltas: differences between readings/tactile/controls
 *  and differences across time. These describe HOW the system is moving. */
export const INTERNAL_PATTERN_DELTA_TERMS: readonly DeltaTermSpec[] =
  MAP.bank("pattern_internal").terms;

/** Goal deltas: actual reading/lever minus desired parameter, plus
 *  temporal changes of the desired parameters themselves. These describe
 *  WHAT the system still needs to do. */
export const GOAL_DELTA_TERMS: readonly DeltaTermSpec[] =
  MAP.bank("goal").terms;

export const PATTERN_DELTA_TERMS: readonly DeltaTermSpec[] = [
  ...INTERNAL_PATTERN_DELTA_TERMS,
  ...GOAL_DELTA_TERMS,
];

/** Internal dynamics deltas: cross-channel deltas among perception +
 *  controls, temporal deltas of every channel, and cross-time
 *  perception(t) minus control(t-1) differences. */
export const INTERNAL_DYNAMICS_DELTA_TERMS: readonly DeltaTermSpec[] =
  MAP.bank("dynamics_internal").terms;

/** Dynamics features: internal deltas plus the same goal deltas. */
export const DYNAMICS_DELTA_TERMS: readonly DeltaTermSpec[] = [
  ...INTERNAL_DYNAMICS_DELTA_TERMS,
  ...GOAL_DELTA_TERMS,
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
  /** Desired/goal channel values at this tick (DELTA_GOAL_KEYS order). */
  readonly goals: readonly (number | null)[];
  /** Desired/goal values at the previous tick, for goal temporal deltas. */
  readonly previousGoals: readonly (number | null)[] | null;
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
export function normalizedControl(channel: number, value: number,
                                  map: TensorMap = TENSOR_MAP): number {
  const [low, high] = map.outputs[channel]?.limit
    ?? SURFACE_LIMITS[channel];
  return Math.max(-1.0, Math.min(1.0,
    2.0 * (value - low) / (high - low) - 1.0));
}

export function normalizedControls(controls: ArrayLike<number>,
                                   map: TensorMap = TENSOR_MAP): number[] {
  return Array.from({ length: map.outputs.length }, (_, channel) =>
    normalizedControl(channel, controls[channel], map));
}

/** Read the requested perception inputs in a stable normalized order. */
export function perceptionFromFrame(frame: SensorFrame,
                                    map: TensorMap = TENSOR_MAP): number[] {
  const channels = [...map.inputs.instruments, ...map.inputs.tactile];
  return channels.map((channel) => {
    const reading = frame.get(channel.sensor);
    // Missing tactile sensors are an honest neutral fixture value here;
    // the live ControlsTensor continues to report them as unknown.
    return reading === undefined || !reading.valid ? 0.0
      : Math.max(-1.0, Math.min(1.0, reading.value / channel.scale));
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
                        controls: readonly number[],
                        goals: readonly (number | null)[] | null,
                        map: TensorMap): Record<string, number | null> {
  const snapshot: Record<string, number | null> = {};
  const perceptionKeys = [
    ...map.inputs.instruments, ...map.inputs.tactile,
  ].map((channel) => channel.id);
  perceptionKeys.forEach((key, index) => {
    snapshot[key] = perception[index] ?? null;
  });
  map.outputs.forEach((output, index) => {
    snapshot[output.id] = controls[index] ?? null;
  });
  if (goals !== null) {
    map.inputs.goal.forEach((goal, index) => {
      snapshot[goal.id] = goals[index] ?? null;
    });
  }
  return snapshot;
}

function patternField(pattern: ElementPattern, field: string): number | null {
  const value = (pattern as unknown as Record<string, unknown>)[field];
  return typeof value === "number" ? value : null;
}

function patternFlag(pattern: ElementPattern, field: string | undefined): boolean {
  if (field === undefined) {
    return true;
  }
  return (pattern as unknown as Record<string, unknown>)[field] === true;
}

/** Desired parameters expressed in the same normalised units as the
 *  actual perception/control channels. A goal channel is null when the
 *  current element does not command that parameter. */
function goalValuesFrom(perception: readonly number[], pattern: ElementPattern,
                        map: TensorMap): (number | null)[] {
  const perceptionKeys = [
    ...map.inputs.instruments, ...map.inputs.tactile,
  ].map((channel) => channel.id);
  const throttleIndex = map.outputs.findIndex(
    (output) => output.channel === "throttle");
  return map.inputs.goal.map((goal) => {
    if (goal.source === "throttleBase") {
      return normalizedControl(throttleIndex >= 0 ? throttleIndex : 3,
        pattern.throttleBase, map);
    }
    const actualIndex = perceptionKeys.indexOf(goal.actual);
    const error = goal.error === undefined
      ? null : patternField(pattern, goal.error);
    if (actualIndex < 0 || !patternFlag(pattern, goal.has)
        || error === null || goal.scale === undefined) {
      return null;
    }
    return (perception[actualIndex] ?? 0) + error / goal.scale;
  });
}

function mapTerms(map: TensorMap): {
  pattern: readonly DeltaTermSpec[];
  dynamics: readonly DeltaTermSpec[];
} {
  const policy = map.tensors.ServoPolicyTensor;
  const inputAxis = policy?.spec.axes.find((axis) =>
    axis.kind === "delta_bank");
  const patternBankIds = inputAxis?.bank === undefined
    ? ["pattern_internal", "goal"]
    : typeof inputAxis.bank === "string"
      ? [inputAxis.bank] : inputAxis.bank;
  const goal = map.bank("goal").terms;
  return {
    pattern: patternBankIds.flatMap((id) => [...map.bank(id).terms]),
    dynamics: [...map.bank("dynamics_internal").terms, ...goal],
  };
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
  goals: readonly (number | null)[] | null = null,
  previousGoals: readonly (number | null)[] | null = null,
  map: TensorMap = TENSOR_MAP,
): number[] {
  const current = channelSnapshot(perception, controls, goals, map);
  const previous = previousPerception === null ? null
    : channelSnapshot(previousPerception, previousControls, previousGoals, map);
  return evaluateDeltaTerms(mapTerms(map).dynamics, current, previous)
    .map((value) => (value ?? 0.0) * DELTA_FEATURE_SCALE);
}

/** Chain rule from a dynamics feature gradient to the current control
 *  channels: each delta term contributes +g to its left channel and -g
 *  to its lag-0 right channel. */
export function dynamicsControlGradient(
  dFeatures: readonly number[],
  map: TensorMap = TENSOR_MAP,
): number[] {
  const controlKeys = map.outputs.map((output) => output.id);
  const dControls = new Array<number>(map.outputs.length).fill(0.0);
  const terms = mapTerms(map).dynamics;
  for (let index = 0; index < terms.length; index++) {
    const term = terms[index];
    const gradient = dFeatures[index] ?? 0.0;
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
                                   ticks = 200,
                                   map: TensorMap = TENSOR_MAP): LessonDataset {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`lesson-samples: unknown lesson ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const samples: LessonSample[] = [];
  const terms = mapTerms(map);
  const patternDeltifier = new Deltifier(terms.pattern);
  const perceptionKeys = [
    ...map.inputs.instruments, ...map.inputs.tactile,
  ].map((channel) => channel.id);
  const pitchIndex = perceptionKeys.indexOf("pitch");
  const labels = map.outputs.map((output) => output.label);
  let previousPerception: readonly number[] | null = null;
  let previousControls: readonly number[] = normalizedControls(
    twin.hand.commands, map);
  let previousGoals: readonly (number | null)[] | null = null;
  for (let tick = 0; tick < ticks && twin.flying; tick++) {
    const decision = twin.observe();
    const before = observeLessonFrame(twin, school, lessonName, tick);
    const leverBefore = Array.from(twin.hand.commands);
    const phaseIndex = twin.cursor.index;
    const phaseTicks = twin.cursor.ticks;
    const perception = perceptionFromFrame(before, map);
    const previousControlsNormalized = normalizedControls(leverBefore, map);
    const pattern = twin.cursor.current.pattern(
      twin.cursor.readings(twin.aircraft.body), twin.cursor);
    const goals = goalValuesFrom(perception, pattern, map);
    const patternObservation = patternDeltifier.observe(tick,
      channelSnapshot(perception, previousControlsNormalized, goals, map));
    twin.step(school);
    const appliedControls = Array.from(twin.hand.commands);
    const appliedNormalized = normalizedControls(appliedControls, map);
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
      nextPerception: perceptionFromFrame(after, map),
      goals,
      previousGoals,
      pattern: patternVector(
        patternObservation.vector(terms.pattern)
          .map((value) => value * DELTA_FEATURE_SCALE),
        pattern, perception[pitchIndex >= 0 ? pitchIndex : 4] ?? 0),
      dynamicsFeatures: dynamicsFeaturesFor(
        perception, appliedNormalized, previousPerception,
        previousControls, goals, previousGoals, map),
      actions: Array.from(decision.actions),
    });
    previousPerception = perception;
    previousControls = appliedNormalized;
    previousGoals = goals;
  }
  return { lesson: lessonName, labels, samples };
}
