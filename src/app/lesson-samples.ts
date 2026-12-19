/**
 * Stage A lesson transitions, sampled at the simulator's 20 ms cadence.
 *
 * The primary target is the instructor's CONTINUOUS four-lever command,
 * not a discrete servo class. Each sample also carries the measured
 * perception before and after that command. This gives the lesson policy
 * a control error and gives its dynamics model a causal target:
 *   (perception, controls) -> next perception.
 *
 * The simulator has no tactile force sensors. For this offline fixture
 * only, clearly-labelled synthetic force channels are derived from the
 * measured actuator positions and dynamic pressure; live inference still
 * treats absent force channels as unknown rather than inventing them.
 */
import {
  ELEMENT_VOCABULARY, FlightSchool, InstructorTwin,
} from "../learning/school.js";
import { ACTION_HOLD } from "../learning/servo-tensor.js";
import { stopCount } from "../learning/instruments.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { withSyntheticForces } from "../brain/adapters/synthetic-force.js";
import { type SensorFrame } from "../brain/adapters/sensor-frame.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { featuresFromFrame } from "../brain/learning/pretraining.js";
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
  /** Normalized perception after one 20 ms application of the command. */
  readonly nextPerception: readonly number[];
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

/** Recurrent lever state + element/phase context for the policy. */
export function policyContext(sample: LessonSample,
                              previousControls = sample.previousControls): number[] {
  const element = Array.from({ length: ELEMENT_VOCABULARY.length },
    (_, index) => index === sample.elementId ? 1.0 : 0.0);
  return [
    ...normalizedControls(previousControls),
    ...element,
    sample.phaseIndex / 64.0,
    Math.min(1.0, sample.phaseTicks / 1000.0),
  ];
}

export const POLICY_CONTEXT_SIZE = SERVO_CHANNELS + ELEMENT_VOCABULARY.length + 2;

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

function observeLessonFrame(twin: InstructorTwin, school: FlightSchool,
                            lessonName: string, tick: number): SensorFrame {
  return withLessonTactile(observeAircraft(twin.aircraft, school.world,
    episodeId(`boot-${lessonName}`), frameId(`${lessonName}-${tick}`),
    tick, school.dt));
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
  for (let tick = 0; tick < ticks && twin.flying; tick++) {
    const decision = twin.observe();
    const before = observeLessonFrame(twin, school, lessonName, tick);
    const previousControls = Array.from(twin.hand.commands);
    const phaseIndex = twin.cursor.index;
    const phaseTicks = twin.cursor.ticks;
    twin.step(school);
    const after = observeLessonFrame(twin, school, lessonName, tick + 1);
    samples.push({
      features: featuresFromFrame(before),
      controls: Array.from(twin.hand.commands),
      previousControls,
      elementId: decision.elementId,
      phaseIndex,
      phaseTicks,
      perception: perceptionFromFrame(before),
      nextPerception: perceptionFromFrame(after),
      actions: Array.from(decision.actions),
    });
  }
  return { lesson: lessonName, labels: CONTROL_LABELS, samples };
}
