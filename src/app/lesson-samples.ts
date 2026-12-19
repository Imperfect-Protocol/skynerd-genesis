/**
 * Deterministic lesson samples for Stage A's flight-lesson backprop:
 * fly the instructor's twin through a curriculum lesson and record its
 * measured observations together with the SERVO OUTPUTS it commands
 * (the four lever stops / hold). The servo actions are where the
 * scenario's error originates and where its accuracy is measured —
 * the intermediate tensor values are NOT labelled here: they come from
 * the already trained tensor classifiers and are trusted as
 * pseudo-targets.
 */
import {
  FlightSchool, InstructorTwin,
} from "../learning/school.js";
import { ACTION_HOLD } from "../learning/servo-tensor.js";
import { stopCount } from "../learning/instruments.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { featuresFromFrame } from "../brain/learning/pretraining.js";

export const SERVO_CHANNELS = 4;

/** Vocabulary of one servo channel: hold, then its lever stops. */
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
  readonly features: readonly number[];
  /** The four commanded servo stop levels (or ACTION_HOLD). */
  readonly actions: readonly number[];
}

export interface LessonDataset {
  readonly lesson: string;
  readonly labels: readonly string[];
  readonly samples: readonly LessonSample[];
}

/** Fly the instructor once, deterministically, and sample its servo. */
export function buildLessonDataset(school: FlightSchool, lessonName: string,
                                   ticks = 200, sampleEvery = 5): LessonDataset {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`lesson-samples: unknown lesson ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const samples: LessonSample[] = [];
  for (let tick = 0; tick < ticks && twin.flying; tick++) {
    const decision = twin.observe();
    const frame = observeAircraft(twin.aircraft, school.world,
      episodeId(`boot-${lessonName}`), frameId(`${lessonName}-${tick}`),
      tick, school.dt);
    if (tick % sampleEvery === 0) {
      samples.push({
        features: featuresFromFrame(frame),
        actions: Array.from(decision.actions),
      });
    }
    twin.step(school);
  }
  return { lesson: lessonName, labels: SERVO_LABELS, samples };
}
