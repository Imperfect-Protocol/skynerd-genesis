/**
 * Deterministic lesson samples for Stage A's flight-lesson backprop:
 * fly the instructor's twin through a curriculum lesson and record its
 * measured observations together with the maneuver phase it is teaching.
 * The phase is the instructor's known outcome ("Y"); the intermediate
 * tensor values are NOT labelled here — they come from the already
 * trained tensor classifiers and are trusted as pseudo-targets.
 */
import {
  FlightSchool, InstructorTwin, elementIdOf, elementNameOf,
} from "../learning/school.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { featuresFromFrame } from "../brain/learning/pretraining.js";

export interface LessonSample {
  readonly features: readonly number[];
  readonly label: number;
}

export interface LessonDataset {
  readonly lesson: string;
  readonly labels: readonly string[];
  readonly samples: readonly LessonSample[];
}

/** Fly the instructor once, deterministically, and sample its teaching. */
export function buildLessonDataset(school: FlightSchool, lessonName: string,
                                   ticks = 200, sampleEvery = 5): LessonDataset {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`lesson-samples: unknown lesson ${lessonName}`);
  }
  const ids = [...new Set(lesson.phases.map((phase) =>
    elementIdOf(phase.name)))].sort((a, b) => a - b);
  const labels = ids.map((id) => elementNameOf(id));
  const byId = new Map(ids.map((id, index) => [id, index]));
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
        label: byId.get(decision.elementId) ?? 0,
      });
    }
    twin.step(school);
  }
  return { lesson: lessonName, labels, samples };
}
