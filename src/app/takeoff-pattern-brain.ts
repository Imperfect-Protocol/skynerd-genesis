/** App-layer adapter exposing the one unified tensor network as the
 *  school's PatternBrain. Every mission selects its weights through the
 *  mission one-hot dimension in the combined CSV. */
import { makeUnifiedLessonPatternBrain } from "./unified-brain.js";
import type { Lesson, PatternBrain } from "../learning/school.js";

export function makeLessonPatternBrain(lessonName: string,
                                       _lesson?: Lesson):
  PatternBrain | null {
  return makeUnifiedLessonPatternBrain(lessonName);
}

export function makeTakeoffPatternBrain(): PatternBrain | null {
  return makeLessonPatternBrain("takeoff");
}
