/** App-layer adapter that loads a preloaded lesson weights CSV and
 *  exposes it as the school's PatternBrain (the AI line on the control
 *  chart, and the AI's controls when it flies). */
import { hashStable } from "../brain/core/hash.js";
import { PatternPolicy }
  from "../brain/learning/pattern-policy.js";
import { DEFAULT_TENSOR_MAP }
  from "../brain/tensors/tensor-map.js";
import { LiveLessonPatternBrain } from "./lesson-samples.js";
import { getLessonWeights } from "./weights-store.js";
import { makeTurn180MissionBrain } from "./turn-180-mission.js";
import { makeRecoveryMissionBrain } from "./recovery-mission.js";
import type { Lesson, PatternBrain } from "../learning/school.js";

export function makeLessonPatternBrain(lessonName: string,
                                       lesson?: Lesson):
  PatternBrain | null {
  if (lesson !== undefined
      && (lessonName === "turn_left_180"
        || lessonName === "turn_right_180")) {
    const missionBrain = makeTurn180MissionBrain(lesson);
    if (missionBrain !== null) {
      return missionBrain;
    }
  }
  if (lesson !== undefined
      && (lessonName === "stall_recovery"
        || lessonName === "spin_recovery_left"
        || lessonName === "spin_recovery_right")) {
    const recoveryBrain = makeRecoveryMissionBrain(lesson);
    if (recoveryBrain !== null) {
      return recoveryBrain;
    }
  }
  const checkpoint = getLessonWeights(lessonName);
  if (checkpoint === null
      || (checkpoint.mapHash !== undefined
        && checkpoint.mapHash !== hashStable(DEFAULT_TENSOR_MAP.config))) {
    return null;
  }
  let policy: PatternPolicy;
  try {
    policy = PatternPolicy.fromSnapshot(checkpoint.snapshot);
  } catch {
    return null;
  }
  const brain = new LiveLessonPatternBrain(DEFAULT_TENSOR_MAP, policy);
  return {
    reset: (initial) => brain.reset(initial),
    predict: (tick, aircraft, world, cursor, controlsBefore, dt) =>
      brain.predictLive(tick, aircraft, world, cursor, controlsBefore, dt),
  };
}

export function makeTakeoffPatternBrain(): PatternBrain | null {
  return makeLessonPatternBrain("takeoff");
}
