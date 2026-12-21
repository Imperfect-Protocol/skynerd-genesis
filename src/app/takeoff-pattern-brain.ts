/** App-layer adapter that loads the preloaded takeoff weights CSV and
 *  exposes it as the school's PatternBrain (the AI line on the control
 *  chart, and the AI's controls when it flies). */
import { hashStable } from "../brain/core/hash.js";
import { PatternPolicy }
  from "../brain/learning/pattern-policy.js";
import { DEFAULT_TENSOR_MAP }
  from "../brain/tensors/tensor-map.js";
import { LiveLessonPatternBrain } from "./lesson-samples.js";
import { getTakeoffWeights } from "./weights-store.js";
import type { PatternBrain } from "../learning/school.js";

export function makeTakeoffPatternBrain(): PatternBrain | null {
  const checkpoint = getTakeoffWeights();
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
