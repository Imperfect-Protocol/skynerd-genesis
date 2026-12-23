/**
 * Deterministic instructor training conditions.
 *
 * Each condition is a C172-bounded wind/gust scenario: total wind <= 20 kt,
 * gust delta <= 9 kt (enforced by GustField). The same seed and condition
 * always replay identically, so the trainer and the verification tool can
 * demonstrate and audit the exact same flights.
 */
import {
  deriveGustSeed, makeWindScenario, type WindScenario,
} from "../physics/gusts.js";

export interface TrainingCondition {
  readonly name: string;
  readonly baseWindKts: readonly [number, number, number];
  readonly gustKts: number;
  readonly alphaGustRad: number;
}

export const TRAINING_CONDITIONS: Readonly<Record<
  string, readonly TrainingCondition[]
>> = {
  takeoff: [
    { name: "crosswind-left", baseWindKts: [0, 10, 0],
      gustKts: 5, alphaGustRad: 0.016 },
    { name: "crosswind-right", baseWindKts: [0, -10, 0],
      gustKts: 5, alphaGustRad: 0.016 },
    { name: "gusty-headwind", baseWindKts: [-4, 0, 0],
      gustKts: 6, alphaGustRad: 0.015 },
  ],
  level_cruise: [
    { name: "steady-headwind", baseWindKts: [-15, 0, 0],
      gustKts: 3, alphaGustRad: 0.012 },
    { name: "steady-crosswind", baseWindKts: [0, 14, 0],
      gustKts: 4, alphaGustRad: 0.015 },
    { name: "gusty", baseWindKts: [-5, 0, 0],
      gustKts: 9, alphaGustRad: 0.025 },
    { name: "air-gap-downdraft", baseWindKts: [0, 0, -2],
      gustKts: 5, alphaGustRad: 0.015 },
  ],
  climb_to_5000: [
    { name: "gusty-headwind", baseWindKts: [-6, 0, 0],
      gustKts: 9, alphaGustRad: 0.022 },
    { name: "air-gap-downdraft", baseWindKts: [0, 0, -2],
      gustKts: 5, alphaGustRad: 0.015 },
  ],
  descend_to_1000: [
    { name: "gusty-crosswind", baseWindKts: [0, 6, 0],
      gustKts: 8, alphaGustRad: 0.02 },
  ],
  turn_left_180: [
    { name: "gusty-turn", baseWindKts: [0, 0, 0],
      gustKts: 9, alphaGustRad: 0.02 },
  ],
  turn_right_180: [
    { name: "gusty-turn", baseWindKts: [0, 0, 0],
      gustKts: 9, alphaGustRad: 0.02 },
  ],
  climbing_turn_left_180: [
    { name: "gusty-turn", baseWindKts: [-3, 0, 0],
      gustKts: 6, alphaGustRad: 0.016 },
  ],
  climbing_turn_right_180: [
    { name: "gusty-turn", baseWindKts: [-3, 0, 0],
      gustKts: 6, alphaGustRad: 0.016 },
  ],
  descending_turn_left_180: [
    { name: "windy-turn", baseWindKts: [0, 6, 0],
      gustKts: 7, alphaGustRad: 0.02 },
  ],
  descending_turn_right_180: [
    { name: "windy-turn", baseWindKts: [0, 6, 0],
      gustKts: 7, alphaGustRad: 0.02 },
  ],
  steep_turn_left_180: [
    { name: "gusty-steep", baseWindKts: [0, 0, 0],
      gustKts: 4, alphaGustRad: 0.012 },
  ],
  steep_turn_right_180: [
    { name: "gusty-steep", baseWindKts: [0, 0, 0],
      gustKts: 4, alphaGustRad: 0.012 },
  ],
  stall_recovery: [
    { name: "gusty-stall", baseWindKts: [0, 0, 0],
      gustKts: 2, alphaGustRad: 0.008 },
  ],
  spin_recovery_left: [
    { name: "gusty-spin", baseWindKts: [0, 2, 0],
      gustKts: 2, alphaGustRad: 0.006 },
  ],
  spin_recovery_right: [
    { name: "gusty-spin", baseWindKts: [0, -2, 0],
      gustKts: 2, alphaGustRad: 0.006 },
  ],
};

export function conditionsForLesson(lessonName: string):
  readonly TrainingCondition[] {
  return TRAINING_CONDITIONS[lessonName] ?? [];
}

export function windScenarioForCondition(
  condition: TrainingCondition,
): WindScenario {
  return makeWindScenario(condition.name, condition.baseWindKts,
    condition.gustKts, condition.alphaGustRad);
}

export function scenarioGustSeed(baseSeed: number, lessonName: string,
                                 conditionName: string): number {
  return deriveGustSeed(baseSeed, `${lessonName}:${conditionName}`);
}

/** Deterministic held-out verification seed derived from the recorded
 *  training seed but never used for any instructor-flown training run. */
export function verificationSeedFor(trainingSeed: number): number {
  return deriveGustSeed(trainingSeed, "held-out-verification-v1");
}

/** All lesson/condition pairs for the deterministic replay audit. */
export function allTrainingScenarios(): Array<{
  readonly lessonName: string;
  readonly condition: TrainingCondition;
}> {
  const out: Array<{ lessonName: string; condition: TrainingCondition }> = [];
  for (const [lessonName, conditions] of Object.entries(TRAINING_CONDITIONS)) {
    for (const condition of conditions) {
      out.push({ lessonName, condition });
    }
  }
  return out;
}
