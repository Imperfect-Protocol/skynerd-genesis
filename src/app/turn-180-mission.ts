/**
 * Prototype mission -> waypoint -> execution tensor stack for the 180°
 * turns.
 *
 * MissionTensor sets a goal delta (signed heading delta ±180°), not a
 * lesson selector. WaypointTensor turns mission delta + current state
 * into a one-hot weight over execution slices (start/maintain/stop/
 * settle). ExecutionTensor holds the stacked execution slices (left
 * and right direction × waypoint) and applies only the selected slice
 * through the force-input servo.
 */
import { hashStable } from "../brain/core/hash.js";
import { PatternPolicy } from "../brain/learning/pattern-policy.js";
import { DEFAULT_TENSOR_MAP, type TensorMap }
  from "../brain/tensors/tensor-map.js";
import { observeLessonFrameFor, LiveLessonPatternBrain }
  from "./lesson-samples.js";
import { getLessonWeights } from "./weights-store.js";
import {
  SYLLABUS, elementIdOf, wrapPi, type Lesson,
} from "../learning/school.js";
import type { PatternBrain } from "../learning/school.js";

export type TurnDirection = "left" | "right";

export interface MissionGoalDelta {
  readonly direction: TurnDirection;
  /** Signed heading delta in the simulator heading convention. */
  readonly headingDelta: number;
  readonly vsDelta: number;
  readonly speedDelta: number;
  readonly bankTarget: number;
}

export type TurnWaypoint = "start" | "maintain" | "stop" | "settle";

export const TURN_WAYPOINTS: readonly TurnWaypoint[] = [
  "start", "maintain", "stop", "settle",
];

export class MissionTensor {
  static turn180(direction: TurnDirection): MissionGoalDelta {
    const sign = direction === "left" ? -1 : 1;
    return {
      direction,
      headingDelta: sign * SYLLABUS.turnAmount,
      vsDelta: 0.0,
      speedDelta: 0.0,
      bankTarget: sign * SYLLABUS.bankTurn,
    };
  }
}

export class WaypointTensor {
  private waypoint = 0;

  reset(): void {
    this.waypoint = 0;
  }

  get index(): number {
    return this.waypoint;
  }

  /** Produce a one-hot weight vector over the 8 execution slices
   *  (left/right × start/maintain/stop/settle). */
  select(mission: MissionGoalDelta,
         state: { readonly remaining: number; readonly bank: number }):
    { waypoint: number; weights: number[] } {
    const remaining = Math.abs(state.remaining);
    const bank = Math.abs(state.bank);
    const bankTarget = Math.abs(mission.bankTarget);
    if (this.waypoint === 0 && bank >= 0.95 * bankTarget) {
      this.waypoint = 1;
    }
    if (this.waypoint === 1 && remaining <= SYLLABUS.turnLeadOut) {
      this.waypoint = 2;
    }
    if (this.waypoint === 2 && remaining <= 0.014 && bank <= 0.022) {
      this.waypoint = 3;
    }
    const weights = new Array<number>(8).fill(0.0);
    const directionOffset = mission.direction === "left" ? 0 : 4;
    weights[directionOffset + this.waypoint] = 1.0;
    return { waypoint: this.waypoint, weights };
  }
}

/** Build the 8-slice execution tensor from the two direction-specific
 *  turn policies (left/right × roll-in, turn, roll-out, settle). */
export function stackTurn180ExecutionTensor(
  map: TensorMap = DEFAULT_TENSOR_MAP,
): PatternPolicy | null {
  const left = getLessonWeights("turn_left_180");
  const right = getLessonWeights("turn_right_180");
  if (left === null || right === null) {
    return null;
  }
  const mapHash = hashStable(map.config);
  for (const checkpoint of [left, right]) {
    if (checkpoint.mapHash !== undefined && checkpoint.mapHash !== mapHash) {
      return null;
    }
  }
  const sliceElements = [
    elementIdOf("roll in"), elementIdOf("turn"),
    elementIdOf("roll out"), elementIdOf("settle"),
  ];
  const weights: number[][] = [];
  const biases: number[][] = [];
  for (const checkpoint of [left, right]) {
    const snapshot = checkpoint.snapshot;
    if (snapshot.inputSize !== left.snapshot.inputSize
        || snapshot.outputSize !== 4
        || snapshot.elementCount !== 21) {
      return null;
    }
    for (const element of sliceElements) {
      weights.push([...snapshot.weights[element]]);
      biases.push([...snapshot.biases[element]]);
    }
  }
  return PatternPolicy.fromSnapshot({
    version: "pattern-policy/1",
    inputSize: left.snapshot.inputSize,
    outputSize: 4,
    elementCount: 8,
    weights,
    biases,
  });
}

export interface Turn180MissionBrain extends PatternBrain {
  readonly mission: MissionGoalDelta;
  readonly waypoint: WaypointTensor;
  readonly sliceCount: number;
}

export function makeTurn180MissionBrain(lesson: Lesson,
                                        map: TensorMap = DEFAULT_TENSOR_MAP):
  Turn180MissionBrain | null {
  const direction: TurnDirection | null =
    lesson.name === "turn_left_180" ? "left"
      : lesson.name === "turn_right_180" ? "right" : null;
  if (direction === null) {
    return null;
  }
  const policy = stackTurn180ExecutionTensor(map);
  if (policy === null) {
    return null;
  }
  const mission = MissionTensor.turn180(direction);
  const waypoint = new WaypointTensor();
  const live = new LiveLessonPatternBrain(map, policy);
  let startHeading: number | null = null;
  return {
    mission,
    waypoint,
    sliceCount: 8,
    reset(initial) {
      live.reset(initial);
      waypoint.reset();
      startHeading = null;
    },
    predict(tick, aircraft, world, cursor, controlsBefore, dt) {
      const body = aircraft.body;
      const readings = cursor.readings(body);
      const [forward] = body.bodyAxes;
      const heading = Math.atan2(forward.y, forward.x);
      if (startHeading === null) {
        startHeading = heading;
      }
      const targetHeading = wrapPi(startHeading + mission.headingDelta);
      const remaining = wrapPi(targetHeading - heading);
      const selection = waypoint.select(mission, {
        remaining, bank: readings.bank,
      });
      const phaseIndex = Math.min(selection.waypoint, lesson.phases.length - 1);
      const phase = lesson.phases[phaseIndex];
      cursor.turnDirection = direction === "left" ? -1 : 1;
      const pattern = phase.pattern(readings, cursor);
      const sliceId = (direction === "left" ? 0 : 4) + phaseIndex;
      const frame = observeLessonFrameFor(aircraft, world,
        `turn-180-${direction}`, tick, dt);
      const observation = live.observeWithPattern(tick, frame, cursor,
        body, controlsBefore, pattern, sliceId);
      const prediction = live.predictObserved(observation, controlsBefore, dt);
      return { controls: prediction.controls, elementId: phase.elementId };
    },
  };
}
