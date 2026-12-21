/**
 * Mission -> waypoint -> execution + IntuitionTensor for stall and spin
 * recovery.
 *
 * MissionTensor sets recovery goal deltas (return to level flight at the
 * start altitude/heading). WaypointTensor exposes the current recovery
 * element and whether an anomaly is intentionally part of the mission
 * (stall entry / spin demonstration). ExecutionTensor applies the trained
 * recovery slice. IntuitionTensor watches EnergyTensor + mission +
 * waypoint and modifies the execution raw demand when an unwanted
 * stall/spin persists during a recovery waypoint.
 */
import { hashStable } from "../brain/core/hash.js";
import { PatternPolicy } from "../brain/learning/pattern-policy.js";
import { DEFAULT_TENSOR_MAP, type TensorMap }
  from "../brain/tensors/tensor-map.js";
import { EnergyTensor } from "../brain/tensors/energy.js";
import {
  DEPARTURE_STATE_LABELS, ENERGY_TREND_LABELS, STALL_MARGIN_LABELS,
} from "../brain/tensors/energy.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId, axisId } from "../brain/core/ids.js";
import {
  LiveLessonPatternBrain, observeLessonFrameFor,
} from "./lesson-samples.js";
import { getLessonWeights } from "./weights-store.js";
import { SYLLABUS, type Lesson, type PatternBrain }
  from "../learning/school.js";

export type RecoveryKind = "stall" | "spin_left" | "spin_right";

export interface RecoveryMissionGoal {
  readonly kind: RecoveryKind;
  readonly headingDelta: number;
  readonly altitudeDelta: number;
  readonly vsDelta: number;
  readonly speedDelta: number;
}

export class RecoveryMissionTensor {
  static recovery(kind: RecoveryKind): RecoveryMissionGoal {
    return {
      kind,
      headingDelta: 0.0,
      altitudeDelta: 0.0,
      vsDelta: 0.0,
      speedDelta: 0.0,
    };
  }
}

export class RecoveryWaypointTensor {
  readonly sliceCount = 8;

  select(mission: RecoveryMissionGoal, phaseIndex: number,
         phaseName: string): {
    weights: number[];
    expectedAnomaly: boolean;
  } {
    const weights = new Array<number>(this.sliceCount).fill(0.0);
    weights[Math.min(phaseIndex, this.sliceCount - 1)] = 1.0;
    const expected = mission.kind === "stall"
      ? ["stall entry", "wait", "break"].includes(phaseName)
      : ["stall entry", "wait", "drop wing", "spin"].includes(phaseName);
    return { weights, expectedAnomaly: expected };
  }
}

export interface RecoveryIntuitionState {
  readonly stall: boolean;
  readonly spin: boolean;
  readonly anomaly: boolean;
  readonly expectedAnomaly: boolean;
  readonly correctionWanted: boolean;
  readonly stallClass: string;
  readonly departureClass: string;
  readonly energyTrend: string;
}

export class RecoveryIntuitionTensor {
  private energy = new EnergyTensor(DEFAULT_PROFILE);

  reset(): void {
    this.energy = new EnergyTensor(DEFAULT_PROFILE);
  }

  observe(aircraft: Parameters<typeof observeAircraft>[0],
          world: Parameters<typeof observeAircraft>[1],
          tick: number, dt: number,
          mission: RecoveryMissionGoal, phaseName: string,
          expectedAnomaly: boolean): RecoveryIntuitionState {
    const frame = observeAircraft(aircraft, world,
      episodeId("recovery-intuition"),
      frameId(`recovery-intuition-${tick}`), tick, dt,
      { syntheticAerodynamicChannels: true });
    const energy = this.energy.observe(frame,
      frameId(`recovery-intuition-${tick}:energy`));
    const stallAct = energy.activation(axisId("StallMargin"));
    const departureAct = energy.activation(axisId("DepartureState"));
    const trendAct = energy.activation(axisId("EnergyTrend"));
    const stallKnown = stallAct.valid && !stallAct.isUnknown();
    const departureKnown = departureAct.valid && !departureAct.isUnknown();
    const stall = stallKnown && [3, 4, 5].includes(stallAct.dominant);
    const spin = departureKnown
      && [1, 2, 3, 4].includes(departureAct.dominant);
    const anomaly = stall || spin;
    const correctionWanted = anomaly && !expectedAnomaly;
    return {
      stall, spin, anomaly, expectedAnomaly, correctionWanted,
      stallClass: stallKnown
        ? STALL_MARGIN_LABELS[stallAct.dominant] ?? "unknown" : "unknown",
      departureClass: departureKnown
        ? DEPARTURE_STATE_LABELS[departureAct.dominant] ?? "unknown"
        : "unknown",
      energyTrend: trendAct.valid && !trendAct.isUnknown()
        ? ENERGY_TREND_LABELS[trendAct.dominant] ?? "unknown" : "unknown",
    };
  }

  /** Modify the raw execution demand when an unwanted anomaly is active.
   *  Returns true when the intuition override was applied. */
  modify(mission: RecoveryMissionGoal, state: RecoveryIntuitionState,
         phaseName: string, readings: { readonly rateR: number },
         raw: Float64Array): boolean {
    if (!state.correctionWanted) {
      return false;
    }
    if (state.spin) {
      // Opposite rudder stops the rotation; push/neutral elevator
      // unloads the wing while the spin is still active.
      raw[0] = 0.0;
      raw[1] = Math.min(raw[1], state.stall ? -0.12 : 0.0);
      raw[2] = Math.max(-0.35, Math.min(0.35, -0.5 * readings.rateR));
      if (phaseName !== "climb" && phaseName !== "level off") {
        raw[3] = Math.min(raw[3], 0.1);
      }
      return true;
    }
    // Stall recovery: push the nose down; add power in the climb/level
    // recovery phases (the push phase already carries idle throttle).
    raw[1] = Math.min(raw[1], -0.2);
    if (phaseName === "climb" || phaseName === "level off") {
      raw[3] = 1.0;
    }
    return true;
  }
}

export interface RecoveryMissionBrain extends PatternBrain {
  readonly mission: RecoveryMissionGoal;
  readonly waypoint: RecoveryWaypointTensor;
  readonly intuition: RecoveryIntuitionTensor;
  readonly lastIntuition: RecoveryIntuitionState | null;
}

export function makeRecoveryMissionBrain(
  lesson: Lesson, map: TensorMap = DEFAULT_TENSOR_MAP,
): RecoveryMissionBrain | null {
  const kind: RecoveryKind | null =
    lesson.name === "stall_recovery" ? "stall"
      : lesson.name === "spin_recovery_left" ? "spin_left"
        : lesson.name === "spin_recovery_right" ? "spin_right" : null;
  if (kind === null) {
    return null;
  }
  const checkpoint = getLessonWeights(lesson.name);
  if (checkpoint === null
      || (checkpoint.mapHash !== undefined
        && checkpoint.mapHash !== hashStable(map.config))) {
    return null;
  }
  let policy: PatternPolicy;
  try {
    policy = PatternPolicy.fromSnapshot(checkpoint.snapshot);
  } catch {
    return null;
  }
  const mission = RecoveryMissionTensor.recovery(kind);
  const waypoint = new RecoveryWaypointTensor();
  const intuition = new RecoveryIntuitionTensor();
  const live = new LiveLessonPatternBrain(map, policy);
  let lastIntuition: RecoveryIntuitionState | null = null;
  return {
    mission, waypoint, intuition,
    get lastIntuition() { return lastIntuition; },
    reset(initial) {
      live.reset(initial);
      intuition.reset();
      lastIntuition = null;
    },
    predict(tick, aircraft, world, cursor, controlsBefore, dt) {
      const phase = cursor.current;
      const readings = cursor.readings(aircraft.body);
      const selected = waypoint.select(mission, cursor.index, phase.name);
      const state = intuition.observe(aircraft, world, tick, dt,
        mission, phase.name, selected.expectedAnomaly);
      lastIntuition = state;
      const pattern = phase.pattern(readings, cursor);
      const frame = observeLessonFrameFor(aircraft, world,
        `recovery-${kind}`, tick, dt);
      const observation = live.observeWithPattern(tick, frame, cursor,
        aircraft.body, controlsBefore, pattern, phase.elementId);
      const prediction = live.predictObserved(observation, controlsBefore,
        dt, (raw) => {
          intuition.modify(mission, state, phase.name, readings, raw);
        });
      return { controls: prediction.controls, elementId: phase.elementId };
    },
  };
}
