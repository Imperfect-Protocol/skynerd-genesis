/**
 * Mission-aware IntuitionTensor for stall and spin recovery.
 *
 * Recovery is NOT a mission. The mission layer continues to fly the
 * current mission goal deltas (e.g. hold heading/altitude/speed). The
 * IntuitionTensor is a continuous modifier layered over execution: it
 * detects an unwanted EnergyTensor anomaly, raises a smooth override
 * weight, and blends recovery demand over the mission execution. When
 * the danger clears the weight decays gradually back to zero, so the
 * underlying mission execution resumes continuously.
 *
 * The gate signals (`expectedAnomaly`, `spinEstablished`, `spinCleared`)
 * are outputs of a trained linear pattern network loaded from
 * `weights/spin-left-intuition-gate.csv`, not hand-written boolean rules.
 * The waypoint script only consumes those network outputs to sequence
 * the mission.
 */
import { hashStable } from "../brain/core/hash.js";
import {
  PatternPolicy, type PatternPolicySnapshot,
} from "../brain/learning/pattern-policy.js";
import { DEFAULT_TENSOR_MAP, type TensorMap }
  from "../brain/tensors/tensor-map.js";
import {
  EnergyTensor, DEPARTURE_STATE_LABELS, ENERGY_TREND_LABELS,
  PROPULSIVE_MARGIN_LABELS, STALL_MARGIN_LABELS,
  WING_ASYMMETRY_LABELS,
} from "../brain/tensors/energy.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId, axisId, type AxisId }
  from "../brain/core/ids.js";
import type { TensorFrame } from "../brain/core/tensor.js";
import type { SensorFrame } from "../brain/adapters/sensor-frame.js";
import {
  LiveLessonPatternBrain, observeLessonFrameFor,
} from "./lesson-samples.js";
import { getIntuitionGateWeights, getLessonWeights } from "./weights-store.js";
import {
  ELEMENT_VOCABULARY, wrapPi, type Lesson, type PatternBrain,
} from "../learning/school.js";

export type RecoveryKind = "stall" | "spin_left" | "spin_right";

/** Generic mission goal deltas. Recovery is a modifier, not a mission. */
export interface MissionGoalDelta {
  readonly headingDelta: number;
  readonly altitudeDelta: number;
  readonly vsDelta: number;
  readonly speedDelta: number;
}

export class MissionTensor {
  /** Generic mission goal deltas. A mission can include an intentional
   *  anomaly (e.g. cause a spin) and still carry a normal navigation
   *  goal (e.g. then fly NW 270) in these deltas. */
  static goal(delta: Partial<MissionGoalDelta> = {}): MissionGoalDelta {
    return {
      headingDelta: delta.headingDelta ?? 0.0,
      altitudeDelta: delta.altitudeDelta ?? 0.0,
      vsDelta: delta.vsDelta ?? 0.0,
      speedDelta: delta.speedDelta ?? 0.0,
    };
  }

  /** Fly straight ahead: hold the current heading/altitude/speed. */
  static holdStraight(): MissionGoalDelta {
    return MissionTensor.goal();
  }
}

export type SpinLeftWaypoint =
  | "fly_north" | "cause_spin" | "recover_spin" | "reach_3000" | "fly_west";

export const SPIN_LEFT_WAYPOINTS: readonly SpinLeftWaypoint[] = [
  "fly_north", "cause_spin", "recover_spin", "reach_3000", "fly_west",
];

export const INTUITION_GATE_OUTPUT_LABELS = [
  "expectedAnomaly", "spinEstablished", "spinCleared",
] as const;
export const INTUITION_GATE_OUTPUT_SIZE = INTUITION_GATE_OUTPUT_LABELS.length;

interface EnergyFeatureSpec {
  readonly axis: AxisId;
  readonly size: number;
}

const ENERGY_FEATURE_SPECS: readonly EnergyFeatureSpec[] = [
  { axis: axisId("StallMargin"), size: STALL_MARGIN_LABELS.length },
  { axis: axisId("DepartureState"), size: DEPARTURE_STATE_LABELS.length },
  { axis: axisId("EnergyTrend"), size: ENERGY_TREND_LABELS.length },
  { axis: axisId("WingAsymmetry"), size: WING_ASYMMETRY_LABELS.length },
  { axis: axisId("PropulsiveMargin"), size: PROPULSIVE_MARGIN_LABELS.length },
];

const FLIGHT_FEATURE_COUNT = 16;
const MISSION_FEATURE_COUNT = 4;

export const INTUITION_GATE_CONTEXT_COUNT =
  SPIN_LEFT_WAYPOINTS.length + ELEMENT_VOCABULARY.length;

export const INTUITION_GATE_INPUT_SIZE =
  ENERGY_FEATURE_SPECS.reduce((sum, spec) => sum + spec.size, 0)
  + FLIGHT_FEATURE_COUNT + MISSION_FEATURE_COUNT;

export interface IntuitionGateOutputs {
  readonly expectedAnomaly: number;
  readonly spinEstablished: number;
  readonly spinCleared: number;
}

const ZERO_GATE_OUTPUTS: IntuitionGateOutputs = {
  expectedAnomaly: 0.0,
  spinEstablished: 0.0,
  spinCleared: 0.0,
};

export interface IntuitionGateContext {
  /** Lesson phase id (`ELEMENT_VOCABULARY` index). */
  readonly phaseId?: number;
  /** Mission waypoint index (`SPIN_LEFT_WAYPOINTS` index). */
  readonly waypoint?: number;
}

export interface IntuitionGateInput {
  readonly frame: SensorFrame;
  readonly energy: TensorFrame;
  readonly mission: MissionGoalDelta;
  readonly context: IntuitionGateContext;
}

function bounded(value: number, scale: number): number {
  if (!Number.isFinite(value) || scale === 0) {
    return 0.0;
  }
  return Math.max(-2.0, Math.min(2.0, value / scale));
}

function frameValue(frame: SensorFrame, name: string): number {
  const reading = frame.get(name);
  return reading !== undefined && reading.valid
    && Number.isFinite(reading.value) ? reading.value : 0.0;
}

/** Feature vector for the trained Intuition gate network. */
export function buildIntuitionGateFeatures(
  input: IntuitionGateInput,
): number[] {
  const features: number[] = [];
  for (const spec of ENERGY_FEATURE_SPECS) {
    const activation = input.energy.activation(spec.axis);
    for (let index = 0; index < spec.size; index++) {
      features.push(activation.values[index] ?? 0.0);
    }
  }
  const frame = input.frame;
  features.push(
    bounded(frameValue(frame, "airspeed"), 40.0),
    bounded(frameValue(frame, "vertical_speed"), 8.0),
    bounded(frameValue(frame, "altitude"), 2000.0),
    Math.sin(frameValue(frame, "heading")),
    Math.cos(frameValue(frame, "heading")),
    bounded(frameValue(frame, "pitch"), 0.35),
    bounded(frameValue(frame, "bank"), 0.7),
    bounded(frameValue(frame, "roll_rate"), 2.0),
    bounded(frameValue(frame, "yaw_rate"), 2.0),
    bounded(Math.abs(frameValue(frame, "roll_rate")), 2.0),
    bounded(Math.abs(frameValue(frame, "yaw_rate")), 2.0),
    bounded(Math.abs(frameValue(frame, "bank")), 0.7),
    bounded(frameValue(frame, "aoa"), 0.35),
    bounded(frameValue(frame, "sideslip"), 0.15),
    bounded(frameValue(frame, "load_factor"), 3.5),
    frameValue(frame, "throttle_position"),
  );
  features.push(
    bounded(input.mission.headingDelta, Math.PI),
    bounded(input.mission.altitudeDelta, 2000.0),
    bounded(input.mission.vsDelta, 8.0),
    bounded(input.mission.speedDelta, 40.0),
  );
  return features;
}

function contextBank(context: IntuitionGateContext): number {
  if (context.waypoint !== undefined) {
    return Math.max(0, Math.min(SPIN_LEFT_WAYPOINTS.length - 1,
      Math.floor(context.waypoint)));
  }
  const phaseId = Math.max(0, Math.min(ELEMENT_VOCABULARY.length - 1,
    Math.floor(context.phaseId ?? 0)));
  return SPIN_LEFT_WAYPOINTS.length + phaseId;
}

function clampProbability(value: number): number {
  return Math.max(0.0, Math.min(1.0,
    Number.isFinite(value) ? value : 0.0));
}

/** Trained gate network: mission/flight/energy context -> learned
 *  `expectedAnomaly`, `spinEstablished`, and `spinCleared` outputs. */
export class IntuitionGateTensor {
  private constructor(private readonly policy: PatternPolicy) {}

  static fromWeights(): IntuitionGateTensor | null {
    const checkpoint = getIntuitionGateWeights();
    if (checkpoint === null) {
      return null;
    }
    return IntuitionGateTensor.fromSnapshot(checkpoint.snapshot);
  }

  static fromSnapshot(snapshot: PatternPolicySnapshot):
    IntuitionGateTensor | null {
    if (snapshot.inputSize !== INTUITION_GATE_INPUT_SIZE
        || snapshot.outputSize !== INTUITION_GATE_OUTPUT_SIZE
        || snapshot.elementCount !== INTUITION_GATE_CONTEXT_COUNT) {
      return null;
    }
    try {
      return new IntuitionGateTensor(PatternPolicy.fromSnapshot(snapshot));
    } catch {
      return null;
    }
  }

  predict(input: IntuitionGateInput): IntuitionGateOutputs {
    const features = buildIntuitionGateFeatures(input);
    const raw = this.policy.predict(features, contextBank(input.context));
    return {
      expectedAnomaly: clampProbability(raw[0] ?? 0.0),
      spinEstablished: clampProbability(raw[1] ?? 0.0),
      spinCleared: clampProbability(raw[2] ?? 0.0),
    };
  }
}

export interface SpinLeftMissionObservation {
  readonly waypoint: SpinLeftWaypoint;
  readonly waypointIndex: number;
  readonly goal: MissionGoalDelta;
  readonly gate: IntuitionGateOutputs;
  readonly expectedAnomaly: boolean;
  readonly spinEstablished: boolean;
  readonly spinCleared: boolean;
}

/** Mission script example: fly north → cause a left spin → recover →
 *  reach 3000 ft → fly west. The cause_spin waypoint marks the anomaly
 *  as expected through the trained gate network; the script advances
 *  only on the network's learned spin-established / spin-cleared
 *  signals. */
export class SpinLeftMissionWaypointTensor {
  private index = 0;
  private energy = new EnergyTensor(DEFAULT_PROFILE);
  private readonly gate: IntuitionGateTensor | null;
  static readonly NORTH = Math.PI / 2;
  static readonly WEST = Math.PI;
  static readonly WEST_FROM_NORTH = Math.PI / 2;
  static readonly SPIN_ESTABLISHED_THRESHOLD = 0.5;
  static readonly SPIN_CLEARED_THRESHOLD = 0.5;

  constructor(gate: IntuitionGateTensor | null = IntuitionGateTensor.fromWeights()) {
    this.gate = gate;
  }

  reset(start: SpinLeftWaypoint = "fly_north"): void {
    const index = SPIN_LEFT_WAYPOINTS.indexOf(start);
    this.index = index < 0 ? 0 : index;
    this.energy = new EnergyTensor(DEFAULT_PROFILE);
  }

  get waypoint(): SpinLeftWaypoint {
    return SPIN_LEFT_WAYPOINTS[this.index];
  }

  get waypointIndex(): number {
    return this.index;
  }

  /** Mission goal deltas relative to the aircraft's CURRENT heading.
   *  The mission targets absolute NORTH / WEST, so if a spin leaves the
   *  nose pointing west, the underlying mission keeps correcting back
   *  toward its target instead of assuming the spin never moved it. */
  goal(currentHeading: number): MissionGoalDelta {
    const toNorth = wrapPi(
      SpinLeftMissionWaypointTensor.NORTH - currentHeading);
    const toWest = wrapPi(
      SpinLeftMissionWaypointTensor.WEST - currentHeading);
    switch (this.waypoint) {
      case "fly_north":
        return MissionTensor.goal({ headingDelta: toNorth });
      case "cause_spin":
        // The intentional anomaly temporarily suppresses mission
        // correction while the waypoint forces the departure.
        return MissionTensor.goal();
      case "recover_spin":
        // Mission intent stays alive underneath the survival override;
        // once Intuition releases, the plan corrects back to NORTH.
        return MissionTensor.goal({ headingDelta: toNorth });
      case "reach_3000":
        return MissionTensor.goal({
          headingDelta: toNorth,
          altitudeDelta: 0.0,
          vsDelta: 0.0,
        });
      case "fly_west":
        return MissionTensor.goal({ headingDelta: toWest });
    }
  }

  private predict(frame: SensorFrame, energy: TensorFrame,
                  currentHeading: number): IntuitionGateOutputs {
    return this.gate?.predict({
      frame,
      energy,
      mission: this.goal(currentHeading),
      context: { waypoint: this.index },
    }) ?? ZERO_GATE_OUTPUTS;
  }

  /** Observe the current aircraft state through EnergyTensor + the
   *  trained gate, advance the mission waypoint when the network's
   *  learned outputs cross their thresholds, and return the resulting
   *  mission state. */
  advance(aircraft: Parameters<typeof observeAircraft>[0],
          world: Parameters<typeof observeAircraft>[1],
          tick: number, dt: number): SpinLeftMissionObservation {
    const frame = observeAircraft(aircraft, world,
      episodeId("spin-left-mission"),
      frameId(`spin-left-mission-${tick}`), tick, dt,
      { syntheticAerodynamicChannels: true });
    const energy = this.energy.observe(frame,
      frameId(`spin-left-mission-${tick}:energy`));
    const [forward] = aircraft.body.bodyAxes;
    const heading = Math.atan2(forward.y, forward.x);
    let gate = this.predict(frame, energy, heading);
    let transitioned = false;
    const altitudeFt = aircraft.body.position.z * 3.28084;
    const vsMps = aircraft.body.velocity.z;
    switch (this.waypoint) {
      case "fly_north":
        if (Math.abs(heading - SpinLeftMissionWaypointTensor.NORTH) <= 0.1
            && altitudeFt >= 2950) {
          this.index = 1;
          transitioned = true;
        }
        break;
      case "cause_spin":
        if (gate.spinEstablished
            >= SpinLeftMissionWaypointTensor.SPIN_ESTABLISHED_THRESHOLD) {
          this.index = 2;
          transitioned = true;
        }
        break;
      case "recover_spin":
        if (gate.spinCleared
            >= SpinLeftMissionWaypointTensor.SPIN_CLEARED_THRESHOLD) {
          this.index = 3;
          transitioned = true;
        }
        break;
      case "reach_3000":
        if (altitudeFt >= 2950 && Math.abs(vsMps) < 0.5) {
          this.index = 4;
          transitioned = true;
        }
        break;
      case "fly_west":
        break;
    }
    if (transitioned) {
      gate = this.predict(frame, energy, heading);
    }
    return {
      waypoint: this.waypoint,
      waypointIndex: this.index,
      goal: this.goal(heading),
      gate,
      expectedAnomaly: gate.expectedAnomaly >= 0.5,
      spinEstablished: gate.spinEstablished >= 0.5,
      spinCleared: gate.spinCleared >= 0.5,
    };
  }
}

export class IntuitionContextTensor {
  readonly sliceCount = 8;

  /** Select the current execution slice. The anomaly-expectation gate
   *  comes from the trained IntuitionGateTensor, not this selector. */
  select(phaseIndex: number, phaseId: number): {
    weights: number[];
    phaseId: number;
  } {
    const weights = new Array<number>(this.sliceCount).fill(0.0);
    weights[Math.min(phaseIndex, this.sliceCount - 1)] = 1.0;
    return { weights, phaseId };
  }
}

export interface RecoveryIntuitionState {
  readonly stall: boolean;
  readonly spin: boolean;
  readonly anomaly: boolean;
  readonly expectedAnomaly: boolean;
  readonly expectedAnomalyProbability: number;
  readonly spinEstablished: boolean;
  readonly spinEstablishedProbability: number;
  readonly spinCleared: boolean;
  readonly spinClearedProbability: number;
  readonly correctionWanted: boolean;
  /** Continuous EnergyTensor danger score in [0, 1]. */
  readonly danger: number;
  /** Smooth override weight: rises on danger, decays gradually after. */
  readonly overrideWeight: number;
  readonly stallClass: string;
  readonly departureClass: string;
  readonly energyTrend: string;
}

export interface IntuitionTiming {
  /** Time constant for raising the override (fast). */
  readonly attackTauS: number;
  /** Time constant for releasing the override (slow/blended). */
  readonly releaseTauS: number;
}

/** Two-brain arbitration: the mission brain proposes the plan-following
 *  raw demand, the Intuition (survival) brain proposes its survival raw
 *  demand, and the arbiter cross-fades them by the continuous override
 *  weight. The mission brain is never replaced; it keeps running
 *  underneath and resumes as the override weight decays. */
export class TwoBrainArbiter {
  static blend(missionRaw: ArrayLike<number>,
               survivalRaw: ArrayLike<number>,
               overrideWeight: number): Float64Array {
    const weight = Math.max(0.0, Math.min(1.0,
      Number.isFinite(overrideWeight) ? overrideWeight : 0.0));
    const out = new Float64Array(missionRaw.length);
    for (let channel = 0; channel < out.length; channel++) {
      out[channel] = (missionRaw[channel] ?? 0.0) * (1.0 - weight)
        + (survivalRaw[channel] ?? 0.0) * weight;
    }
    return out;
  }
}

/** The Intuition tensor is the second brain: it watches mission intent
 *  through the trained gate and proposes survival demand. It is not a
 *  mission planner and never replaces the mission brain. */
export class RecoveryIntuitionTensor {
  private energy = new EnergyTensor(DEFAULT_PROFILE);
  private overrideWeight = 0.0;
  readonly timing: IntuitionTiming = {
    attackTauS: 0.05,
    releaseTauS: 1.2,
  };

  constructor(private readonly gate: IntuitionGateTensor | null = null) {}

  reset(): void {
    this.energy = new EnergyTensor(DEFAULT_PROFILE);
    this.overrideWeight = 0.0;
  }

  observe(aircraft: Parameters<typeof observeAircraft>[0],
          world: Parameters<typeof observeAircraft>[1],
          tick: number, dt: number,
          mission: MissionGoalDelta,
          context: IntuitionGateContext): RecoveryIntuitionState {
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
    const stallDanger = stallKnown
      ? Math.min(1, (stallAct.values[3] ?? 0) + (stallAct.values[4] ?? 0)
        + (stallAct.values[5] ?? 0)) : 0;
    const spinDanger = departureKnown
      ? Math.min(1, (departureAct.values[1] ?? 0)
        + (departureAct.values[2] ?? 0)
        + (departureAct.values[3] ?? 0)
        + (departureAct.values[4] ?? 0)) : 0;
    const danger = Math.max(stallDanger, spinDanger);
    const gate = this.gate?.predict({ frame, energy, mission, context })
      ?? ZERO_GATE_OUTPUTS;
    const expectedAnomaly = gate.expectedAnomaly >= 0.5;
    const anomaly = stall || spin;
    const correctionWanted = anomaly && !expectedAnomaly;
    const target = correctionWanted ? danger : 0.0;
    const tau = target > this.overrideWeight
      ? this.timing.attackTauS : this.timing.releaseTauS;
    const blend = 1.0 - Math.exp(-Math.max(0, dt) / tau);
    this.overrideWeight += (target - this.overrideWeight) * blend;
    if (this.overrideWeight < 1e-5) {
      this.overrideWeight = 0.0;
    }
    return {
      stall, spin, anomaly, expectedAnomaly,
      expectedAnomalyProbability: gate.expectedAnomaly,
      spinEstablished: gate.spinEstablished >= 0.5,
      spinEstablishedProbability: gate.spinEstablished,
      spinCleared: gate.spinCleared >= 0.5,
      spinClearedProbability: gate.spinCleared,
      correctionWanted,
      danger,
      overrideWeight: this.overrideWeight,
      stallClass: stallKnown
        ? STALL_MARGIN_LABELS[stallAct.dominant] ?? "unknown" : "unknown",
      departureClass: departureKnown
        ? DEPARTURE_STATE_LABELS[departureAct.dominant] ?? "unknown"
        : "unknown",
      energyTrend: trendAct.valid && !trendAct.isUnknown()
        ? ENERGY_TREND_LABELS[trendAct.dominant] ?? "unknown" : "unknown",
    };
  }

  /** The survival brain's own proposal, given what the mission brain is
   *  currently asking for. Channels the survival brain does not need to
   *  fight over stay aligned with the plan. */
  survivalDemand(missionRaw: ArrayLike<number>,
                 state: RecoveryIntuitionState,
                 phaseName: string,
                 readings: { readonly rateR: number }): Float64Array {
    const base = Float64Array.from(missionRaw);
    const survival = Float64Array.from(base);
    if (state.spin) {
      survival[0] = 0.0;
      survival[1] = Math.min(base[1], state.stall ? -0.12 : 0.0);
      survival[2] = Math.max(-0.35, Math.min(0.35,
        -0.5 * readings.rateR));
      if (phaseName !== "climb" && phaseName !== "level off") {
        survival[3] = Math.min(base[3], 0.1);
      }
    } else if (state.stall) {
      survival[1] = Math.min(base[1], -0.2);
      if (phaseName === "climb" || phaseName === "level off") {
        survival[3] = 1.0;
      }
    }
    return survival;
  }

  /** Arbitrate the mission brain's plan demand against the survival
   *  brain's demand using the smooth override weight. Mission execution
   *  is never replaced; it is continuously cross-faded with survival. */
  modify(mission: MissionGoalDelta, state: RecoveryIntuitionState,
         phaseName: string, readings: { readonly rateR: number },
         raw: Float64Array): boolean {
    const weight = state.overrideWeight;
    if (weight <= 0) {
      return false;
    }
    const missionRaw = Float64Array.from(raw);
    const survivalRaw = this.survivalDemand(missionRaw, state,
      phaseName, readings);
    const blended = TwoBrainArbiter.blend(missionRaw, survivalRaw, weight);
    for (let channel = 0; channel < raw.length; channel++) {
      raw[channel] = blended[channel] ?? 0.0;
    }
    return weight > 0;
  }
}

/** Explicit alias for the second-brain role. */
export { RecoveryIntuitionTensor as IntuitionBrain };

export interface RecoveryIntuitionBrain extends PatternBrain {
  readonly mission: MissionGoalDelta;
  readonly waypoint: IntuitionContextTensor;
  readonly intuition: RecoveryIntuitionTensor;
  readonly lastIntuition: RecoveryIntuitionState | null;
}

export function makeRecoveryIntuitionBrain(
  lesson: Lesson, map: TensorMap = DEFAULT_TENSOR_MAP,
  mission: MissionGoalDelta = MissionTensor.holdStraight(),
): RecoveryIntuitionBrain | null {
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
  const gate = IntuitionGateTensor.fromWeights();
  if (gate === null) {
    return null;
  }
  let policy: PatternPolicy;
  try {
    policy = PatternPolicy.fromSnapshot(checkpoint.snapshot);
  } catch {
    return null;
  }
  // Two brains share the aircraft: the mission brain follows the plan
  // (trained execution policy + mission goal deltas), while the
  // Intuition brain watches for unwanted anomalies and proposes a
  // survival demand. The arbiter blends them continuously.
  const waypoint = new IntuitionContextTensor();
  const intuition = new RecoveryIntuitionTensor(gate);
  const missionBrain = new LiveLessonPatternBrain(map, policy);
  let lastIntuition: RecoveryIntuitionState | null = null;
  return {
    mission, waypoint, intuition,
    get lastIntuition() { return lastIntuition; },
    reset(initial) {
      missionBrain.reset(initial);
      intuition.reset();
      lastIntuition = null;
    },
    predict(tick, aircraft, world, cursor, controlsBefore, dt) {
      const phase = cursor.current;
      const readings = cursor.readings(aircraft.body);
      const selected = waypoint.select(cursor.index, phase.elementId);
      const state = intuition.observe(aircraft, world, tick, dt,
        mission, { phaseId: selected.phaseId });
      lastIntuition = state;
      const pattern = phase.pattern(readings, cursor);
      const frame = observeLessonFrameFor(aircraft, world,
        `recovery-${kind}`, tick, dt);
      const observation = missionBrain.observeWithPattern(tick, frame,
        cursor, aircraft.body, controlsBefore, pattern, phase.elementId);
      const prediction = missionBrain.predictObserved(observation,
        controlsBefore, dt, (raw) => {
          intuition.modify(mission, state, phase.name, readings, raw);
        });
      return { controls: prediction.controls, elementId: phase.elementId };
    },
  };
}

/** Backward-compatible alias. */
export const makeRecoveryMissionBrain = makeRecoveryIntuitionBrain;
