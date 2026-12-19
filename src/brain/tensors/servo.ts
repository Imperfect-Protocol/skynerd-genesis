/**
 * ServoTensor (M7): a deterministic supervisory policy. It maps the
 * AcceptedReference and perceived state to bounded simulated control
 * demands, translated through a non-learning baseline law. Learning is
 * off by default; no weights exist in this path.
 *
 * Independent output clamp + rate limit are applied here, outside any
 * plastic weights, and again by the simulator's own actuator slew.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type DecisionId, type FrameId, axisId, frameId, tensorId,
  modelVersion, TENSOR_IDS,
} from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile } from "../config/profile.js";
import { type AcceptedReference } from "../arbitration/action-arbiter.js";
import { softScalar } from "./encoding.js";
import { assembleFrame, confidenceSpec, confidenceActivation }
  from "./common.js";
import { SURFACE_LIMITS } from "../../physics/surfaces.js";
import { type LearnedServoMap } from "../learning/servo-map.js";

export const PITCH_DEMAND_LABELS = [
  "strong nose-down", "nose-down", "slight nose-down", "neutral",
  "slight nose-up", "nose-up", "strong nose-up",
] as const;
export const ROLL_DEMAND_LABELS = [
  "strong left", "left", "slight left", "neutral", "slight right",
  "right", "strong right",
] as const;
export const YAW_DEMAND_LABELS = [
  "strong left", "left", "neutral", "right", "strong right",
] as const;
export const POWER_DEMAND_LABELS = [
  "idle", "very low", "low", "cruise", "high", "very high", "full",
] as const;

const UNIT_7 = [-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1];
const UNIT_5 = [-1, -0.5, 0, 0.5, 1];
const POWER_7 = [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1];

export interface ServoInput {
  readonly tick: SimTick;
  readonly reference: AcceptedReference;
  readonly flight: TensorFrame;
  readonly energy: TensorFrame;
  readonly actuatorHealth?: {
    readonly trackingError?: number;
    readonly authority?: number;
  };
  /** Guarded learned bias — only present in sim_experiment mode. */
  readonly learned?: {
    readonly map: LearnedServoMap;
    readonly contextKeys: readonly string[];
  };
}

export interface ServoRequest {
  readonly tick: SimTick;
  readonly decisionId: DecisionId;
  readonly mode: string;
  readonly pitchDemand: number;    // [-1,1], + nose up
  readonly rollDemand: number;     // [-1,1], + right
  readonly yawDemand: number;      // [-1,1], + right
  readonly powerDemand: number;    // [0,1]
  readonly leverTargets: Float64Array;  // [aileron, elevator, rudder, throttle]
  readonly fallbackApplied: boolean;
  readonly frame: TensorFrame;
}

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

export class ServoTensor {
  readonly spec: TensorSpec;
  readonly pitchDemand: AxisSpec;
  readonly rollDemand: AxisSpec;
  readonly yawCoordinationDemand: AxisSpec;
  readonly powerDemand: AxisSpec;
  readonly confidence: AxisSpec;
  private previousTargets: Float64Array = new Float64Array([0, 0.02485, 0, 0.8]);

  constructor(readonly profile: AircraftProfile) {
    this.pitchDemand = new AxisSpec(axisId("PitchDemand"),
      PITCH_DEMAND_LABELS, "Categorical", "ValidityMask", "1");
    this.rollDemand = new AxisSpec(axisId("RollDemand"),
      ROLL_DEMAND_LABELS, "Categorical", "ValidityMask", "1");
    this.yawCoordinationDemand = new AxisSpec(
      axisId("YawCoordinationDemand"), YAW_DEMAND_LABELS, "Categorical",
      "ValidityMask", "1");
    this.powerDemand = new AxisSpec(axisId("PowerDemand"),
      POWER_DEMAND_LABELS, "Categorical", "ValidityMask", "1");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.servo, [
      new AxisRef(TENSOR_IDS.mission, axisId("MissionMode")),
      new AxisRef(TENSOR_IDS.flight, axisId("PitchClass")),
      new AxisRef(TENSOR_IDS.flight, axisId("BankClass")),
      new AxisRef(TENSOR_IDS.energy, axisId("StallMargin")),
    ], [
      this.pitchDemand, this.rollDemand, this.yawCoordinationDemand,
      this.powerDemand, this.confidence,
    ], "Encoder", modelVersion("servo-baseline-v1"), this.profile.version);
  }

  reset(): void {
    this.previousTargets = new Float64Array([0, 0.02485, 0, 0.8]);
  }

  step(input: ServoInput, id: FrameId, dt: number): ServoRequest {
    const tick = input.tick;
    const flight = input.flight;
    const flightConfidence = flight.activation(axisId("Confidence")).dominant;
    let fallback = flightConfidence === 0;
    let pitch = 0.0;
    let roll = 0.0;
    let yaw = 0.0;
    let power = this.profile.servo.trimThrottle;

    if (!fallback) {
      // Baseline attitude correction from perceived flight classes.
      const pitchClass = flight.activation(axisId("PitchClass")).dominant;
      const bankClass = flight.activation(axisId("BankClass")).dominant;
      const speedClass = flight.activation(axisId("SpeedRegime")).dominant;
      if (pitchClass >= 0) {
        pitch += (3 - pitchClass) * 0.15;
      }
      if (bankClass >= 0) {
        roll += (3 - bankClass) * 0.25;
      }
      const coordination = flight.activation(axisId("Coordination"));
      if (coordination.valid && !coordination.isUnknown()
          && coordination.dominant >= 0) {
        yaw += (2 - coordination.dominant) * 0.3;
      }
      const reference = input.reference;
      if (reference.desiredAltitudeDeltaM !== null) {
        pitch += (reference.desiredAltitudeDeltaM
          / this.profile.arbiter.maxAltitudeDeltaM) * 0.4;
      }
      if (reference.desiredSpeedRegime !== null && speedClass >= 0) {
        power += (reference.desiredSpeedRegime - speedClass) * 0.12;
      }

      // Deterministic protective profiles (configured synthetic catalogue).
      if (reference.source === "intuition"
          && reference.recoveryProfile === "synthetic:push-reduce-aoa") {
        pitch = -1.0;
        power = 1.0;
        yaw = 0.0;
      } else if (reference.source === "intuition"
          && reference.recoveryProfile === "synthetic:wings-level-recover") {
        roll = clamp(roll * 1.5, -1.0, 1.0);
        pitch = clamp(pitch, -0.5, 0.5);
        power = this.profile.servo.trimThrottle;
      } else if (reference.source === "fallback"
          || reference.source === "abstain") {
        yaw = 0.0;
        power = this.profile.servo.trimThrottle;
        fallback = true;
      }
    } else {
      // Configured fallback: wings level, level pitch, trim power.
      pitch = 0.0;
      roll = 0.0;
      yaw = 0.0;
      power = this.profile.servo.trimThrottle;
    }

    pitch = clamp(pitch, -1.0, 1.0);
    roll = clamp(roll, -1.0, 1.0);
    yaw = clamp(yaw, -1.0, 1.0);
    power = clamp(power, 0.0, 1.0);

    // Guarded learned bias: sim_experiment only, bounded, then clamped
    // and rate-limited below exactly like the baseline demand.
    if (input.learned !== undefined) {
      const expected = input.learned.map.expectedClass(
        "ServoTensor.PowerDemand", 7, input.learned.contextKeys);
      power = input.learned.map.applyDemand(power, expected, 7, 0.0, 1.0);
    }

    // Map to lever targets, then independent clamp + rate limit.
    const raw = new Float64Array([
      roll * SURFACE_LIMITS[0][1],
      pitch * SURFACE_LIMITS[1][1],
      yaw * SURFACE_LIMITS[2][1],
      power,
    ]);
    const targets = new Float64Array(4);
    const surfaceRate = this.profile.servo.maxSurfaceRateRadS * dt;
    const throttleRate = this.profile.servo.maxThrottleRatePerS * dt;
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      const clamped = clamp(raw[channel], low, high);
      const maxStep = channel === 3 ? throttleRate : surfaceRate;
      const delta = clamp(clamped - this.previousTargets[channel],
        -maxStep, maxStep);
      targets[channel] = clamp(this.previousTargets[channel] + delta,
        low, high);
    }
    this.previousTargets = targets;

    const activations = new Map<AxisId, AxisActivation>();
    activations.set(this.pitchDemand.id, AxisActivation.create(
      this.pitchDemand, softScalar(pitch, UNIT_7),
      { observedAtTick: tick, sourceIds: ["servo:baseline"] }));
    activations.set(this.rollDemand.id, AxisActivation.create(
      this.rollDemand, softScalar(roll, UNIT_7),
      { observedAtTick: tick, sourceIds: ["servo:baseline"] }));
    activations.set(this.yawCoordinationDemand.id, AxisActivation.create(
      this.yawCoordinationDemand, softScalar(yaw, UNIT_5),
      { observedAtTick: tick, sourceIds: ["servo:baseline"] }));
    activations.set(this.powerDemand.id, AxisActivation.create(
      this.powerDemand, softScalar(power, POWER_7),
      { observedAtTick: tick, sourceIds: ["servo:baseline"] }));
    activations.set(this.confidence.id, confidenceActivation(
      this.confidence, fallback ? 1 : 3, 3, tick, ["servo:baseline"]));

    const frame = assembleFrame(this.spec, frameId(`${id}:servo`), tick,
      activations);
    return {
      tick,
      decisionId: input.reference.decisionId,
      mode: input.reference.mode,
      pitchDemand: pitch,
      rollDemand: roll,
      yawDemand: yaw,
      powerDemand: power,
      leverTargets: targets,
      fallbackApplied: fallback,
      frame,
    };
  }
}
