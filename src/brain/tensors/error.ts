/**
 * ErrorTensor (M8): compares the accepted reference, state before and
 * state after, and the configured safety envelope. Sign conventions are
 * explicit per axis:
 *   TrackError    + target track lies to the RIGHT of current heading
 *   AltitudeError + aircraft is BELOW the reference altitude (climb needed)
 *   SpeedError    + aircraft is SLOWER than the reference speed
 *   AttitudeError non-negative magnitude of attitude deviation from level
 *   EnergyError   + specific energy is BELOW the reference change
 *   SafetyDelta   better/worse envelope margin (5 ordered classes)
 *   ActionEffect  did the action reduce tracking error (5 ordered classes)
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AircraftProfile } from "../config/profile.js";
import { type AcceptedReference } from "../arbitration/action-arbiter.js";
import { softScalar } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";
import { wrapPi } from "../adapters/units.js";

export const SIGNED_ERROR_LABELS = [
  "strong negative", "negative", "slight negative", "near zero",
  "slight positive", "positive", "strong positive",
] as const;
export const SAFETY_DELTA_LABELS = [
  "much worse", "worse", "unchanged", "better", "much better",
] as const;
export const ACTION_EFFECT_LABELS = [
  "counterproductive", "weak", "neutral", "helpful", "strong helpful",
] as const;

const UNIT_7 = [-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1];

export interface ErrorObservation {
  readonly tick: number;
  readonly reference: AcceptedReference;
  readonly before: SensorFrame;
  readonly after: SensorFrame;
}

export interface ErrorAxes {
  readonly trackError: number;
  readonly altitudeError: number;
  readonly speedError: number;
  readonly attitudeError: number;
  readonly energyError: number;
}

function clamp1(value: number): number {
  return Math.max(-1.0, Math.min(1.0, value));
}

function specificEnergy(frame: SensorFrame): number {
  const altitude = frame.value("altitude");
  const speed = frame.value("airspeed");
  return altitude + (speed * speed) / (2.0 * 9.81);
}

export class ErrorTensor {
  readonly spec: TensorSpec;
  readonly trackError: AxisSpec;
  readonly altitudeError: AxisSpec;
  readonly speedError: AxisSpec;
  readonly attitudeError: AxisSpec;
  readonly energyError: AxisSpec;
  readonly safetyDelta: AxisSpec;
  readonly actionEffect: AxisSpec;
  readonly confidence: AxisSpec;

  constructor(readonly profile: AircraftProfile) {
    this.trackError = new AxisSpec(axisId("TrackError"),
      SIGNED_ERROR_LABELS, "Categorical", "ValidityMask", "rad");
    this.altitudeError = new AxisSpec(axisId("AltitudeError"),
      SIGNED_ERROR_LABELS, "Categorical", "ValidityMask", "m");
    this.speedError = new AxisSpec(axisId("SpeedError"),
      SIGNED_ERROR_LABELS, "Categorical", "ValidityMask", "m/s");
    this.attitudeError = new AxisSpec(axisId("AttitudeError"),
      SIGNED_ERROR_LABELS, "Categorical", "ValidityMask", "1");
    this.energyError = new AxisSpec(axisId("EnergyError"),
      SIGNED_ERROR_LABELS, "Categorical", "ValidityMask", "m");
    this.safetyDelta = new AxisSpec(axisId("SafetyDelta"),
      SAFETY_DELTA_LABELS, "Categorical", "ValidityMask");
    this.actionEffect = new AxisSpec(axisId("ActionEffect"),
      ACTION_EFFECT_LABELS, "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.error, [
      new AxisRef(tensorId("AcceptedReference"), axisId("desiredTrack")),
      new AxisRef(tensorId("SensorFrame"), axisId("state-before")),
      new AxisRef(tensorId("SensorFrame"), axisId("state-after")),
    ], [
      this.trackError, this.altitudeError, this.speedError,
      this.attitudeError, this.energyError, this.safetyDelta,
      this.actionEffect, this.confidence,
    ], "Encoder", modelVersion("error-v1"), this.profile.version);
  }

  /** Compute the signed scalar errors (exposed for tests and metrics). */
  static errors(reference: AcceptedReference, before: SensorFrame,
                after: SensorFrame, profile: AircraftProfile): ErrorAxes {
    const desiredDelta = reference.desiredAltitudeDeltaM ?? 0.0;
    const desiredAltitude = before.value("altitude") + desiredDelta;
    const altitudeError = desiredAltitude - after.value("altitude");
    const desiredSpeed = reference.desiredSpeedRegime !== null
      ? profile.speedCentresMps[reference.desiredSpeedRegime] : null;
    const speedError = desiredSpeed !== null
      ? desiredSpeed - after.value("airspeed") : 0.0;
    const trackError = reference.desiredTrackRad !== null
      ? wrapPi(reference.desiredTrackRad - after.value("heading")) : 0.0;
    const bankDeviation = Math.abs(after.value("bank"))
      / profile.envelope.maxBankRad;
    const pitchDeviation = Math.abs(after.value("pitch"))
      / profile.envelope.maxPitchRad;
    const attitudeError = Math.max(bankDeviation, pitchDeviation);
    const actualEnergyDelta = specificEnergy(after) - specificEnergy(before);
    const energyError = desiredDelta - actualEnergyDelta;
    return { trackError, altitudeError, speedError, attitudeError,
      energyError };
  }

  private margin(frame: SensorFrame): number {
    const env = this.profile.envelope;
    const bank = Math.max(0.0,
      (env.maxBankRad - Math.abs(frame.value("bank"))) / env.maxBankRad);
    const pitch = Math.max(0.0, Math.min(
      frame.value("pitch") - env.minPitchRad,
      env.maxPitchRad - frame.value("pitch"))
      / (env.maxPitchRad - env.minPitchRad));
    const speed = Math.max(0.0, Math.min(
      frame.value("airspeed") - env.minSpeedMps,
      env.maxSpeedMps - frame.value("airspeed"))
      / (env.maxSpeedMps - env.minSpeedMps));
    const altitude = Math.max(0.0,
      (frame.value("altitude") - env.minAltitudeAglM) / 100.0);
    return Math.min(bank, pitch, speed, altitude);
  }

  observe(observation: ErrorObservation, id: FrameId): TensorFrame {
    const tick = observation.tick;
    const activations = new Map<AxisId, AxisActivation>();
    const before = observation.before;
    const after = observation.after;
    const required = ["altitude", "airspeed", "heading", "pitch", "bank"];
    const validCount = required.filter((name) => before.isValid(name)
      && after.isValid(name)).length;
    const haveInputs = validCount === required.length;
    const signedAxis = (spec: AxisSpec, normalized: number): void => {
      activations.set(spec.id, AxisActivation.create(
        spec, softScalar(clamp1(normalized), UNIT_7),
        { observedAtTick: tick, sourceIds: ["error:tensor"] }));
    };
    if (!haveInputs) {
      for (const axis of [this.trackError, this.altitudeError,
        this.speedError, this.attitudeError, this.energyError,
        this.safetyDelta, this.actionEffect]) {
        activations.set(axis.id, unknownActivation(axis, tick, "missing-input"));
      }
      activations.set(this.confidence.id,
        confidenceActivation(this.confidence, validCount, required.length,
          tick, ["error:tensor"]));
      return assembleFrame(this.spec, frameId(`${id}:error`), tick,
        activations);
    }
    const errors = ErrorTensor.errors(observation.reference, before, after,
      this.profile);
    signedAxis(this.trackError, errors.trackError / (Math.PI / 4));
    signedAxis(this.altitudeError,
      errors.altitudeError / this.profile.arbiter.maxAltitudeDeltaM);
    signedAxis(this.speedError, errors.speedError / 10.0);
    signedAxis(this.attitudeError, errors.attitudeError);
    signedAxis(this.energyError,
      errors.energyError / this.profile.arbiter.maxAltitudeDeltaM);

    // Safety delta from envelope margin before -> after.
    const marginDelta = this.margin(after) - this.margin(before);
    const safetyClass = marginDelta < -0.1 ? 0 : marginDelta < -0.02 ? 1
      : marginDelta <= 0.02 ? 2 : marginDelta <= 0.1 ? 3 : 4;
    activations.set(this.safetyDelta.id, AxisActivation.create(
      this.safetyDelta, this.oneHot5(safetyClass),
      { observedAtTick: tick, sourceIds: ["error:safety-margin"] }));

    // Action effect: did tracking error magnitude shrink?
    const errorBefore = ErrorTensor.errors(observation.reference, before,
      before, this.profile);
    const magnitudeBefore = Math.abs(errorBefore.altitudeError)
      / this.profile.arbiter.maxAltitudeDeltaM
      + Math.abs(errorBefore.speedError) / 10.0;
    const magnitudeAfter = Math.abs(errors.altitudeError)
      / this.profile.arbiter.maxAltitudeDeltaM
      + Math.abs(errors.speedError) / 10.0;
    const reduction = magnitudeBefore - magnitudeAfter;
    const effectClass = reduction > 0.2 ? 4 : reduction > 0.05 ? 3
      : reduction >= -0.05 ? 2 : reduction >= -0.2 ? 1 : 0;
    activations.set(this.actionEffect.id, AxisActivation.create(
      this.actionEffect, this.oneHot5(effectClass),
      { observedAtTick: tick, sourceIds: ["error:action-effect"] }));

    activations.set(this.confidence.id, confidenceActivation(
      this.confidence, validCount, required.length, tick, ["error:tensor"]));
    return assembleFrame(this.spec, frameId(`${id}:error`), tick,
      activations);
  }

  private oneHot5(index: number): Float64Array {
    const values = new Float64Array(5);
    values[index] = 1.0;
    return values;
  }
}
