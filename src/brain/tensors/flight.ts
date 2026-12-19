/**
 * FlightTensor (M3): instantaneous attitude and motion from flight
 * instruments. All class centres come from the profile; invalid sensors
 * propagate to explicit unknown axes and lower/unavailable confidence.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AircraftProfile } from "../config/profile.js";
import { type PretrainedBrain } from "../learning/pretrained-brain.js";
import { softScalar, cyclicSectors } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";

export const PITCH_LABELS = [
  "strong nose-down", "nose-down", "slight down", "level", "slight up",
  "nose-up", "strong nose-up",
] as const;
export const BANK_LABELS = [
  "steep left", "moderate left", "shallow left", "wings level",
  "shallow right", "moderate right", "steep right",
] as const;
export const TURN_RATE_LABELS = [
  "rapid left", "left", "near zero", "right", "rapid right",
] as const;
export const VERTICAL_MOTION_LABELS = [
  "rapid descent", "descent", "slight descent", "level", "slight climb",
  "climb", "rapid climb",
] as const;
export const SPEED_REGIME_LABELS = [
  "very low", "low", "moderately low", "nominal", "moderately high",
  "high", "very high",
] as const;
export const COORDINATION_LABELS = [
  "strong left slip", "left slip", "coordinated", "right slip",
  "strong right slip",
] as const;
export const LOAD_STATE_LABELS = [
  "low negative", "low", "nominal", "high", "very high",
] as const;

export class FlightTensor {
  readonly spec: TensorSpec;
  readonly pitchClass: AxisSpec;
  readonly bankClass: AxisSpec;
  readonly headingSector: AxisSpec;
  readonly turnRate: AxisSpec;
  readonly verticalMotion: AxisSpec;
  readonly speedRegime: AxisSpec;
  readonly coordination: AxisSpec;
  readonly loadState: AxisSpec;
  readonly confidence: AxisSpec;

  constructor(readonly profile: AircraftProfile) {
    this.pitchClass = new AxisSpec(axisId("PitchClass"), PITCH_LABELS,
      "Categorical", "ValidityMask", "rad");
    this.bankClass = new AxisSpec(axisId("BankClass"), BANK_LABELS,
      "Categorical", "ValidityMask", "rad");
    this.headingSector = new AxisSpec(axisId("HeadingSector"),
      Array.from({ length: 16 }, (_, i) => `heading-${i * 22.5}`),
      "Cyclic", "ValidityMask", "rad", "world+north+X");
    this.turnRate = new AxisSpec(axisId("TurnRate"), TURN_RATE_LABELS,
      "Categorical", "ValidityMask", "standard-rate");
    this.verticalMotion = new AxisSpec(axisId("VerticalMotion"),
      VERTICAL_MOTION_LABELS, "Categorical", "ValidityMask", "m/s");
    this.speedRegime = new AxisSpec(axisId("SpeedRegime"),
      SPEED_REGIME_LABELS, "Categorical", "ValidityMask", "m/s");
    this.coordination = new AxisSpec(axisId("Coordination"),
      COORDINATION_LABELS, "Categorical", "ValidityMask", "rad");
    this.loadState = new AxisSpec(axisId("LoadState"), LOAD_STATE_LABELS,
      "Categorical", "ValidityMask", "g");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.flight, [
      new AxisRef(tensorId("SensorFrame"), axisId("pitch")),
      new AxisRef(tensorId("SensorFrame"), axisId("bank")),
      new AxisRef(tensorId("SensorFrame"), axisId("heading")),
      new AxisRef(tensorId("SensorFrame"), axisId("turn_coordinator")),
      new AxisRef(tensorId("SensorFrame"), axisId("vertical_speed")),
      new AxisRef(tensorId("SensorFrame"), axisId("airspeed")),
      new AxisRef(tensorId("SensorFrame"), axisId("sideslip")),
      new AxisRef(tensorId("SensorFrame"), axisId("load_factor")),
    ], [
      this.pitchClass, this.bankClass, this.headingSector, this.turnRate,
      this.verticalMotion, this.speedRegime, this.coordination,
      this.loadState, this.confidence,
    ], "Encoder", modelVersion("flight-v1"), this.profile.version);
  }

  observe(frame: SensorFrame, id: FrameId,
          pretrained?: PretrainedBrain): TensorFrame {
    const tick = frame.tick;
    const activations = new Map<AxisId, AxisActivation>();
    const scalar = (spec: AxisSpec, channel: string,
                    centres: readonly number[], scale = 1.0): void => {
      const reading = frame.get(channel);
      if (reading !== undefined && reading.valid) {
        activations.set(spec.id, AxisActivation.create(
          spec, softScalar(reading.value * scale, centres),
          { observedAtTick: tick, sourceIds: [reading.source] }));
      } else {
        activations.set(spec.id,
          unknownActivation(spec, tick, `${channel}-missing`));
      }
    };
    // Stage A pretrained classifiers (frozen): when present they
    // initialise the encoder; otherwise the deterministic soft encoder.
    const pretrainedAxis = (spec: AxisSpec, task: string): boolean => {
      if (pretrained === undefined || !pretrained.has(task)) {
        return false;
      }
      const probabilities = pretrained.probabilities(task, frame);
      if (probabilities === null
          || probabilities.length !== spec.cardinality) {
        return false;
      }
      activations.set(spec.id, AxisActivation.create(spec, probabilities, {
        observedAtTick: tick,
        confidence: Math.max(...probabilities),
        sourceIds: [`pretrained:${task}`],
      }));
      return true;
    };
    if (!pretrainedAxis(this.pitchClass, "PitchClass")) {
      scalar(this.pitchClass, "pitch", this.profile.pitchCentresRad);
    }
    if (!pretrainedAxis(this.bankClass, "BankClass")) {
      scalar(this.bankClass, "bank", this.profile.bankCentresRad);
    }
    const heading = frame.get("heading");
    if (heading !== undefined && heading.valid) {
      activations.set(this.headingSector.id, AxisActivation.create(
        this.headingSector, cyclicSectors(heading.value, 16),
        { observedAtTick: tick, sourceIds: [heading.source] }));
    } else {
      activations.set(this.headingSector.id,
        unknownActivation(this.headingSector, tick, "heading-missing"));
    }
    // Turn coordinator is normalised to +/-3 standard-rate marks.
    scalar(this.turnRate, "turn_coordinator",
      this.profile.turnCentresStdRate, 3.0);
    scalar(this.verticalMotion, "vertical_speed",
      this.profile.verticalSpeedCentresMps);
    scalar(this.speedRegime, "airspeed", this.profile.speedCentresMps);
    scalar(this.coordination, "sideslip", this.profile.sideslipCentresRad);
    scalar(this.loadState, "load_factor", this.profile.loadFactorCentresG);

    const core = ["pitch", "bank", "heading", "turn_coordinator",
      "vertical_speed", "airspeed"];
    const validCore = core.filter((name) => frame.isValid(name)).length;
    activations.set(this.confidence.id,
      confidenceActivation(this.confidence, validCore, core.length, tick,
        ["sim:flight-instruments"]));

    return assembleFrame(this.spec, frameId(`${id}:flight`), tick,
      activations);
  }
}
