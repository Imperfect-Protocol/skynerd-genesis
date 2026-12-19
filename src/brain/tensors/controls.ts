/**
 * ControlsTensor (M3, ADR-003): physical forces at the controls as
 * measured — NOT inferred from lever position. The simulator exposes no
 * force sensors, so by default every force axis is unknown; synthetic
 * fixtures feed labelled force channels for tests only.
 *
 * Sign convention (pilot frame): pitch pull positive / push negative,
 * roll right positive, rudder right positive, newtons.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AircraftProfile } from "../config/profile.js";
import { softScalar, oneHot } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";

export const PITCH_LOAD_LABELS = [
  "strong push", "moderate push", "slight push", "neutral", "slight pull",
  "moderate pull", "strong pull",
] as const;
export const ROLL_LOAD_LABELS = [
  "strong left", "moderate left", "slight left", "neutral",
  "slight right", "moderate right", "strong right",
] as const;
export const RUDDER_LOAD_LABELS = [
  "strong left", "left", "neutral", "right", "strong right",
] as const;
export const FORCE_RATE_LABELS = [
  "rapidly decreasing", "decreasing", "stable", "increasing",
  "rapidly increasing",
] as const;
export const VIBRATION_CUE_LABELS = [
  "none", "light vibration", "strong vibration", "resistance",
  "abnormal discontinuity",
] as const;
export const SENSOR_SOURCE_LABELS = [
  "pilot-applied force", "inceptor reaction", "actuator-linkage load",
] as const;

export class ControlsTensor {
  readonly spec: TensorSpec;
  readonly pitchLoad: AxisSpec;
  readonly rollLoad: AxisSpec;
  readonly rudderLoad: AxisSpec;
  readonly forceRate: AxisSpec;
  readonly vibrationCue: AxisSpec;
  readonly sensorSource: AxisSpec;
  readonly confidence: AxisSpec;
  private previousTick: number | null = null;
  private previousMagnitude: number | null = null;

  constructor(readonly profile: AircraftProfile) {
    this.pitchLoad = new AxisSpec(axisId("PitchLoad"), PITCH_LOAD_LABELS,
      "Categorical", "ValidityMask", "N", "pilot");
    this.rollLoad = new AxisSpec(axisId("RollLoad"), ROLL_LOAD_LABELS,
      "Categorical", "ValidityMask", "N", "pilot");
    this.rudderLoad = new AxisSpec(axisId("RudderLoad"),
      RUDDER_LOAD_LABELS, "Categorical", "ValidityMask", "N", "pilot");
    this.forceRate = new AxisSpec(axisId("ForceRate"), FORCE_RATE_LABELS,
      "Categorical", "ValidityMask", "N/s", "pilot");
    this.vibrationCue = new AxisSpec(axisId("VibrationCue"),
      VIBRATION_CUE_LABELS, "Categorical", "ValidityMask");
    this.sensorSource = new AxisSpec(axisId("SensorSource"),
      SENSOR_SOURCE_LABELS, "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.controls, [
      new AxisRef(tensorId("SensorFrame"), axisId("pitch_force")),
      new AxisRef(tensorId("SensorFrame"), axisId("roll_force")),
      new AxisRef(tensorId("SensorFrame"), axisId("rudder_force")),
      new AxisRef(tensorId("SensorFrame"), axisId("vibration_cue")),
    ], [
      this.pitchLoad, this.rollLoad, this.rudderLoad, this.forceRate,
      this.vibrationCue, this.sensorSource, this.confidence,
    ], "Encoder", modelVersion("controls-v1"), this.profile.version);
  }

  observe(frame: SensorFrame, id: FrameId): TensorFrame {
    const tick = frame.tick;
    const activations = new Map<AxisId, AxisActivation>();
    const force = (spec: AxisSpec, channel: string,
                   centres: readonly number[]): number | null => {
      const reading = frame.get(channel);
      if (reading !== undefined && reading.valid) {
        activations.set(spec.id, AxisActivation.create(
          spec, softScalar(reading.value, centres),
          { observedAtTick: tick, sourceIds: [reading.source] }));
        return reading.value;
      }
      activations.set(spec.id,
        unknownActivation(spec, tick, `${channel}-missing`));
      return null;
    };
    const pitch = force(this.pitchLoad, "pitch_force",
      this.profile.pitchForceCentresN);
    const roll = force(this.rollLoad, "roll_force",
      this.profile.rollForceCentresN);
    const rudder = force(this.rudderLoad, "rudder_force",
      this.profile.rudderForceCentresN);

    // Force rate: magnitude change over sim time, only when a previous
    // valid sample exists at an earlier tick.
    if (pitch !== null && roll !== null && rudder !== null) {
      const magnitude = Math.hypot(pitch, roll, rudder);
      if (this.previousTick !== null && this.previousMagnitude !== null
          && tick > this.previousTick) {
        const dt = (tick - this.previousTick) * frame.dt;
        const rate = (magnitude - this.previousMagnitude) / dt;
        activations.set(this.forceRate.id, AxisActivation.create(
          this.forceRate, softScalar(rate, this.profile.forceRateCentresNs),
          { observedAtTick: tick, sourceIds: ["derived:force-rate"] }));
      } else {
        activations.set(this.forceRate.id,
          unknownActivation(this.forceRate, tick, "force-rate-no-history"));
      }
      this.previousTick = tick;
      this.previousMagnitude = magnitude;
    } else {
      activations.set(this.forceRate.id,
        unknownActivation(this.forceRate, tick, "force-rate-missing"));
      this.previousTick = null;
      this.previousMagnitude = null;
    }

    const vibration = frame.get("vibration_cue");
    if (vibration !== undefined && vibration.valid) {
      activations.set(this.vibrationCue.id, AxisActivation.create(
        this.vibrationCue, oneHot(Math.round(vibration.value), 5),
        { observedAtTick: tick, sourceIds: [vibration.source] }));
    } else {
      activations.set(this.vibrationCue.id,
        unknownActivation(this.vibrationCue, tick, "vibration-missing"));
    }

    const source = frame.get("force_sensor_source");
    if (source !== undefined && source.valid) {
      activations.set(this.sensorSource.id, AxisActivation.create(
        this.sensorSource, oneHot(Math.round(source.value), 3),
        { observedAtTick: tick, sourceIds: [source.source] }));
    } else {
      activations.set(this.sensorSource.id,
        unknownActivation(this.sensorSource, tick, "force-source-missing"));
    }

    const validCore = [pitch !== null, roll !== null, rudder !== null]
      .filter(Boolean).length;
    activations.set(this.confidence.id,
      confidenceActivation(this.confidence, validCore, 3, tick,
        ["sim:control-force-sensors"]));

    return assembleFrame(this.spec, frameId(`${id}:controls`), tick,
      activations);
  }

  reset(): void {
    this.previousTick = null;
    this.previousMagnitude = null;
  }
}
