/**
 * ActuatorFeedbackTensor (M8): did the simulated actuators respond as
 * commanded, and what condition are they in? Commanded values and
 * measured values remain SEPARATE fields; the tensor only reports the
 * measured response. Saturation is not successful execution.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile } from "../config/profile.js";
import { softScalar, oneHot } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";
import { SURFACE_LIMITS } from "../../physics/surfaces.js";

export const COMMAND_TRACKING_LABELS = [
  "on target", "minor lag", "lagging", "mismatch", "severe mismatch",
] as const;
export const SATURATION_LABELS = ["none", "near limit", "saturated"] as const;
export const FAULT_CLASS_LABELS = [
  "none", "stuck", "slow response", "reversed", "oscillating", "unknown",
] as const;
export const CONTROL_AUTHORITY_LABELS = [
  "none", "low", "reduced", "nominal", "high",
] as const;

const TRACKING_CENTRES = [0.0, 0.06, 0.17, 0.37, 0.75];

/** One measurement window's actuator observation (measured vs requested). */
export interface ActuatorFeedbackObservation {
  readonly tick: SimTick;
  readonly dt: number;
  readonly commanded: ArrayLike<number>;
  readonly measured: ArrayLike<number>;
  /** Previous measured positions (for stuck/reversed detection). */
  readonly previousMeasured?: ArrayLike<number>;
  readonly measuredRates?: ArrayLike<number>;
  readonly loadOrTorque?: ArrayLike<number>;
}

function normalizedError(channel: number, commanded: number,
                         measured: number): number {
  const [low, high] = SURFACE_LIMITS[channel];
  return Math.abs(commanded - measured) / (high - low);
}

export class ActuatorFeedbackTensor {
  readonly spec: TensorSpec;
  readonly commandTracking: AxisSpec;
  readonly saturation: AxisSpec;
  readonly faultClass: AxisSpec;
  readonly controlAuthority: AxisSpec;
  readonly confidence: AxisSpec;

  constructor(readonly profile: AircraftProfile) {
    this.commandTracking = new AxisSpec(axisId("CommandTracking"),
      COMMAND_TRACKING_LABELS, "Categorical", "ValidityMask", "1");
    this.saturation = new AxisSpec(axisId("Saturation"),
      SATURATION_LABELS, "Categorical", "ValidityMask");
    this.faultClass = new AxisSpec(axisId("FaultClass"),
      FAULT_CLASS_LABELS, "Categorical", "ValidityMask");
    this.controlAuthority = new AxisSpec(axisId("ControlAuthority"),
      CONTROL_AUTHORITY_LABELS, "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.actuatorFeedback, [
      new AxisRef(tensorId("ServoRequest"), axisId("leverTargets")),
      new AxisRef(tensorId("SensorFrame"), axisId("actuator_positions")),
    ], [
      this.commandTracking, this.saturation, this.faultClass,
      this.controlAuthority, this.confidence,
    ], "Encoder", modelVersion("actuator-feedback-v1"), this.profile.version);
  }

  observe(observation: ActuatorFeedbackObservation, id: FrameId): TensorFrame {
    const tick = observation.tick;
    const activations = new Map<AxisId, AxisActivation>();
    const commanded = observation.commanded;
    const measured = observation.measured;
    const present = commanded.length >= 4 && measured.length >= 4
      && Array.from(commanded).every(Number.isFinite)
      && Array.from(measured).every(Number.isFinite);

    if (!present) {
      for (const axis of [this.commandTracking, this.saturation,
        this.faultClass, this.controlAuthority]) {
        activations.set(axis.id, unknownActivation(axis, tick, "no-response"));
      }
      activations.set(this.confidence.id,
        confidenceActivation(this.confidence, 0, 4, tick, ["actuator:none"]));
      return assembleFrame(this.spec, frameId(`${id}:actuator-feedback`),
        tick, activations);
    }

    // Tracking error: worst normalized channel mismatch.
    let error = 0.0;
    let saturated = false;
    let nearLimit = false;
    for (let channel = 0; channel < 4; channel++) {
      error = Math.max(error, normalizedError(channel,
        commanded[channel], measured[channel]));
      const [low, high] = SURFACE_LIMITS[channel];
      const atLimit = measured[channel] <= low + 1e-4
        || measured[channel] >= high - 1e-4;
      const overCommand = Math.abs(commanded[channel]) > high - 1e-4
        || commanded[channel] < low - 1e-4;
      if (atLimit && (overCommand || Math.abs(commanded[channel]
          - measured[channel]) > 0.02 * (high - low))) {
        saturated = true;
      }
      if (atLimit) {
        nearLimit = true;
      }
    }
    activations.set(this.commandTracking.id, AxisActivation.create(
      this.commandTracking, softScalar(error, TRACKING_CENTRES),
      { observedAtTick: tick, sourceIds: ["sim:actuator-measured"] }));
    const saturationClass = saturated ? 2 : nearLimit ? 1 : 0;
    activations.set(this.saturation.id, AxisActivation.create(
      this.saturation, oneHot(saturationClass, 3),
      { observedAtTick: tick, sourceIds: ["sim:actuator-measured"] }));

    // Fault heuristics from the measured response history.
    let fault = 0;
    if (observation.previousMeasured !== undefined) {
      const previous = observation.previousMeasured;
      let moved = 0.0;
      let commandDelta = 0.0;
      let opposite = false;
      for (let channel = 0; channel < 4; channel++) {
        const delta = measured[channel] - previous[channel];
        const requested = commanded[channel] - previous[channel];
        moved = Math.max(moved, Math.abs(delta));
        commandDelta = Math.max(commandDelta, Math.abs(requested));
        if (Math.abs(requested) > 0.01 && delta * requested < -1e-6) {
          opposite = true;
        }
      }
      if (opposite) {
        fault = 3;                       // reversed
      } else if (commandDelta > 0.01 && moved < 1e-4) {
        fault = 1;                       // stuck
      } else if (error > 0.25) {
        fault = 2;                       // slow response
      }
    }
    activations.set(this.faultClass.id, AxisActivation.create(
      this.faultClass, oneHot(fault, 6),
      { observedAtTick: tick, sourceIds: ["sim:actuator-measured"] }));

    const authority = saturated ? 1 : error > 0.5 ? 0 : error > 0.25 ? 2
      : error > 0.06 ? 2 : 4;
    activations.set(this.controlAuthority.id, AxisActivation.create(
      this.controlAuthority, oneHot(authority, 5),
      { observedAtTick: tick, sourceIds: ["sim:actuator-measured"] }));

    const validChannels = 4;
    activations.set(this.confidence.id, confidenceActivation(
      this.confidence, validChannels, 4, tick, ["sim:actuator-measured"]));

    return assembleFrame(this.spec,
      frameId(`${id}:actuator-feedback`), tick, activations);
  }
}
