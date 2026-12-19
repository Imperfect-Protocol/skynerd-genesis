/**
 * OutcomeEvaluator (M8): aggregates short-horizon evidence into an
 * OutcomeVector (never one opaque scalar) and derives a transparent,
 * bounded signed plasticity modulator under lexicographic safety:
 * mission progress or reduced control effort can NEVER compensate for a
 * safety regression or a critical envelope event.
 */
import { type DecisionId, type EpisodeId, type OutcomeId, outcomeId,
  axisId } from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile } from "../config/profile.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AcceptedReference } from "../arbitration/action-arbiter.js";
import { type TensorFrame } from "../core/tensor.js";
import {
  evaluatePlasticityGate, type GateReason, type LearningMode,
} from "../learning/plasticity-gate.js";

export interface OutcomeVector {
  readonly safetyMarginDelta: number;
  readonly criticalEnvelopeEvent: boolean;
  readonly missionProgressDelta: number;
  readonly trackingErrorDelta: number;
  readonly stabilityOrOscillationDelta: number;
  readonly energyMarginDelta: number;
  readonly actuatorSaturationOrFault: boolean;
  readonly controlEffortCost: number;
  readonly confidenceAndDataQuality: number;
}

export interface OutcomeEvent {
  readonly episodeId: EpisodeId;
  readonly outcomeId: OutcomeId;
  readonly decisionId: DecisionId;
  readonly evaluationWindowStart: SimTick;
  readonly evaluationWindowEnd: SimTick;
  readonly stateBeforeId: string;
  readonly stateAfterId: string;
  readonly measuredActuatorFeedbackId: string | null;
  readonly errorAxes: readonly number[];
  readonly outcomeVector: OutcomeVector;
  readonly plasticityModulator: number;
  readonly plasticityGateResult: boolean;
  readonly gateReason: GateReason;
  readonly modulatorReason: string;
}

export interface OutcomeInput {
  readonly episodeId: EpisodeId;
  readonly decisionId: DecisionId;
  readonly windowStartTick: SimTick;
  readonly windowEndTick: SimTick;
  readonly before: SensorFrame;
  readonly after: SensorFrame;
  readonly reference: AcceptedReference;
  readonly errorFrame: TensorFrame;
  readonly actuatorFeedbackFrame?: TensorFrame;
  readonly actuatorFeedbackId?: string;
  readonly safetyFlags?: {
    readonly criticalEnvelopeEvent?: boolean;
    readonly actuatorFault?: boolean;
    readonly actuatorSaturation?: boolean;
  };
  readonly ambiguousAttribution?: boolean;
  readonly timestampsValid?: boolean;
  readonly sensorsDisagree?: boolean;
  readonly eligibilityWindowComplete?: boolean;
  readonly learningMode?: LearningMode;
}

const SAFETY_DELTA_VALUE = [-1.0, -0.4, 0.0, 0.4, 1.0];
const ACTION_EFFECT_VALUE = [-1.0, -0.4, 0.0, 0.4, 1.0];

function clamp1(value: number): number {
  return Math.max(-1.0, Math.min(1.0, value));
}

export class OutcomeEvaluator {
  constructor(readonly profile: AircraftProfile) {}

  evaluate(input: OutcomeInput): OutcomeEvent {
    const before = input.before;
    const after = input.after;
    const reference = input.reference;
    const error = input.errorFrame;

    const safetyDeltaClass = error.activation(axisId("SafetyDelta")).dominant;
    const safetyMarginDelta = safetyDeltaClass >= 0
      ? SAFETY_DELTA_VALUE[safetyDeltaClass] : 0.0;
    const effectClass = error.activation(axisId("ActionEffect")).dominant;
    const trackingErrorDelta = effectClass >= 0
      ? ACTION_EFFECT_VALUE[effectClass] : 0.0;

    // Hard-envelope excursion in the after state.
    const env = this.profile.envelope;
    const envelopeViolation = Math.abs(after.value("bank")) > env.maxBankRad
      || after.value("pitch") < env.minPitchRad
      || after.value("pitch") > env.maxPitchRad
      || after.value("airspeed") < env.minSpeedMps
      || after.value("airspeed") > env.maxSpeedMps
      || after.value("altitude") < env.minAltitudeAglM;
    const actuatorSaturationOrFault = input.safetyFlags?.actuatorSaturation
      === true || input.safetyFlags?.actuatorFault === true
      || this.actuatorFlagged(input.actuatorFeedbackFrame);
    const criticalEnvelopeEvent = input.safetyFlags?.criticalEnvelopeEvent
      === true || envelopeViolation || safetyDeltaClass === 0;

    const desiredDelta = reference.desiredAltitudeDeltaM ?? 0.0;
    const actualDelta = after.value("altitude") - before.value("altitude");
    const missionProgressDelta = desiredDelta === 0.0 ? 0.0
      : clamp1(Math.sign(desiredDelta) * actualDelta
        / this.profile.arbiter.maxAltitudeDeltaM);
    const stabilityOrOscillationDelta = clamp1(
      (Math.abs(before.value("bank")) - Math.abs(after.value("bank")))
      / env.maxBankRad
      + (Math.abs(before.value("pitch")) - Math.abs(after.value("pitch")))
      / env.maxPitchRad);
    const energyBefore = before.value("altitude")
      + before.value("airspeed") ** 2 / (2 * 9.81);
    const energyAfter = after.value("altitude")
      + after.value("airspeed") ** 2 / (2 * 9.81);
    const energyMarginDelta = clamp1(
      (energyAfter - energyBefore) / this.profile.arbiter.maxAltitudeDeltaM);
    const actuators = [
      Math.abs(after.value("aileron_position")) / 0.35,
      Math.abs(after.value("elevator_position")) / 0.35,
      Math.abs(after.value("rudder_position")) / 0.35,
      Math.abs(after.value("throttle_position")),
    ];
    const controlEffortCost = clamp1(actuators.reduce(
      (sum, value) => sum + value, 0) / actuators.length);
    const flightConfidence = input.after.isValid("pitch")
      && input.after.isValid("bank") ? 1.0 : 0.0;
    const confidenceAndDataQuality = flightConfidence;

    const outcomeVector: OutcomeVector = {
      safetyMarginDelta,
      criticalEnvelopeEvent,
      missionProgressDelta,
      trackingErrorDelta,
      stabilityOrOscillationDelta: stabilityOrOscillationDelta,
      energyMarginDelta,
      actuatorSaturationOrFault,
      controlEffortCost,
      confidenceAndDataQuality,
    };

    // Transparent modulator rule (lexicographic safety).
    let modulator = 0.0;
    let modulatorReason: string;
    if (criticalEnvelopeEvent) {
      modulator = 0.0;
      modulatorReason = "critical-envelope-event-freeze";
    } else if (confidenceAndDataQuality < 0.5) {
      modulator = 0.0;
      modulatorReason = "insufficient-data-quality";
    } else if (input.ambiguousAttribution === true) {
      modulator = 0.0;
      modulatorReason = "ambiguous-attribution";
    } else if (actuatorSaturationOrFault) {
      modulator = 0.0;
      modulatorReason = "actuator-saturation-or-fault";
    } else {
      let score: number;
      if (safetyMarginDelta < -0.02) {
        // Safety deteriorated beyond tolerance: no lower-priority
        // objective (mission progress, effort) may produce a positive
        // modulator; only safety margin and further harm count.
        score = Math.min(0.0, 0.5 * safetyMarginDelta
          + Math.min(0.0, 0.3 * trackingErrorDelta));
        modulatorReason = "safety-deteriorated";
      } else {
        score = 0.5 * safetyMarginDelta + 0.3 * trackingErrorDelta
          + 0.2 * missionProgressDelta - 0.1 * controlEffortCost;
        modulatorReason = "objectives-combined";
      }
      modulator = Math.abs(score) < 0.05 ? 0.0 : clamp1(score);
      if (modulator === 0.0) {
        modulatorReason = "neutral";
      }
    }

    const gate = evaluatePlasticityGate({
      learningMode: input.learningMode ?? "off",
      timestampsValid: input.timestampsValid
        ?? (input.windowEndTick >= input.windowStartTick),
      sensorConfidenceClass: flightConfidence > 0 ? 3 : 0,
      sensorsDisagree: input.sensorsDisagree ?? false,
      pairingValid: input.decisionId === reference.decisionId,
      ambiguousAttribution: input.ambiguousAttribution ?? false,
      actuatorFault: input.safetyFlags?.actuatorFault === true,
      criticalEnvelopeEvent,
      eligibilityWindowComplete: input.eligibilityWindowComplete ?? true,
      minSensorConfidenceClass:
        this.profile.arbiter.minSensorConfidenceClass,
    });
    const gatedModulator = gate.allowed ? modulator : 0.0;

    return {
      episodeId: input.episodeId,
      outcomeId: outcomeId(`${input.decisionId}:outcome`),
      decisionId: input.decisionId,
      evaluationWindowStart: input.windowStartTick,
      evaluationWindowEnd: input.windowEndTick,
      stateBeforeId: before.frameId,
      stateAfterId: after.frameId,
      measuredActuatorFeedbackId: input.actuatorFeedbackId ?? null,
      errorAxes: error.axisOrder.map((axis) =>
        error.activation(axis).dominant),
      outcomeVector,
      plasticityModulator: gatedModulator,
      plasticityGateResult: gate.allowed,
      gateReason: gate.reason,
      modulatorReason,
    };
  }

  private actuatorFlagged(frame: TensorFrame | undefined): boolean {
    if (frame === undefined) {
      return false;
    }
    const saturation = frame.activation(axisId("Saturation")).dominant;
    const fault = frame.activation(axisId("FaultClass")).dominant;
    return saturation >= 1 || (fault >= 1 && fault <= 4);
  }
}
