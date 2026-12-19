/**
 * PlasticityGate (M8): deterministic, non-trainable gate deciding whether
 * an outcome is valid for learning. Every failed condition blocks weight
 * updates and records its explicit reason.
 */
export type LearningMode = "off" | "shadow" | "sim_experiment";

export type GateReason =
  | "allowed"
  | "learning_off"
  | "invalid_timestamps"
  | "low_sensor_confidence"
  | "sensor_disagreement"
  | "invalid_pairing"
  | "ambiguous_attribution"
  | "actuator_fault"
  | "critical_safety_event"
  | "incomplete_eligibility_window";

export interface GateInput {
  readonly learningMode: LearningMode;
  readonly timestampsValid: boolean;
  readonly sensorConfidenceClass: number;
  readonly sensorsDisagree: boolean;
  readonly pairingValid: boolean;
  readonly ambiguousAttribution: boolean;
  readonly actuatorFault: boolean;
  readonly criticalEnvelopeEvent: boolean;
  readonly eligibilityWindowComplete: boolean;
  readonly minSensorConfidenceClass: number;
}

export interface GateResult {
  readonly allowed: boolean;
  readonly reason: GateReason;
}

export function evaluatePlasticityGate(input: GateInput): GateResult {
  if (input.learningMode === "off") {
    return { allowed: false, reason: "learning_off" };
  }
  if (!input.timestampsValid) {
    return { allowed: false, reason: "invalid_timestamps" };
  }
  if (input.sensorConfidenceClass < input.minSensorConfidenceClass) {
    return { allowed: false, reason: "low_sensor_confidence" };
  }
  if (input.sensorsDisagree) {
    return { allowed: false, reason: "sensor_disagreement" };
  }
  if (!input.pairingValid) {
    return { allowed: false, reason: "invalid_pairing" };
  }
  if (input.ambiguousAttribution) {
    return { allowed: false, reason: "ambiguous_attribution" };
  }
  if (input.actuatorFault) {
    return { allowed: false, reason: "actuator_fault" };
  }
  if (input.criticalEnvelopeEvent) {
    return { allowed: false, reason: "critical_safety_event" };
  }
  if (!input.eligibilityWindowComplete) {
    return { allowed: false, reason: "incomplete_eligibility_window" };
  }
  return { allowed: true, reason: "allowed" };
}
