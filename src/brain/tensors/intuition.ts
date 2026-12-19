/**
 * IntuitionTensor (M5): perceives the classified situation and proposes a
 * hazard/protective response. It is a PROPOSAL generator — never a servo
 * or surface command. Its input contract is perception outputs plus an
 * optional independently measured actuator-health observation; it cannot
 * receive ServoTensor's requested command (enforced by the strict runtime
 * guard below).
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile } from "../config/profile.js";
import { oneHot } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";

export const HAZARD_LABELS = [
  "nominal", "low-energy trend", "stall warning", "stall",
  "asymmetric stall", "incipient spin", "established departure",
  "unusual attitude", "actuator or sensor fault",
  "other configured hazard", "unknown",
] as const;
export const SEVERITY_LABELS = [
  "none", "advisory", "caution", "warning", "critical",
] as const;
export const URGENCY_LABELS = [
  "monitor", "prepare", "act", "immediate",
] as const;
export const AUTHORITY_REQUEST_LABELS = [
  "none", "constrain mission", "request protective override",
] as const;

/** Independently measured actuator-health observation (optional). */
export interface ActuatorHealthObservation {
  readonly trackingError?: number;
  readonly saturated?: boolean;
  readonly fault?: boolean;
  readonly confidence?: number;
}

/**
 * The ONLY inputs IntuitionTensor accepts: perception frames and optional
 * measured actuator health. No servo command field exists.
 */
export interface IntuitionObservation {
  readonly tick: SimTick;
  readonly location: TensorFrame;
  readonly flight: TensorFrame;
  readonly energy: TensorFrame;
  readonly controls: TensorFrame;
  readonly maneuver: TensorFrame;
  readonly actuatorHealth?: ActuatorHealthObservation;
}

const ALLOWED_OBSERVATION_KEYS = new Set([
  "tick", "location", "flight", "energy", "controls", "maneuver",
  "actuatorHealth",
]);

/** Reject any attempt to feed a servo command into Intuition. */
export function assertPerceptionOnly(observation: unknown): void {
  if (typeof observation !== "object" || observation === null) {
    throw new Error("intuition: observation must be an object");
  }
  for (const key of Object.keys(observation)) {
    if (!ALLOWED_OBSERVATION_KEYS.has(key)) {
      throw new Error(`intuition: input contract forbids '${key}' — `
        + "only perception/measurement observations are allowed");
    }
  }
}

export interface IntuitionProposal {
  readonly proposalId: string;
  readonly simTick: SimTick;
  readonly valid: boolean;
  readonly hazardClass: (typeof HAZARD_LABELS)[number];
  readonly severity: (typeof SEVERITY_LABELS)[number];
  readonly recoveryProfile: string | null;
  readonly urgency: (typeof URGENCY_LABELS)[number];
  readonly confidenceClass: number;
  readonly authorityRequest: (typeof AUTHORITY_REQUEST_LABELS)[number];
  readonly reason: string;
  readonly frame: TensorFrame;
}

export class IntuitionTensor {
  readonly spec: TensorSpec;
  readonly hazardClass: AxisSpec;
  readonly severity: AxisSpec;
  readonly recoveryProfile: AxisSpec;
  readonly urgency: AxisSpec;
  readonly confidence: AxisSpec;
  readonly authorityRequest: AxisSpec;

  constructor(readonly profile: AircraftProfile) {
    this.hazardClass = new AxisSpec(axisId("HazardClass"), HAZARD_LABELS,
      "MultiLabel", "ExplicitUnknown");
    this.severity = new AxisSpec(axisId("Severity"), SEVERITY_LABELS,
      "Categorical", "ValidityMask");
    this.recoveryProfile = new AxisSpec(axisId("RecoveryProfile"),
      ["none", ...profile.recoveryProfiles, "unknown"],
      "Categorical", "ExplicitUnknown");
    this.urgency = new AxisSpec(axisId("Urgency"), URGENCY_LABELS,
      "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.authorityRequest = new AxisSpec(axisId("AuthorityRequest"),
      AUTHORITY_REQUEST_LABELS, "Categorical", "ValidityMask");
    this.spec = new TensorSpec(TENSOR_IDS.intuition, [
      new AxisRef(TENSOR_IDS.location, axisId("AltitudeBand")),
      new AxisRef(TENSOR_IDS.flight, axisId("AttitudeRegime")),
      new AxisRef(TENSOR_IDS.energy, axisId("StallMargin")),
      new AxisRef(TENSOR_IDS.controls, axisId("PitchLoad")),
      new AxisRef(TENSOR_IDS.maneuver, axisId("ManeuverPattern")),
    ], [
      this.hazardClass, this.severity, this.recoveryProfile, this.urgency,
      this.confidence, this.authorityRequest,
    ], "Encoder", modelVersion("intuition-v1"), this.profile.version);
  }

  propose(observation: IntuitionObservation, id: FrameId): IntuitionProposal {
    assertPerceptionOnly(observation);
    const tick = observation.tick;
    const energy = observation.energy;
    const maneuver = observation.maneuver;
    const stall = energy.activation(axisId("StallMargin"));
    const asymmetry = energy.activation(axisId("WingAsymmetry"));
    const departure = energy.activation(axisId("DepartureState"));
    const trend = energy.activation(axisId("EnergyTrend"));
    const kinetic = energy.activation(axisId("KineticReserve"));
    const energyConfidence = energy.activation(axisId("Confidence")).dominant;
    const maneuverConfidence = maneuver.activation(axisId("Confidence")).dominant;
    const attitude = maneuver.activation(axisId("AttitudeRegime"));
    const flightConfidence = observation.flight.activation(
      axisId("Confidence")).dominant;

    // Hazard assessment (deterministic over perception classifications).
    let hazardIndex = 0;
    let reason = "nominal";
    let hazardKnown = true;
    if (observation.actuatorHealth?.fault === true) {
      hazardIndex = HAZARD_LABELS.indexOf("actuator or sensor fault");
      reason = "actuator-fault-observed";
    } else if (departure.valid && !departure.isUnknown()
               && [3, 4].includes(departure.dominant)) {
      hazardIndex = HAZARD_LABELS.indexOf("established departure");
      reason = "departure-state-established";
    } else if (departure.valid && !departure.isUnknown()
               && [1, 2].includes(departure.dominant)) {
      hazardIndex = HAZARD_LABELS.indexOf("incipient spin");
      reason = "departure-state-incipient";
    } else if (stall.valid && !stall.isUnknown()
               && stall.dominant === 5) {
      const asymmetric = asymmetry.valid && !asymmetry.isUnknown()
        && [1, 2, 3, 4].includes(asymmetryDominant(asymmetry.values));
      hazardIndex = HAZARD_LABELS.indexOf(
        asymmetric ? "asymmetric stall" : "stall");
      reason = asymmetric ? "stalled-with-asymmetry" : "stalled";
    } else if (stall.valid && !stall.isUnknown()
               && [3, 4].includes(stall.dominant)) {
      hazardIndex = HAZARD_LABELS.indexOf("stall warning");
      reason = "stall-margin-warning";
    } else if (attitude.valid && !attitude.isUnknown()
               && [1, 2].includes(attitude.dominant)) {
      hazardIndex = HAZARD_LABELS.indexOf("unusual attitude");
      reason = "attitude-regime-unusual";
    } else if (trend.valid && !trend.isUnknown()
               && [0, 1].includes(trend.dominant)
               && kinetic.valid && !kinetic.isUnknown()
               && [0, 1].includes(kinetic.dominant)) {
      hazardIndex = HAZARD_LABELS.indexOf("low-energy trend");
      reason = "energy-trend-and-kinetic-reserve-low";
    } else if ((flightConfidence === 0 || energyConfidence === 0)
               && !stall.isUnknown()) {
      hazardIndex = HAZARD_LABELS.indexOf("actuator or sensor fault");
      reason = "core-perception-unavailable";
    } else if (stall.isUnknown() && departure.isUnknown()
               && energyConfidence <= 1) {
      hazardKnown = false;
      hazardIndex = HAZARD_LABELS.indexOf("unknown");
      reason = "hazard-evidence-unavailable";
    }

    // Severity, urgency, authority.
    const hazard = HAZARD_LABELS[hazardIndex];
    let severityIndex = 0;
    let urgencyIndex = 0;
    let authorityIndex = 0;
    let profileName: string | null = null;
    let valid = hazardKnown;
    if (hazard === "low-energy trend") {
      severityIndex = 1; urgencyIndex = 1; authorityIndex = 1;
    } else if (hazard === "stall warning") {
      severityIndex = 2; urgencyIndex = 2; authorityIndex = 1;
      profileName = "synthetic:push-reduce-aoa";
    } else if (hazard === "stall" || hazard === "asymmetric stall") {
      severityIndex = 4; urgencyIndex = 3; authorityIndex = 2;
      profileName = "synthetic:push-reduce-aoa";
    } else if (hazard === "incipient spin"
               || hazard === "established departure") {
      severityIndex = 4; urgencyIndex = 3; authorityIndex = 2;
      profileName = "synthetic:push-reduce-aoa";
    } else if (hazard === "unusual attitude") {
      severityIndex = 3; urgencyIndex = 2; authorityIndex = 2;
      profileName = "synthetic:wings-level-recover";
    } else if (hazard === "actuator or sensor fault") {
      severityIndex = 3; urgencyIndex = 2; authorityIndex = 1;
    } else if (hazard === "unknown") {
      severityIndex = 0; urgencyIndex = 0; authorityIndex = 0;
    }

    // A configured profile must exist; otherwise the proposal abstains.
    let recoveryIndex: number;
    if (profileName === null) {
      recoveryIndex = 0;                 // "none"
    } else if (this.profile.recoveryProfiles.includes(profileName)) {
      recoveryIndex = 1 + this.profile.recoveryProfiles.indexOf(profileName);
    } else {
      recoveryIndex = this.recoveryProfile.cardinality - 1;  // "unknown"
      valid = false;
      reason = "recovery-profile-unconfigured";
    }
    if (!hazardKnown) {
      valid = false;
    }

    const confidenceClass = hazardKnown
      ? Math.min(energyConfidence, maneuverConfidence) : 0;
    const activations = new Map<AxisId, AxisActivation>();
    const hazardValues = new Float64Array(HAZARD_LABELS.length);
    hazardValues[hazardIndex] = hazardKnown ? 1.0 : 0.0;
    activations.set(this.hazardClass.id,
      hazardKnown
        ? AxisActivation.create(this.hazardClass, hazardValues, {
          observedAtTick: tick, confidence: confidenceClass === 3 ? 1.0 : 0.6,
          sourceIds: [`hazard:${reason}`] })
        : AxisActivation.unknown(this.hazardClass, tick,
          `unknown:${reason}`));
    activations.set(this.severity.id, AxisActivation.create(
      this.severity, oneHot(severityIndex, 5),
      { observedAtTick: tick, sourceIds: [`hazard:${reason}`] }));
    activations.set(this.recoveryProfile.id, AxisActivation.create(
      this.recoveryProfile, oneHot(recoveryIndex,
        this.recoveryProfile.cardinality),
      { observedAtTick: tick, sourceIds: [`hazard:${reason}`] }));
    activations.set(this.urgency.id, AxisActivation.create(
      this.urgency, oneHot(urgencyIndex, 4),
      { observedAtTick: tick, sourceIds: [`hazard:${reason}`] }));
    activations.set(this.confidence.id, confidenceActivation(
      this.confidence, confidenceClass, 3, tick, [`hazard:${reason}`]));
    activations.set(this.authorityRequest.id, AxisActivation.create(
      this.authorityRequest, oneHot(authorityIndex, 3),
      { observedAtTick: tick, sourceIds: [`hazard:${reason}`] }));

    const frame = assembleFrame(this.spec,
      frameId(`${id}:intuition`), tick, activations);
    return {
      proposalId: `${id}:intuition@${tick}`,
      simTick: tick,
      valid,
      hazardClass: hazard,
      severity: SEVERITY_LABELS[severityIndex],
      recoveryProfile: profileName,
      urgency: URGENCY_LABELS[urgencyIndex],
      confidenceClass,
      authorityRequest: AUTHORITY_REQUEST_LABELS[authorityIndex],
      reason,
      frame,
    };
  }
}

function asymmetryDominant(values: ArrayLike<number>): number {
  let best = -1;
  let bestValue = -1;
  for (let i = 0; i < values.length; i++) {
    if (values[i] > bestValue) {
      bestValue = values[i];
      best = i;
    }
  }
  return bestValue <= 0 ? -1 : best;
}
