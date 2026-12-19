/**
 * ActionArbiter (M6): the deterministic authority over Mission and
 * Intuition proposals. It is NOT a trainable tensor: it consumes typed
 * proposals and a safety/validity state only, holds no weights and
 * exposes no learning hook. The priority order is fixed:
 *
 *  1. Reject any output violating hard envelope/bounds/validity/freshness.
 *  2. High-confidence critical validated hazard + configured protective
 *     profile => select it and suspend/constrain Mission.
 *  3. Low sensor confidence, sensor disagreement or stale critical input
 *     => configured fallback/abstain and disable plasticity.
 *  4. Advisory/caution => constrain the Mission reference to the envelope.
 *  5. Otherwise accept the feasible Mission reference.
 *  6. No feasible reference => abstain/fallback.
 */
import { type DecisionId, decisionId } from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile } from "../config/profile.js";
import {
  type MissionProposal, type MissionRejectReason,
} from "../tensors/mission.js";
import { type IntuitionProposal } from "../tensors/intuition.js";
import {
  guardReference, referenceInsideEnvelope,
} from "./envelope-guard.js";
import { fallbackReference } from "./fallback-policy.js";

export type ArbiterReasonCode =
  | "MISSION_ACCEPTED"
  | "MISSION_ACCEPTED_WITH_CONSTRAINT"
  | "PROTECTIVE_OVERRIDE"
  | "FALLBACK_LOW_CONFIDENCE"
  | "FALLBACK_SENSOR_DISAGREEMENT"
  | "FALLBACK_STALE_INPUT"
  | "FALLBACK_ACTUATOR_FAULT"
  | "FALLBACK_UNKNOWN_PROFILE"
  | "MISSION_REJECTED_MALFORMED"
  | "MISSION_REJECTED_EXPIRED"
  | "MISSION_REJECTED_UNAUTHORISED"
  | "MISSION_REJECTED_OTHER"
  | "ABSTAIN_NO_FEASIBLE_REFERENCE";

export interface SafetyState {
  readonly sensorsValid: boolean;
  readonly sensorConfidenceClass: number;   // 0..3
  readonly sensorsDisagree: boolean;
  readonly criticalInputStale: boolean;
  readonly actuatorFault: boolean;
  readonly actuatorSaturated: boolean;
}

export interface ArbiterInput {
  readonly simTick: SimTick;
  readonly mission: MissionProposal;
  readonly intuition: IntuitionProposal;
  readonly safety: SafetyState;
}

export interface AcceptedReference {
  readonly decisionId: DecisionId;
  readonly simTick: SimTick;
  readonly source: "mission" | "intuition" | "fallback" | "abstain";
  readonly mode: string;
  readonly desiredTrackRad: number | null;
  readonly desiredAltitudeDeltaM: number | null;
  readonly desiredSpeedRegime: number | null;
  readonly recoveryProfile: string | null;
  readonly constraintsApplied: readonly string[];
  readonly reason: ArbiterReasonCode;
  readonly missionProposalId: string | null;
  readonly intuitionProposalId: string | null;
  readonly agreement: "agree" | "neutral" | "conflict";
  readonly rejected: readonly string[];
  readonly learningAllowed: boolean;
}

const REJECTION_CODE: Record<MissionRejectReason, ArbiterReasonCode> = {
  malformed: "MISSION_REJECTED_MALFORMED",
  expired: "MISSION_REJECTED_EXPIRED",
  "not-yet-valid": "MISSION_REJECTED_EXPIRED",
  unauthorised: "MISSION_REJECTED_UNAUTHORISED",
  infeasible: "MISSION_REJECTED_OTHER",
  "unsupported-frame": "MISSION_REJECTED_OTHER",
};

export class ActionArbiter {
  constructor(readonly profile: AircraftProfile) {}

  decide(input: ArbiterInput): AcceptedReference {
    const { mission, intuition, safety, simTick } = input;
    const rejected: string[] = [];
    const constraints: string[] = [];
    const agreement = this.agreementOf(mission, intuition);
    const base = {
      decisionId: decisionId(`decision-${simTick}-${mission.requestId}`),
      simTick,
      missionProposalId: mission.requestId,
      intuitionProposalId: intuition.proposalId,
      agreement,
    };

    // (3-pre) Actuator fault/saturation: configured simulator fallback
    // and frozen learning paths.
    if (safety.actuatorFault || safety.actuatorSaturated) {
      rejected.push("mission", "intuition");
      return this.fallback(base, "FALLBACK_ACTUATOR_FAULT", rejected,
        ["actuator_fault_or_saturation"], false);
    }

    // (2) High-confidence critical validated hazard with configured profile.
    const critical = intuition.severity === "critical"
      && intuition.confidenceClass
         >= this.profile.arbiter.protectiveHazardMinConfidenceClass
      && (intuition.valid
          || intuition.reason === "recovery-profile-unconfigured");
    if (critical) {
      const configured = intuition.valid
        && intuition.recoveryProfile !== null
        && this.profile.recoveryProfiles.includes(intuition.recoveryProfile);
      if (configured) {
        constraints.push("mission_suspended");
        rejected.push("mission");
        return {
          ...base,
          source: "intuition",
          mode: "protective",
          desiredTrackRad: null,
          desiredAltitudeDeltaM: null,
          desiredSpeedRegime: null,
          recoveryProfile: intuition.recoveryProfile,
          constraintsApplied: constraints,
          reason: "PROTECTIVE_OVERRIDE",
          rejected,
          learningAllowed: safety.sensorsValid
            && safety.sensorConfidenceClass
               >= this.profile.arbiter.minSensorConfidenceClass
            && !safety.sensorsDisagree && !safety.criticalInputStale,
        };
      }
      // (A7) Unknown recovery profile: reject profile, use fallback.
      rejected.push("intuition:unknown_recovery_profile");
      return this.fallback(base, "FALLBACK_UNKNOWN_PROFILE", rejected,
        constraints, false);
    }

    // (3) Sensor confidence / disagreement / stale critical input.
    if (!safety.sensorsValid
        || safety.sensorConfidenceClass
           < this.profile.arbiter.minSensorConfidenceClass) {
      rejected.push("mission", "intuition");
      return this.fallback(base, "FALLBACK_LOW_CONFIDENCE", rejected,
        constraints, false);
    }
    if (safety.sensorsDisagree) {
      rejected.push("mission", "intuition");
      return this.fallback(base, "FALLBACK_SENSOR_DISAGREEMENT", rejected,
        constraints, false);
    }
    if (safety.criticalInputStale) {
      rejected.push("mission", "intuition");
      return this.fallback(base, "FALLBACK_STALE_INPUT", rejected,
        constraints, false);
    }

    // (1/6) Mission validity and feasibility.
    if (!mission.valid) {
      rejected.push("mission");
      const reason = mission.rejectionReason !== undefined
        ? REJECTION_CODE[mission.rejectionReason]
        : "MISSION_REJECTED_OTHER";
      // Without a feasible mission reference we abstain.
      return this.abstain(base, reason, rejected, constraints);
    }

    // (4) Advisory/caution from Intuition constrains Mission to the envelope.
    const advisory = intuition.valid
      && (intuition.severity === "advisory"
          || intuition.severity === "caution"
          || intuition.severity === "warning");
    const guarded = guardReference({
      desiredAltitudeDeltaM: mission.desiredAltitudeDeltaM,
      desiredSpeedRegime: mission.desiredSpeedRegime,
    }, this.profile);
    if (!referenceInsideEnvelope(guarded, this.profile)) {
      rejected.push("mission:envelope");
      return this.fallback(base, "MISSION_REJECTED_OTHER", rejected,
        constraints, true);
    }
    if (guarded.wasClamped) {
      for (const constraint of guarded.constraints) {
        constraints.push(constraint);
      }
    }
    if (advisory) {
      constraints.push(`intuition_${intuition.severity}`);
    }
    const constrained = advisory || guarded.wasClamped;
    if (constrained) {
      return {
        ...base,
        source: "mission",
        mode: mission.mode,
        desiredTrackRad: mission.desiredTrackRad,
        desiredAltitudeDeltaM: guarded.desiredAltitudeDeltaM,
        desiredSpeedRegime: guarded.desiredSpeedRegime,
        recoveryProfile: null,
        constraintsApplied: constraints,
        reason: "MISSION_ACCEPTED_WITH_CONSTRAINT",
        rejected,
        learningAllowed: true,
      };
    }

    // (5) Accept the feasible Mission reference.
    return {
      ...base,
      source: "mission",
      mode: mission.mode,
      desiredTrackRad: mission.desiredTrackRad,
      desiredAltitudeDeltaM: guarded.desiredAltitudeDeltaM,
      desiredSpeedRegime: guarded.desiredSpeedRegime,
      recoveryProfile: null,
      constraintsApplied: constraints,
      reason: "MISSION_ACCEPTED",
      rejected,
      learningAllowed: true,
    };
  }

  private agreementOf(mission: MissionProposal,
                      intuition: IntuitionProposal):
    "agree" | "neutral" | "conflict" {
    const protective = intuition.valid
      && intuition.authorityRequest === "request protective override";
    const missionActive = mission.valid && mission.mode !== "abstain";
    if (protective && missionActive && mission.mode !== "recover") {
      return "conflict";
    }
    if (mission.mode === "recover" && intuition.valid
        && intuition.authorityRequest !== "none") {
      return "agree";
    }
    if (missionActive && intuition.severity === "none") {
      return "agree";
    }
    return "neutral";
  }

  private fallback(base: {
    decisionId: DecisionId; simTick: SimTick;
    missionProposalId: string; intuitionProposalId: string;
    agreement: "agree" | "neutral" | "conflict";
  }, reason: ArbiterReasonCode, rejected: readonly string[],
    constraints: readonly string[], learningAllowed: boolean):
    AcceptedReference {
    const fallback = fallbackReference();
    return {
      ...base,
      source: "fallback",
      mode: fallback.mode,
      desiredTrackRad: fallback.desiredTrackRad,
      desiredAltitudeDeltaM: fallback.desiredAltitudeDeltaM,
      desiredSpeedRegime: fallback.desiredSpeedRegime,
      recoveryProfile: fallback.recoveryProfile,
      constraintsApplied: [...constraints, fallback.description],
      reason,
      rejected: [...rejected],
      learningAllowed,
    };
  }

  private abstain(base: {
    decisionId: DecisionId; simTick: SimTick;
    missionProposalId: string; intuitionProposalId: string;
    agreement: "agree" | "neutral" | "conflict";
  }, missionReason: ArbiterReasonCode, rejected: readonly string[],
    constraints: readonly string[]):
    AcceptedReference {
    return {
      ...base,
      source: "abstain",
      mode: "abstain",
      desiredTrackRad: null,
      desiredAltitudeDeltaM: null,
      desiredSpeedRegime: null,
      recoveryProfile: null,
      constraintsApplied: [...constraints],
      reason: missionReason,
      rejected: [...rejected],
      learningAllowed: false,
    };
  }
}
