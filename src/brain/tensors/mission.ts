/**
 * MissionTensor (M5): a schema-validated typed MissionRequest becomes a
 * MissionProposal — a reference proposal, never a servo or surface
 * command. Raw text/natural language is not a runtime control signal;
 * there is no text path here at all. Malformed, expired, unauthorised or
 * infeasible requests are rejected with explicit reason codes.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SimTick, assertTick } from "../core/sim-time.js";
import { type AircraftProfile } from "../config/profile.js";
import { softScalar, cyclicSectors, oneHot } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";
import { type TensorFrame as Frame } from "../core/tensor.js";
import { ftToM, degToRad, wrapPi } from "../adapters/units.js";

export const MISSION_MODES = [
  "hold", "navigate", "climb", "descend", "turn left", "turn right",
  "return home", "recover", "abstain",
] as const;
export const DESIRED_ALTITUDE_DELTA_LABELS = [
  "strong descend", "descend", "slight descend", "level", "slight climb",
  "climb", "strong climb",
] as const;
export const ROUTE_PHASE_LABELS = [
  "departure", "enroute", "climb", "descent", "arrival",
] as const;
export const PRIORITY_LABELS = ["low", "normal", "high"] as const;
export const MISSION_INTENTS = [
  "navigate", "hold", "climb", "descend", "return_home", "recover",
] as const;
export type MissionIntent = (typeof MISSION_INTENTS)[number];

export type MissionRejectReason =
  | "malformed"
  | "expired"
  | "not-yet-valid"
  | "unauthorised"
  | "infeasible"
  | "unsupported-frame";

export interface MissionTarget {
  readonly waypointId?: string;
  readonly coordinate?: { readonly x: number; readonly y: number;
                          readonly z: number };
  readonly coordinateFrame: "world";
}

export interface MissionRequest {
  readonly requestId: string;
  readonly intent: MissionIntent;
  readonly target: MissionTarget;
  readonly targetAltitude?: { readonly value: number;
    readonly unit: "m" | "ft"; readonly datum: "msl" | "agl" };
  readonly targetTrack?: { readonly value: number;
    readonly unit: "rad" | "deg"; readonly reference: "true" };
  readonly targetSpeed?: { readonly value: number;
    readonly unit: "m/s" | "kt"; readonly speedType: "ias" | "tas" | "ground" };
  readonly routeConstraints: readonly string[];
  readonly allowedModes: readonly string[];
  readonly priority: "low" | "normal" | "high";
  readonly validFrom: SimTick;
  readonly expiresAt: SimTick;
  readonly issuer: string;
  readonly operatorApproval: "approved" | "pending" | "rejected";
}

export type ValidationResult =
  | { readonly ok: true }
  | { readonly ok: false; readonly reason: MissionRejectReason };

/** Validate a candidate request against schema, time, authority, envelope. */
export function validateMissionRequest(candidate: unknown, nowTick: SimTick,
                                       profile: AircraftProfile): ValidationResult {
  const reject = (reason: MissionRejectReason): ValidationResult =>
    ({ ok: false, reason });
  if (typeof candidate !== "object" || candidate === null) {
    return reject("malformed");
  }
  const request = candidate as Partial<MissionRequest>;
  if (typeof request.requestId !== "string" || request.requestId.length === 0
      || typeof request.issuer !== "string" || request.issuer.length === 0
      || !MISSION_INTENTS.includes(request.intent as MissionIntent)
      || !["low", "normal", "high"].includes(request.priority ?? "")
      || !Array.isArray(request.routeConstraints)
      || !Array.isArray(request.allowedModes)
      || request.allowedModes.length === 0
      || !Number.isSafeInteger(request.validFrom)
      || !Number.isSafeInteger(request.expiresAt)
      || request.expiresAt! <= request.validFrom!) {
    return reject("malformed");
  }
  const target = request.target;
  if (typeof target !== "object" || target === null
      || target.coordinateFrame !== "world"
      || (typeof target.waypointId !== "string"
          && !(typeof target.coordinate === "object"
               && target.coordinate !== null
               && Number.isFinite(target.coordinate.x)
               && Number.isFinite(target.coordinate.y)
               && Number.isFinite(target.coordinate.z)))) {
    return reject(target !== undefined && target.coordinateFrame !== undefined
      && target.coordinateFrame !== "world" ? "unsupported-frame"
      : "malformed");
  }
  if (request.targetAltitude !== undefined) {
    const alt = request.targetAltitude;
    if (!Number.isFinite(alt.value)
        || !["m", "ft"].includes(alt.unit)
        || !["msl", "agl"].includes(alt.datum)) {
      return reject("malformed");
    }
    const metres = alt.unit === "ft" ? ftToM(alt.value) : alt.value;
    if (metres < 0 || metres > 20000) {
      return reject("infeasible");
    }
  }
  if (request.targetTrack !== undefined) {
    const track = request.targetTrack;
    if (!Number.isFinite(track.value)
        || !["rad", "deg"].includes(track.unit)
        || track.reference !== "true") {
      return reject("malformed");
    }
  }
  if (request.targetSpeed !== undefined) {
    const speed = request.targetSpeed;
    if (!Number.isFinite(speed.value)
        || !["m/s", "kt"].includes(speed.unit)
        || !["ias", "tas", "ground"].includes(speed.speedType)) {
      return reject("malformed");
    }
    const mps = speed.unit === "kt" ? speed.value * 0.514444 : speed.value;
    if (mps < profile.envelope.minSpeedMps * 0.5
        || mps > profile.envelope.maxSpeedMps * 1.2) {
      return reject("infeasible");
    }
  }
  if (request.operatorApproval !== "approved") {
    return reject("unauthorised");
  }
  assertTick(nowTick);
  if (nowTick < request.validFrom!) {
    return reject("not-yet-valid");
  }
  if (nowTick >= request.expiresAt!) {
    return reject("expired");
  }
  return { ok: true };
}

/** The typed reference proposal MissionTensor emits (never a servo command). */
export interface MissionProposal {
  readonly proposalId: string;
  readonly requestId: string;
  readonly simTick: SimTick;
  readonly valid: boolean;
  readonly rejectionReason?: MissionRejectReason;
  readonly mode: (typeof MISSION_MODES)[number];
  readonly desiredTrackRad: number | null;
  readonly desiredAltitudeDeltaM: number | null;
  readonly desiredSpeedRegime: number | null;
  readonly routePhase: (typeof ROUTE_PHASE_LABELS)[number];
  readonly priority: (typeof PRIORITY_LABELS)[number];
  readonly confidenceClass: number;
  readonly frame: TensorFrame;
}

export interface MissionContext {
  /** Current aircraft position, if available, for bearing computation. */
  readonly currentPosition?: { readonly x: number; readonly y: number;
                               readonly z: number };
  /** Current altitude in metres (when raw state is available). */
  readonly currentAltitudeM?: number;
}

const MODE_BY_INTENT: Record<MissionIntent,
  (typeof MISSION_MODES)[number]> = {
  navigate: "navigate", hold: "hold", climb: "climb", descend: "descend",
  return_home: "return home", recover: "recover",
};

const BAND_REPRESENTATIVE_FT = [250, 750, 1500, 2500, 3500, 4500, 5500, 7000];

export class MissionTensor {
  readonly spec: TensorSpec;
  readonly missionMode: AxisSpec;
  readonly desiredTrack: AxisSpec;
  readonly desiredAltitudeDelta: AxisSpec;
  readonly desiredSpeedRegime: AxisSpec;
  readonly routePhase: AxisSpec;
  readonly priority: AxisSpec;
  readonly confidence: AxisSpec;

  constructor(readonly profile: AircraftProfile) {
    this.missionMode = new AxisSpec(axisId("MissionMode"), MISSION_MODES,
      "Categorical", "ValidityMask");
    this.desiredTrack = new AxisSpec(axisId("DesiredTrack"),
      Array.from({ length: 16 }, (_, i) => `track-${i * 22.5}`),
      "Cyclic", "ValidityMask", "rad", "world+north+X");
    this.desiredAltitudeDelta = new AxisSpec(axisId("DesiredAltitudeDelta"),
      DESIRED_ALTITUDE_DELTA_LABELS, "Categorical", "ValidityMask", "m");
    this.desiredSpeedRegime = new AxisSpec(axisId("DesiredSpeedRegime"),
      ["very low", "low", "moderately low", "nominal", "moderately high",
       "high", "very high"], "Categorical", "ValidityMask", "m/s");
    this.routePhase = new AxisSpec(axisId("RoutePhase"), ROUTE_PHASE_LABELS,
      "Categorical", "ValidityMask");
    this.priority = new AxisSpec(axisId("Priority"), PRIORITY_LABELS,
      "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.mission, [
      new AxisRef(TENSOR_IDS.location, axisId("AltitudeBand")),
      new AxisRef(TENSOR_IDS.flight, axisId("HeadingSector")),
      new AxisRef(TENSOR_IDS.flight, axisId("SpeedRegime")),
    ], [
      this.missionMode, this.desiredTrack, this.desiredAltitudeDelta,
      this.desiredSpeedRegime, this.routePhase, this.priority,
      this.confidence,
    ], "Encoder", modelVersion("mission-v1"), this.profile.version);
  }

  propose(request: unknown, nowTick: SimTick, locationFrame: Frame,
          flightFrame: Frame, context: MissionContext = {}): MissionProposal {
    const validation = validateMissionRequest(request, nowTick, this.profile);
    if (!validation.ok) {
      return this.abstain(request, nowTick, locationFrame, validation.reason);
    }
    const valid = request as MissionRequest;
    const activations = new Map<AxisId, AxisActivation>();
    const tick = nowTick;
    const mode = MODE_BY_INTENT[valid.intent];
    activations.set(this.missionMode.id, AxisActivation.create(
      this.missionMode, oneHot(MISSION_MODES.indexOf(mode), 9),
      { observedAtTick: tick, sourceIds: [`mission:${valid.requestId}`] }));

    // Desired track: explicit target track, else bearing to a coordinate.
    let trackRad: number | null = null;
    if (valid.targetTrack !== undefined) {
      trackRad = valid.targetTrack.unit === "deg"
        ? degToRad(valid.targetTrack.value) : valid.targetTrack.value;
    } else if (valid.target.coordinate !== undefined
               && context.currentPosition !== undefined) {
      const dx = valid.target.coordinate.x - context.currentPosition.x;
      const dy = valid.target.coordinate.y - context.currentPosition.y;
      trackRad = Math.atan2(dy, dx);
    }
    if (trackRad !== null) {
      activations.set(this.desiredTrack.id, AxisActivation.create(
        this.desiredTrack, cyclicSectors(wrapPi(trackRad), 16),
        { observedAtTick: tick, sourceIds: ["mission:target-track"] }));
    } else {
      activations.set(this.desiredTrack.id,
        unknownActivation(this.desiredTrack, tick, "no-track"));
    }

    // Desired altitude delta from current altitude vs target altitude.
    let altitudeDelta: number | null = null;
    let currentAltitude = context.currentAltitudeM
      ?? context.currentPosition?.z ?? null;
    if (currentAltitude === null && locationFrame.spec.tensorId
        === TENSOR_IDS.location) {
      const band = locationFrame.activation(axisId("AltitudeBand"));
      if (!band.isUnknown() && band.dominant >= 0 && band.dominant < 8) {
        currentAltitude = BAND_REPRESENTATIVE_FT[band.dominant] / 3.28084;
      }
    }
    if (valid.targetAltitude !== undefined && currentAltitude !== null) {
      const targetM = valid.targetAltitude.unit === "ft"
        ? ftToM(valid.targetAltitude.value) : valid.targetAltitude.value;
      altitudeDelta = targetM - currentAltitude;
      activations.set(this.desiredAltitudeDelta.id, AxisActivation.create(
        this.desiredAltitudeDelta,
        softScalar(altitudeDelta, this.profile.missionAltitudeDeltaCentresM),
        { observedAtTick: tick, sourceIds: ["mission:target-altitude"] }));
    } else {
      activations.set(this.desiredAltitudeDelta.id,
        unknownActivation(this.desiredAltitudeDelta, tick, "no-altitude-delta"));
    }

    let speedRegime: number | null = null;
    if (valid.targetSpeed !== undefined) {
      const mps = valid.targetSpeed.unit === "kt"
        ? valid.targetSpeed.value * 0.514444 : valid.targetSpeed.value;
      const values = softScalar(mps, this.profile.speedCentresMps);
      speedRegime = values.indexOf(Math.max(...values));
      activations.set(this.desiredSpeedRegime.id, AxisActivation.create(
        this.desiredSpeedRegime, values,
        { observedAtTick: tick, sourceIds: ["mission:target-speed"] }));
    } else {
      activations.set(this.desiredSpeedRegime.id,
        unknownActivation(this.desiredSpeedRegime, tick, "no-target-speed"));
    }

    const routePhase = valid.intent === "climb" ? 2
      : valid.intent === "descend" ? 3
      : valid.intent === "hold" ? 1
      : valid.intent === "recover" ? 4 : 1;
    activations.set(this.routePhase.id, AxisActivation.create(
      this.routePhase, oneHot(routePhase, 5),
      { observedAtTick: tick, sourceIds: [`mission:${valid.requestId}`] }));
    activations.set(this.priority.id, AxisActivation.create(
      this.priority, oneHot(PRIORITY_LABELS.indexOf(valid.priority), 3),
      { observedAtTick: tick, sourceIds: [`mission:${valid.requestId}`] }));

    const core = [locationFrame, flightFrame];
    const validCore = core.filter((frame) => frame !== undefined
      && frame.axisOrder.length > 0).length;
    activations.set(this.confidence.id,
      confidenceActivation(this.confidence, validCore, core.length, tick,
        [`mission:${valid.requestId}`]));

    const frame = assembleFrame(this.spec, frameId(`${tick}:mission:${valid.requestId}`),
      tick, activations);
    return {
      proposalId: `${valid.requestId}@${tick}`,
      requestId: valid.requestId,
      simTick: tick,
      valid: true,
      mode,
      desiredTrackRad: trackRad,
      desiredAltitudeDeltaM: altitudeDelta,
      desiredSpeedRegime: speedRegime,
      routePhase: ROUTE_PHASE_LABELS[routePhase],
      priority: valid.priority,
      confidenceClass: 3,
      frame,
    };
  }

  private abstain(request: unknown, nowTick: SimTick, locationFrame: Frame,
                  reason: MissionRejectReason): MissionProposal {
    const tick = nowTick;
    const requestId = typeof request === "object" && request !== null
      && typeof (request as { requestId?: unknown }).requestId === "string"
      ? (request as { requestId: string }).requestId : "invalid";
    const activations = new Map<AxisId, AxisActivation>();
    const abstainIndex = MISSION_MODES.indexOf("abstain");
    activations.set(this.missionMode.id, AxisActivation.create(
      this.missionMode, oneHot(abstainIndex, 9),
      { observedAtTick: tick, confidence: 0.0,
        sourceIds: [`rejected:${reason}`] }));
    for (const axis of [this.desiredTrack, this.desiredAltitudeDelta,
      this.desiredSpeedRegime, this.routePhase, this.priority]) {
      activations.set(axis.id, unknownActivation(axis, tick, `rejected:${reason}`));
    }
    activations.set(this.confidence.id,
      confidenceActivation(this.confidence, 0, 1, tick, [`rejected:${reason}`]));
    const frame = assembleFrame(this.spec,
      frameId(`${tick}:mission:rejected:${requestId}`), tick, activations);
    void locationFrame;
    return {
      proposalId: `${requestId}@${tick}:rejected`,
      requestId,
      simTick: tick,
      valid: false,
      rejectionReason: reason,
      mode: "abstain",
      desiredTrackRad: null,
      desiredAltitudeDeltaM: null,
      desiredSpeedRegime: null,
      routePhase: "enroute",
      priority: "normal",
      confidenceClass: 0,
      frame,
    };
  }
}
