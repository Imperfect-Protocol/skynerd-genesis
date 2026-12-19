/**
 * LocationTensor (M3): where the aircraft is relative to its navigation
 * frame and destination. Heading and ground track stay separate axes.
 * Missing navigation context (no target, no route, no fix-quality
 * channel) produces explicit unknown/unavailable classes — never a
 * neutral class.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, tensorId, modelVersion,
  TENSOR_IDS, frameId,
} from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AircraftProfile } from "../config/profile.js";
import { type PretrainedBrain } from "../learning/pretrained-brain.js";
import { softScalar, cyclicSectors, oneHot } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, unknownActivation,
} from "./common.js";
import { mToFt, wrapPi } from "../adapters/units.js";

export const ALTITUDE_BAND_LABELS = [
  "under 500 ft", "500-1000 ft", "1000-2000 ft", "2000-3000 ft",
  "3000-4000 ft", "4000-5000 ft", "5000-6000 ft", "above 6000 ft",
  "unknown",
] as const;

export const ROUTE_RELATION_LABELS = [
  "far left", "left", "slightly left", "on route", "slightly right",
  "right", "far right",
] as const;

export const FIX_CONFIDENCE_LABELS = [
  "unavailable", "low", "medium", "high",
] as const;

/** Optional navigation context the simulator does not model. */
export interface LocationContext {
  readonly targetBearingRad?: number;
  /** Signed cross-track angle from the route, rad, right positive. */
  readonly crossTrackRad?: number;
  /** Navigation-fix quality: 0 unavailable .. 3 high. */
  readonly fixQuality?: number;
}

export class LocationTensor {
  readonly spec: TensorSpec;
  readonly altitudeBand: AxisSpec;
  readonly headingSector: AxisSpec;
  readonly groundTrackSector: AxisSpec;
  readonly bearingToTarget: AxisSpec;
  readonly routeRelation: AxisSpec;
  readonly fixConfidence: AxisSpec;

  constructor(readonly profile: AircraftProfile) {
    this.altitudeBand = new AxisSpec(axisId("AltitudeBand"),
      ALTITUDE_BAND_LABELS, "Categorical", "ExplicitUnknown", "ft");
    this.headingSector = new AxisSpec(axisId("HeadingSector"),
      Array.from({ length: 16 }, (_, i) => `heading-${i * 22.5}`),
      "Cyclic", "ValidityMask", "rad", "world+north+X");
    this.groundTrackSector = new AxisSpec(axisId("GroundTrackSector"),
      Array.from({ length: 16 }, (_, i) => `track-${i * 22.5}`),
      "Cyclic", "ValidityMask", "rad", "world+north+X");
    this.bearingToTarget = new AxisSpec(axisId("BearingToTarget"),
      Array.from({ length: 16 }, (_, i) => `bearing-${i * 22.5}`),
      "Cyclic", "ValidityMask", "rad", "pilot-relative");
    this.routeRelation = new AxisSpec(axisId("RouteRelation"),
      ROUTE_RELATION_LABELS, "Categorical", "ValidityMask");
    this.fixConfidence = new AxisSpec(axisId("FixConfidence"),
      FIX_CONFIDENCE_LABELS, "Categorical", "ValidityMask");
    this.spec = new TensorSpec(TENSOR_IDS.location, [
      new AxisRef(tensorId("SensorFrame"), axisId("altitude")),
      new AxisRef(tensorId("SensorFrame"), axisId("heading")),
      new AxisRef(tensorId("SensorFrame"), axisId("ground_track")),
    ], [
      this.altitudeBand, this.headingSector, this.groundTrackSector,
      this.bearingToTarget, this.routeRelation, this.fixConfidence,
    ], "Encoder", modelVersion("location-v1"), this.profile.version);
  }

  observe(frame: SensorFrame, id: FrameId,
          context: LocationContext = {},
          pretrained?: PretrainedBrain): TensorFrame {
    const tick: SimTick = frame.tick;
    const activations = new Map<AxisId, AxisActivation>();

    // Altitude band: 8 physical bands + explicit unknown slot. A frozen
    // Stage A pretrained classifier initialises the encoder when present.
    const altitude = frame.get("altitude");
    const pretrainedBand = pretrained?.probabilities("AltitudeBand", frame);
    if (pretrainedBand !== null && pretrainedBand !== undefined
        && pretrainedBand.length === 8) {
      const values = new Float64Array(9);
      for (let i = 0; i < 8; i++) {
        values[i] = pretrainedBand[i];
      }
      activations.set(this.altitudeBand.id, AxisActivation.create(
        this.altitudeBand, values, {
          observedAtTick: tick,
          confidence: Math.max(...pretrainedBand),
          sourceIds: ["pretrained:AltitudeBand"],
        }));
    } else if (altitude !== undefined && altitude.valid) {
      const feet = mToFt(altitude.value);
      const edges = this.profile.altitudeBandEdgesFt;
      let band = 0;
      while (band < edges.length && feet >= edges[band]) {
        band += 1;
      }
      const values = oneHot(band, 9);   // slot 8 = unknown, zero while valid
      activations.set(this.altitudeBand.id, AxisActivation.create(
        this.altitudeBand, values, { observedAtTick: tick,
          sourceIds: [altitude.source] }));
    } else {
      activations.set(this.altitudeBand.id,
        unknownActivation(this.altitudeBand, tick, "altitude-missing"));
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

    const track = frame.get("ground_track");
    if (track !== undefined && track.valid) {
      activations.set(this.groundTrackSector.id, AxisActivation.create(
        this.groundTrackSector, cyclicSectors(track.value, 16),
        { observedAtTick: tick, sourceIds: [track.source] }));
    } else {
      activations.set(this.groundTrackSector.id,
        unknownActivation(this.groundTrackSector, tick, "track-missing"));
    }

    // Bearing to target: valid only when a target exists and heading is valid.
    if (context.targetBearingRad !== undefined && heading !== undefined
        && heading.valid) {
      const delta = wrapPi(context.targetBearingRad - heading.value);
      activations.set(this.bearingToTarget.id, AxisActivation.create(
        this.bearingToTarget, cyclicSectors(delta, 16),
        { observedAtTick: tick, sourceIds: ["context:target-bearing"] }));
    } else {
      activations.set(this.bearingToTarget.id,
        unknownActivation(this.bearingToTarget, tick, "no-target"));
    }

    if (context.crossTrackRad !== undefined) {
      activations.set(this.routeRelation.id, AxisActivation.create(
        this.routeRelation,
        softScalar(context.crossTrackRad, this.profile.routeRelationCentresRad),
        { observedAtTick: tick, sourceIds: ["context:cross-track"] }));
    } else {
      activations.set(this.routeRelation.id,
        unknownActivation(this.routeRelation, tick, "no-route"));
    }

    const fix = context.fixQuality;
    const fixValues = fix !== undefined && fix >= 0 && fix <= 3
      ? oneHot(Math.floor(fix), 4) : oneHot(0, 4);
    activations.set(this.fixConfidence.id, AxisActivation.create(
      this.fixConfidence, fixValues,
      { observedAtTick: tick, confidence: fix !== undefined ? 1.0 : 0.0,
        sourceIds: ["context:fix-quality"] }));

    return assembleFrame(this.spec, frameId(`${frame.frameId}:location`),
      tick, activations);
  }
}
