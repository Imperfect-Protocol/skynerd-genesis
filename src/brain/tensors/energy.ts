/**
 * EnergyTensor (M4, ADR-005): energy and aerodynamic margin. StallMargin
 * is AoA-relative-to-critical-AoA (never airspeed alone); WingAsymmetry
 * and DepartureState require their configured directional evidence and
 * stay explicit `unknown` otherwise. All thresholds are profile values
 * of the synthetic battle-C172 model.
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
import { softScalar } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";

export const RESERVE_LABELS = [
  "very low", "low", "nominal", "high", "very high",
] as const;
export const ENERGY_TREND_LABELS = [
  "rapid loss", "loss", "steady", "gain", "rapid gain",
] as const;
export const STALL_MARGIN_LABELS = [
  "comfortable", "reducing", "caution", "warning", "critical", "stalled",
  "recovering", "unknown",
] as const;
export const WING_ASYMMETRY_LABELS = [
  "balanced", "developing left", "pronounced left", "developing right",
  "pronounced right", "unknown",
] as const;
export const DEPARTURE_STATE_LABELS = [
  "no departure", "incipient left", "incipient right",
  "established autorotation left", "established autorotation right",
  "unknown",
] as const;
export const PROPULSIVE_MARGIN_LABELS = [
  "power deficit", "low", "nominal", "adequate", "excess",
] as const;

interface EnergySample {
  readonly tick: number;
  readonly specificEnergy: number;
}

export class EnergyTensor {
  readonly spec: TensorSpec;
  readonly kineticReserve: AxisSpec;
  readonly potentialReserve: AxisSpec;
  readonly energyTrend: AxisSpec;
  readonly stallMargin: AxisSpec;
  readonly wingAsymmetry: AxisSpec;
  readonly departureState: AxisSpec;
  readonly propulsiveMargin: AxisSpec;
  readonly confidence: AxisSpec;
  private readonly history: EnergySample[] = [];
  private previousAoa: number | null = null;
  private previousStallClass: number | null = null;
  private departureStartTick: number | null = null;
  private departureDirection = 1;

  constructor(readonly profile: AircraftProfile) {
    this.kineticReserve = new AxisSpec(axisId("KineticReserve"),
      RESERVE_LABELS, "Categorical", "ValidityMask", "m/s");
    this.potentialReserve = new AxisSpec(axisId("PotentialReserve"),
      RESERVE_LABELS, "Categorical", "ValidityMask", "m");
    this.energyTrend = new AxisSpec(axisId("EnergyTrend"),
      ENERGY_TREND_LABELS, "Categorical", "ValidityMask", "m/s");
    this.stallMargin = new AxisSpec(axisId("StallMargin"),
      STALL_MARGIN_LABELS, "Categorical", "ExplicitUnknown", "rad");
    this.wingAsymmetry = new AxisSpec(axisId("WingAsymmetry"),
      WING_ASYMMETRY_LABELS, "Categorical", "ExplicitUnknown", "rad");
    this.departureState = new AxisSpec(axisId("DepartureState"),
      DEPARTURE_STATE_LABELS, "Categorical", "ExplicitUnknown");
    this.propulsiveMargin = new AxisSpec(axisId("PropulsiveMargin"),
      PROPULSIVE_MARGIN_LABELS, "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.energy, [
      new AxisRef(tensorId("SensorFrame"), axisId("altitude")),
      new AxisRef(tensorId("SensorFrame"), axisId("airspeed")),
      new AxisRef(tensorId("SensorFrame"), axisId("vertical_speed")),
      new AxisRef(tensorId("SensorFrame"), axisId("aoa")),
      new AxisRef(tensorId("SensorFrame"), axisId("sideslip")),
      new AxisRef(tensorId("SensorFrame"), axisId("roll_rate")),
      new AxisRef(tensorId("SensorFrame"), axisId("yaw_rate")),
      new AxisRef(tensorId("SensorFrame"), axisId("throttle_position")),
      new AxisRef(tensorId("SensorFrame"), axisId("load_factor")),
    ], [
      this.kineticReserve, this.potentialReserve, this.energyTrend,
      this.stallMargin, this.wingAsymmetry, this.departureState,
      this.propulsiveMargin, this.confidence,
    ], "Encoder", modelVersion("energy-v1"), this.profile.version);
  }

  observe(frame: SensorFrame, id: FrameId,
          pretrained?: PretrainedBrain): TensorFrame {
    const tick = frame.tick;
    const activations = new Map<AxisId, AxisActivation>();

    // Kinetic / potential reserves from airspeed and altitude.
    const airspeed = frame.get("airspeed");
    if (airspeed !== undefined && airspeed.valid) {
      activations.set(this.kineticReserve.id, AxisActivation.create(
        this.kineticReserve,
        softScalar(airspeed.value, this.profile.kineticSpeedCentresMps),
        { observedAtTick: tick, sourceIds: [airspeed.source] }));
    } else {
      activations.set(this.kineticReserve.id,
        unknownActivation(this.kineticReserve, tick, "airspeed-missing"));
    }
    const altitude = frame.get("altitude");
    if (altitude !== undefined && altitude.valid) {
      activations.set(this.potentialReserve.id, AxisActivation.create(
        this.potentialReserve,
        softScalar(altitude.value, this.profile.potentialAltitudeCentresM),
        { observedAtTick: tick, sourceIds: [altitude.source] }));
    } else {
      activations.set(this.potentialReserve.id,
        unknownActivation(this.potentialReserve, tick, "altitude-missing"));
    }

    // Energy trend: specific-energy slope over the short sim-time window.
    if (airspeed !== undefined && airspeed.valid && altitude !== undefined
        && altitude.valid) {
      const specific = altitude.value
        + (airspeed.value * airspeed.value) / (2.0 * 9.81);
      this.history.push({ tick, specificEnergy: specific });
      const windowS = this.profile.maneuverWindowsS[0];
      while (this.history.length > 1
             && (tick - this.history[0].tick) * frame.dt > windowS) {
        this.history.shift();
      }
      const span = (tick - this.history[0].tick) * frame.dt;
      if (this.history.length >= 2 && span >= windowS * 0.5) {
        const slope = (specific - this.history[0].specificEnergy) / span;
        activations.set(this.energyTrend.id, AxisActivation.create(
          this.energyTrend,
          softScalar(slope, this.profile.energyTrendCentresMps),
          { observedAtTick: tick, sourceIds: ["derived:specific-energy"] }));
      } else {
        activations.set(this.energyTrend.id,
          unknownActivation(this.energyTrend, tick, "energy-trend-no-history"));
      }
    } else {
      this.history.length = 0;
      activations.set(this.energyTrend.id,
        unknownActivation(this.energyTrend, tick, "energy-trend-inputs"));
    }

    // Stall margin: a frozen Stage A pretrained classifier (trained
    // from simulator AoA labels, inferring from measured instruments
    // only) initialises this encoder when present; otherwise AoA
    // relative to the profile's synthetic critical AoA.
    const aoa = frame.get("aoa");
    const pretrainedStall = pretrained?.probabilities("StallMargin", frame);
    if (pretrainedStall !== null && pretrainedStall !== undefined
        && pretrainedStall.length === 6) {
      const values = new Float64Array(8);
      for (let i = 0; i < 6; i++) {
        values[i] = pretrainedStall[i];
      }
      activations.set(this.stallMargin.id, AxisActivation.create(
        this.stallMargin, values, {
          observedAtTick: tick,
          confidence: Math.max(...pretrainedStall),
          sourceIds: ["pretrained:StallMargin"],
        }));
    } else if (aoa !== undefined && aoa.valid) {
      const physical = softScalar(aoa.value,
        this.profile.stallMarginAoaCentresRad);
      const values = new Float64Array(8);
      for (let i = 0; i < 6; i++) {
        values[i] = physical[i];
      }
      // Recovering: AoA falling while leaving a critical/stalled band.
      const physicalDominant = physical.indexOf(Math.max(...physical));
      const recovering = this.previousStallClass !== null
        && this.previousStallClass >= 4 && this.previousAoa !== null
        && aoa.value < this.previousAoa - 1e-4;
      if (recovering) {
        for (let i = 0; i < 6; i++) {
          values[i] *= 0.5;
        }
        values[6] = 0.5;
      }
      this.previousAoa = aoa.value;
      this.previousStallClass = physicalDominant;
      activations.set(this.stallMargin.id, AxisActivation.create(
        this.stallMargin, values, {
          observedAtTick: tick, confidence: 0.85,
          sourceIds: [aoa.source] }));
    } else {
      this.previousAoa = null;
      this.previousStallClass = null;
      activations.set(this.stallMargin.id,
        unknownActivation(this.stallMargin, tick, "aoa-missing"));
    }

    // Wing asymmetry: needs sideslip AND yaw-rate evidence.
    const sideslip = frame.get("sideslip");
    const yaw = frame.get("yaw_rate");
    if (sideslip !== undefined && sideslip.valid && yaw !== undefined
        && yaw.valid) {
      const edges = this.profile.asymmetrySideslipEdgesRad;
      const magnitude = Math.abs(sideslip.value);
      const values = new Float64Array(6);
      let cls: number;
      if (magnitude <= edges[0]) {
        cls = 0;
      } else {
        const side = sideslip.value < 0 ? 0 : 2;   // left : right
        cls = side + (magnitude <= edges[1] ? 1 : 2);
      }
      values[cls] = 1.0;
      activations.set(this.wingAsymmetry.id, AxisActivation.create(
        this.wingAsymmetry, values, {
          observedAtTick: tick, confidence: 0.7,
          sourceIds: [sideslip.source, yaw.source] }));
    } else {
      activations.set(this.wingAsymmetry.id,
        unknownActivation(this.wingAsymmetry, tick, "asymmetry-evidence"));
    }

    // Departure state: requires AoA + roll/yaw evidence; sustained rates
    // separate incipient from established autorotation.
    const roll = frame.get("roll_rate");
    if (aoa !== undefined && aoa.valid && roll !== undefined && roll.valid
        && yaw !== undefined && yaw.valid) {
      const values = new Float64Array(6);
      if (aoa.value < this.profile.criticalAoaRad * 0.8) {
        values[0] = 1.0;
        this.departureStartTick = null;
      } else {
        const yawEvidence = Math.abs(yaw.value)
          >= this.profile.departureYawRateRadS;
        const rollEvidence = Math.abs(roll.value)
          >= this.profile.departureRollRateRadS;
        if (yawEvidence || rollEvidence) {
          const direction = yaw.value < 0 || (yaw.value === 0 && roll.value < 0)
            ? -1 : 1;
          if (this.departureStartTick === null
              || direction !== this.departureDirection) {
            this.departureStartTick = tick;
            this.departureDirection = direction;
          }
          const elapsed = (tick - this.departureStartTick) * frame.dt;
          const established = elapsed >= this.profile.departureSustainS;
          if (direction < 0) {
            values[established ? 3 : 1] = 1.0;
          } else {
            values[established ? 4 : 2] = 1.0;
          }
        } else {
          values[0] = 1.0;
          this.departureStartTick = null;
        }
      }
      activations.set(this.departureState.id, AxisActivation.create(
        this.departureState, values, {
          observedAtTick: tick, confidence: 0.75,
          sourceIds: [aoa.source, roll.source, yaw.source] }));
    } else {
      this.departureStartTick = null;
      activations.set(this.departureState.id,
        unknownActivation(this.departureState, tick, "departure-evidence"));
    }

    // Propulsive margin from measured throttle position.
    const throttle = frame.get("throttle_position");
    if (throttle !== undefined && throttle.valid) {
      activations.set(this.propulsiveMargin.id, AxisActivation.create(
        this.propulsiveMargin,
        softScalar(throttle.value, this.profile.propulsivePowerCentres),
        { observedAtTick: tick, sourceIds: [throttle.source] }));
    } else {
      activations.set(this.propulsiveMargin.id,
        unknownActivation(this.propulsiveMargin, tick, "throttle-missing"));
    }

    const core = ["airspeed", "altitude", "vertical_speed",
      "throttle_position", "aoa"];
    const validCore = core.filter((name) => frame.isValid(name)).length;
    activations.set(this.confidence.id,
      confidenceActivation(this.confidence, validCore, core.length, tick,
        ["sim:energy-inputs"]));

    return assembleFrame(this.spec, frameId(`${id}:energy`), tick,
      activations);
  }

  reset(): void {
    this.history.length = 0;
    this.previousAoa = null;
    this.previousStallClass = null;
    this.departureStartTick = null;
  }
}
