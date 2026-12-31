/**
 * Unified live tensor monitor: the read-only view behind the in-flight
 * AI State table. It computes the unified fuzzy input tensors, delta
 * features, deterministic plan -> ManoeuvreTensor selection/parameters,
 * Intuition gate, Skills, and Executive demands for the observed aircraft
 * without writing to the aircraft.
 */
import { type Aircraft } from "../physics/aircraft.js";
import { World } from "../core/world.js";
import { type AircraftProfile, DEFAULT_PROFILE }
  from "../brain/config/profile.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { type SensorFrame } from "../brain/adapters/sensor-frame.js";
import { type ElementPattern } from "../learning/school.js";
import {
  FuzzyControlsTensor, FuzzyInteroceptiveTensor, FuzzyInertialTensor,
  FuzzyNavigationTensor, type InteroceptiveTensorWeights,
} from "../brain/tensors/fuzzy.js";
import {
  type ManoeuvreTensorEncoding,
} from "../brain/tensors/manoeuvre.js";
import {
  FuzzyFeatureBuilder, UnifiedTensorNetwork,
  type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import {
  PlanExecutor, planForManoeuvre,
} from "../brain/learning/plan-executor.js";
import { type PretrainedBrain }
  from "../brain/learning/pretrained-brain.js";
import { EmergencyLatch } from "../brain/learning/emergency-latch.js";
import { getUnifiedNetwork } from "./weights-store.js";
import {
  UNIFIED_TENSOR_SPECS, type UnifiedTensorSpec,
} from "./unified-tensor-view.js";

export interface AstraAxisLine {
  readonly axis: string;
  readonly label: string;
  readonly value: number;
  readonly confidence: number;
  readonly unknown: boolean;
}

export interface AstraTensorView {
  readonly id: string;
  readonly shape: string;
  readonly lines: readonly string[];
  readonly axes: readonly AstraAxisLine[];
}

export interface AstraDecisionView {
  readonly source: string;
  readonly mode: string;
  readonly reason: string;
  readonly agreement: string;
  readonly constraints: readonly string[];
  readonly rejected: readonly string[];
  readonly recoveryProfile: string | null;
}

export interface AstraLearningView {
  readonly mode: string;
  readonly weights: number;
  readonly proposed: number;
  readonly updates: number;
  readonly lastModulator: number | null;
  readonly gateReason: string | null;
}

export interface AstraSeriesValue {
  readonly label: string;
  readonly value: number;
  /** Normalised Y position [0,1] of the dominant class across the
   *  axis's class range (multi-class fuzzy tensors only). */
  readonly classFraction?: number;
}

export interface AstraInteroceptiveView {
  readonly climb: number;
  readonly descend: number;
  readonly stall: number;
  readonly spinLeft: number;
  readonly spinRight: number;
}

export interface AstraSnapshot {
  readonly decisionCount: number;
  readonly simTick: number;
  readonly decision: AstraDecisionView;
  readonly tensors: readonly AstraTensorView[];
  readonly interoceptive: AstraInteroceptiveView;
  readonly activity: Readonly<Record<string, number>>;
  readonly learning: AstraLearningView;
  readonly pretrainedTasks: readonly string[];
  readonly manoeuvre: { readonly valid: boolean; readonly rejectionReason?: string };
  readonly intuition: {
    readonly hazardClass: string;
    readonly severity: string;
    readonly recoveryProfile: string | null;
    readonly valid: boolean;
    readonly authorityRequest: string;
  };
}

function frameValue(frame: SensorFrame, name: string): number {
  const reading = frame.get(name);
  return reading !== undefined && reading.valid
    && Number.isFinite(reading.value) ? reading.value : 0.0;
}

function channelSummary(label: string, values: Float64Array,
                        names: readonly string[]): string {
  const top = Array.from(values)
    .map((value, index) => ({ value, index }))
    .filter((entry) => entry.value > 0.01)
    .sort((a, b) => b.value - a.value)
    .slice(0, 2);
  if (top.length === 0) return `${label}: none`;
  return `${label}: ${top.map((entry) =>
    `${names[entry.index] ?? entry.index} ${Math.round(entry.value * 100)}%`)
    .join(" \u00b7 ")}`;
}

function channelActivity(values: Float64Array): number {
  let max = 0;
  for (const value of values) max = Math.max(max, value);
  return max;
}

function topElements(weights: ArrayLike<number>,
                     names: readonly string[]): string {
  const top = Array.from(weights)
    .map((weight, index) => ({ weight, index }))
    .filter((entry) => entry.weight > 0.01)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 3);
  if (top.length === 0) return "none";
  return top.map((entry) =>
    `${names[entry.index] ?? entry.index} ${Math.round(entry.weight * 100)}%`)
    .join(" \u00b7 ");
}

function summary(values: readonly number[]): string {
  let active = 0;
  let max = 0;
  for (const value of values) {
    if (Math.abs(value) > 0.01) active += 1;
    max = Math.max(max, Math.abs(value));
  }
  return `${active} active \u00b7 max ${max.toFixed(2)}`;
}

function parameterParts(encoding: ManoeuvreTensorEncoding,
                        profile: AircraftProfile): string[] {
  const parts: string[] = [];
  for (const [channel, values] of Object.entries(encoding.parameters)) {
    const kind = channel.replace(/^manoeuvre\./, "");
    if (kind === "expected_interoceptive") {
      const names = ["CLIMB", "DESCEND", "STALL", "SPINLEFT", "SPINRIGHT"];
      const expected = Array.from(values)
        .map((value, index) => value > 0.01 ? names[index] ?? String(index) : null)
        .filter((name): name is string => name !== null);
      parts.push(`expected_interoceptive ${expected.join("+") || "none"}`);
      continue;
    }
    let bestIndex = 0;
    let bestValue = 0;
    for (let index = 0; index < values.length; index++) {
      const value = values[index] ?? 0;
      if (value > bestValue) {
        bestValue = value;
        bestIndex = index;
      }
    }
    if (bestValue <= 0.01) continue;
    let label = String(bestIndex);
    if (kind === "heading_delta" || kind === "waypoint_bearing") {
      label = `${Math.round(bestIndex * 360 / profile.fuzzyHeadingSectors)}\u00b0`;
    } else if (kind === "altitude_target") {
      label = `${profile.fuzzyAltitudeCentresFt[bestIndex] ?? 0} ft`;
    } else if (kind === "bank_target" || kind === "pitch_target") {
      const centres = kind === "bank_target"
        ? profile.fuzzyBankCentresRad : profile.fuzzyPitchCentresRad;
      label = `${Math.round((centres[bestIndex] ?? 0) * 180 / Math.PI)}\u00b0`;
    } else if (kind === "speed_target") {
      label = `${(profile.fuzzySpeedCentresMps[bestIndex] ?? 0).toFixed(1)} m/s`;
    } else if (kind === "throttle_target") {
      label = `${Math.round((profile.fuzzyThrottleCentres[bestIndex] ?? 0) * 100)}%`;
    } else if (kind === "vs_target") {
      label = `${(profile.fuzzyVerticalSpeedCentresMps[bestIndex] ?? 0).toFixed(1)} m/s`;
    }
    parts.push(`${kind} ${label} ${Math.round(bestValue * 100)}%`);
  }
  return parts;
}

function parameterSummary(encoding: ManoeuvreTensorEncoding,
                          profile: AircraftProfile): string {
  const parts = parameterParts(encoding, profile);
  return parts.length === 0 ? "none" : parts.join(" \u00b7 ");
}

function makeTensorView(spec: UnifiedTensorSpec,
                        lines: readonly string[]): AstraTensorView {
  const axes = lines.map((line, index) => {
    const colon = line.indexOf(":");
    const axis = colon > 0 ? line.slice(0, colon) : `line${index}`;
    const label = colon > 0 ? line.slice(colon + 1).trim() : line;
    return { axis, label, value: 1, confidence: 1, unknown: false };
  });
  return {
    id: spec.id,
    shape: `${spec.dims} -> unified classes`,
    lines,
    axes,
  };
}

export class AstraMonitor {
  private readonly world = new World({ halfExtent: 800.0 });
  private readonly episode = episodeId("ui-unified-monitor");
  private featureBuilder: FuzzyFeatureBuilder;
  private chartBuilder: FuzzyFeatureBuilder;
  private chartWeights: InteroceptiveTensorWeights | null = null;
  private readonly inertial: FuzzyInertialTensor;
  private readonly navigation: FuzzyNavigationTensor;
  private interoceptive: FuzzyInteroceptiveTensor;
  private readonly controls: FuzzyControlsTensor;
  private network: UnifiedTensorNetwork | null;
  private readonly pretrained: PretrainedBrain | null;
  private profile: AircraftProfile;
  private readonly planExecutors = new Map<string, PlanExecutor>();
  private readonly chartPlans = new Map<string, PlanExecutor>();
  private snapshot: AstraSnapshot | null = null;
  private lastDecisionTick = -1;
  private decisionCount = 0;
  private readonly emergencyLatch = new EmergencyLatch();
  private readonly chartEmergencyLatch = new EmergencyLatch();
  private liveMissionName: string | null = null;
  private chartMissionName: string | null = null;

  constructor(profile: AircraftProfile = DEFAULT_PROFILE,
              _request?: unknown,
              pretrained?: PretrainedBrain | null,
              snapshot?: UnifiedNetworkSnapshot | null) {
    this.pretrained = pretrained ?? null;
    this.profile = profile;
    this.inertial = new FuzzyInertialTensor(profile);
    this.navigation = new FuzzyNavigationTensor(profile);
    this.controls = new FuzzyControlsTensor(profile);
    this.interoceptive = new FuzzyInteroceptiveTensor(profile, null);
    this.featureBuilder = new FuzzyFeatureBuilder(profile, null);
    this.chartBuilder = new FuzzyFeatureBuilder(profile, null);
    this.network = null;
    this.setSnapshot(snapshot ?? getUnifiedNetwork());
  }

  /** Point the monitor at the active whole-model snapshot. */
  setSnapshot(snapshot: UnifiedNetworkSnapshot | null): void {
    const interoceptiveWeights = snapshot === null ? null : {
      inputSize: snapshot.interoceptiveInputSize,
      outputCount: snapshot.interoceptiveOutputCount,
      weights: snapshot.interoceptiveWeights,
      biases: snapshot.interoceptiveBiases,
    };
    this.chartWeights = interoceptiveWeights;
    this.featureBuilder = new FuzzyFeatureBuilder(this.profile,
      interoceptiveWeights);
    this.chartBuilder = new FuzzyFeatureBuilder(this.profile,
      interoceptiveWeights);
    this.interoceptive = new FuzzyInteroceptiveTensor(this.profile,
      interoceptiveWeights);
    this.network = snapshot === null
      ? null : UnifiedTensorNetwork.fromSnapshot(snapshot);
  }

  private observeManoeuvre(
    plans: Map<string, PlanExecutor>,
    frame: SensorFrame,
    tick: number,
    missionName: string,
  ): { encoding: ManoeuvreTensorEncoding; plan: PlanExecutor } {
    const names = this.network?.manoeuvreNames ?? ["level_cruise"];
    let plan = plans.get(missionName);
    if (plan === undefined) {
      try {
        plan = planForManoeuvre(missionName, this.featureBuilder.profile,
          names);
      } catch {
        plan = planForManoeuvre("level_cruise", this.featureBuilder.profile,
          names);
      }
      plans.set(missionName, plan);
    }
    const navigation = this.navigation.encode(frame);
    return { encoding: plan.step(navigation, tick), plan };
  }

  /** Clear chart-only latches/history for a fresh attempt (restart). */
  resetChartState(): void {
    this.chartPlans.clear();
    this.chartEmergencyLatch.reset();
    this.chartMissionName = null;
    this.chartBuilder = new FuzzyFeatureBuilder(this.profile,
      this.chartWeights);
  }

  /** Per-10 ms series for the left-side tensor plots. Uses a separate
   *  feature builder so chart sampling never disturbs the decision-window
   *  monitor state. */
  sampleSeries(
    aircraft: Aircraft, tick: number,
    missionName: string = "level_cruise", phaseIndex: number = 0,
  ): Readonly<Record<string, readonly AstraSeriesValue[]>> {
    const frame = observeAircraft(aircraft, this.world, this.episode,
      frameId(`chart-${tick}`), tick, 0.01,
      { syntheticAerodynamicChannels: true });
    const pattern: ElementPattern = {
      bankError: null, pitchError: null, speedError: null, vsError: null,
      headingError: null, turnRemaining: null, pitchIntegral: 0,
      turned: 0, turnDirection: 1,
      rateP: frameValue(frame, "roll_rate"),
      rateQ: frameValue(frame, "pitch_rate"),
      rateR: frameValue(frame, "yaw_rate"),
      alpha: frameValue(frame, "aoa"),
      hasBankTarget: false, hasPitchTarget: false,
      hasSpeedTarget: false, hasVsTarget: false,
      hasHeadingTarget: false, captureDone: false,
      throttleBase: frameValue(frame, "throttle_position"),
    };
    const features = this.chartBuilder.encode(frame, pattern);
    const inertial = this.inertial.encode(frame);
    const navigation = this.navigation.encode(frame);
    const interoceptive = this.interoceptive.encode(frame);
    const controls = this.controls.encode(frame);
    const currentSize = this.chartBuilder.currentSize;
    const internalSize = this.chartBuilder.internalDeltaSize;
    const goalSize = this.chartBuilder.goalDeltaSize;
    const current = features.slice(0, currentSize);
    const temporal = features.slice(currentSize, currentSize + internalSize);
    const goal = features.slice(currentSize + internalSize,
      currentSize + internalSize + goalSize);
    const context = features.slice(currentSize + internalSize + goalSize);
    const network = this.network;
    const observed = this.observeManoeuvre(this.chartPlans, frame, tick,
      missionName);
    const manoeuvreEncoding = observed.encoding;
    const intuitionBase = this.chartBuilder.intuitionBase(features);
    const resolution = network === null ? null
      : network.resolveManoeuvre(manoeuvreEncoding.selected, intuitionBase,
        manoeuvreEncoding.parameterVector);
    const resolvedManoeuvre = network === null
      ? 0 : Math.min(resolution!.manoeuvreIndex,
        Math.max(0, network.manoeuvreNames.length - 1));
    const phaseStart = observed.plan.currentLeg.phaseStart ?? 0;
    const phase = network === null ? 0
      : resolution!.phaseIndex !== null ? resolution!.phaseIndex
      : Math.max(0, Math.min(phaseIndex - phaseStart,
        Math.max(0, (network.snapshot.phaseCounts[resolvedManoeuvre] ?? 1) - 1)));
    const manoeuvreOneHot = network?.manoeuvreWeights(resolvedManoeuvre)
      ?? new Float64Array(0);
    const skills = network?.skills(resolvedManoeuvre, phase) ?? {
      elementWeights: new Float64Array(0),
      expectedAnomaly: 0,
      emergencyWeights: new Float64Array(0),
    };
    const intuition = network === null
      ? { urgency: 0, parameters: new Float64Array(0) }
      : network.intuitionGate(resolvedManoeuvre,
        intuitionBase, skills.elementWeights,
        skills.expectedAnomaly, resolution!.parameters);
    if (this.chartMissionName !== missionName) {
      this.chartMissionName = missionName;
      this.chartEmergencyLatch.reset();
    }
    const urgency = this.chartEmergencyLatch.update(intuition.urgency, frame);
    const blendedElements = new Float64Array(skills.elementWeights.length);
    for (let index = 0; index < blendedElements.length; index++) {
      blendedElements[index] = (skills.elementWeights[index] ?? 0)
        * (1 - urgency) + (skills.emergencyWeights[index] ?? 0) * urgency;
    }
    const raw = network === null
      ? new Float64Array(4)
      : network.executive(resolvedManoeuvre, features, blendedElements,
        intuition.parameters);
    const maxOf = (values: ArrayLike<number>): number => {
      let max = 0;
      for (let i = 0; i < values.length; i++) {
        max = Math.max(max, Math.abs(values[i] ?? 0));
      }
      return Math.max(0, Math.min(1, max));
    };
    const maxAbsSlice = (values: readonly number[]): number => maxOf(values);
    const maxWeight = (weights: ArrayLike<number>): number => {
      let max = 0;
      for (let i = 0; i < weights.length; i++) {
        max = Math.max(max, weights[i] ?? 0);
      }
      return Math.max(0, Math.min(1, max));
    };
    const demand = (value: number): number =>
      Math.max(0, Math.min(1, (value + 1) * 0.5));
    const manoeuvreCount = network?.manoeuvreNames.length ?? 1;
    const profile = this.featureBuilder.profile;
    const parameterActivity = manoeuvreEncoding.parameterVector.reduce(
      (max, value) => Math.max(max, value), 0);
    const dominantIndex = (values: ArrayLike<number>): number => {
      let best = 0;
      let bestValue = -Infinity;
      for (let i = 0; i < values.length; i++) {
        const v = values[i] ?? 0;
        if (v > bestValue) {
          best = i;
          bestValue = v;
        }
      }
      return best;
    };
    const fuzzySeries = (label: string, values: ArrayLike<number>,
                         centres: readonly number[]): AstraSeriesValue => {
      const index = dominantIndex(values);
      let classFraction: number | undefined;
      if (centres.length >= 2) {
        const low = centres[0]!;
        const high = centres[centres.length - 1]!;
        classFraction = high > low
          ? Math.max(0, Math.min(1,
            (centres[index]! - low) / (high - low))) : undefined;
      }
      return { label, value: maxOf(values), classFraction };
    };
    const headingSeries = (label: string,
                           values: ArrayLike<number>): AstraSeriesValue => {
      const index = dominantIndex(values);
      const sectors = profile.fuzzyHeadingSectors;
      return {
        label,
        value: maxOf(values),
        classFraction: sectors >= 2
          ? Math.max(0, Math.min(1, index / sectors)) : undefined,
      };
    };
    return {
      InertialTensor: [
        fuzzySeries("ASI", inertial.channels["inertial.asi"]!,
          profile.fuzzySpeedCentresMps),
        fuzzySeries("VSI", inertial.channels["inertial.vsi"]!,
          profile.fuzzyVerticalSpeedCentresMps),
        fuzzySeries("PITCH", inertial.channels["inertial.pitch"]!,
          profile.fuzzyPitchCentresRad),
        fuzzySeries("BANK", inertial.channels["inertial.bank"]!,
          profile.fuzzyBankCentresRad),
        fuzzySeries("TURN", inertial.channels["inertial.turn"]!,
          profile.fuzzyTurnCentresStdRate),
      ],
      NavigationTensor: [
        fuzzySeries("ALT", navigation.channels["navigation.alt"]!,
          profile.fuzzyAltitudeCentresFt),
        headingSeries("HEAD", navigation.channels["navigation.head"]!),
      ],
      InteroceptiveTensor: [
        { label: "CLIMB", value: interoceptive.channels["interoceptive.climb"]![0] ?? 0 },
        { label: "DESCEND", value: interoceptive.channels["interoceptive.descend"]![0] ?? 0 },
        { label: "STALL", value: interoceptive.channels["interoceptive.stall"]![0] ?? 0 },
        { label: "SPINLEFT", value: interoceptive.channels["interoceptive.spin_left"]![0] ?? 0 },
        { label: "SPINRIGHT", value: interoceptive.channels["interoceptive.spin_right"]![0] ?? 0 },
      ],
      ControlsTensor: [
        fuzzySeries("STEER X", controls.channels["controls.steer_x"]!,
          profile.fuzzyControlSurfaceCentres),
        fuzzySeries("STEER Y", controls.channels["controls.steer_y"]!,
          profile.fuzzyControlSurfaceCentres),
        fuzzySeries("RUDDER", controls.channels["controls.rudder"]!,
          profile.fuzzyControlSurfaceCentres),
        fuzzySeries("THROTTLE", controls.channels["controls.throttle"]!,
          profile.fuzzyThrottleCentres),
      ],
      TemporalTensor: [
        { label: "CURRENT", value: maxAbsSlice(current) },
        { label: "TEMPORAL", value: maxAbsSlice(temporal) },
        { label: "GOAL", value: maxAbsSlice(goal) },
        { label: "CONTEXT", value: maxAbsSlice(context) },
      ],
      ManoeuvreTensor: [
        { label: "LEG", value: manoeuvreCount > 1
          ? resolvedManoeuvre / (manoeuvreCount - 1) : 0 },
        { label: "SELECT", value: manoeuvreOneHot[resolvedManoeuvre] ?? 0 },
        { label: "PARAM", value: parameterActivity },
      ],
      SkillsTensor: [
        { label: "NORMAL", value: maxWeight(skills.elementWeights) },
        { label: "ANOMALY", value: skills.expectedAnomaly },
        { label: "EMERGENCY", value: maxWeight(skills.emergencyWeights) },
      ],
      IntuitionTensor: [
        { label: "URGENCY", value: urgency },
        { label: "EXPECTED", value: skills.expectedAnomaly },
        { label: "GATE", value: urgency > 0.5 ? 1 : skills.expectedAnomaly >= 0.5 ? 0.5 : 0 },
      ],
      ExecutiveTensor: [
        { label: "X", value: demand(raw[0] ?? 0) },
        { label: "Y", value: demand(raw[1] ?? 0) },
        { label: "R", value: demand(raw[2] ?? 0) },
        { label: "T", value: demand(raw[3] ?? 0) },
      ],
    };
  }

  latest(): AstraSnapshot | null {
    return this.snapshot;
  }

  update(aircraft: Aircraft, tick: number, missionName: string = "level_cruise",
         phaseIndex: number = 0): AstraSnapshot | null {
    if (tick === this.lastDecisionTick) return this.snapshot;
    if (this.snapshot !== null && tick - this.lastDecisionTick < 20) {
      return this.snapshot;
    }
    if (tick < this.lastDecisionTick) return this.snapshot;
    this.lastDecisionTick = tick;
    this.decisionCount += 1;

    const frame = observeAircraft(aircraft, this.world, this.episode,
      frameId(`ui-unified-frame-${tick}`), tick, 0.01,
      { syntheticAerodynamicChannels: true });
    const pattern: ElementPattern = {
      bankError: null, pitchError: null, speedError: null, vsError: null,
      headingError: null, turnRemaining: null, pitchIntegral: 0,
      turned: 0, turnDirection: 1,
      rateP: frameValue(frame, "roll_rate"),
      rateQ: frameValue(frame, "pitch_rate"),
      rateR: frameValue(frame, "yaw_rate"),
      alpha: frameValue(frame, "aoa"),
      hasBankTarget: false, hasPitchTarget: false,
      hasSpeedTarget: false, hasVsTarget: false,
      hasHeadingTarget: false, captureDone: false,
      throttleBase: frameValue(frame, "throttle_position"),
    };
    const features = this.featureBuilder.encode(frame, pattern);
    const inertial = this.inertial.encode(frame);
    const navigation = this.navigation.encode(frame);
    const interoceptive = this.interoceptive.encode(frame);
    const controls = this.controls.encode(frame);
    const profile = this.featureBuilder.profile;

    const speedNames = profile.fuzzySpeedCentresMps.map((c) =>
      `${c.toFixed(1)} m/s`);
    const vsiNames = profile.fuzzyVerticalSpeedCentresMps.map((c) =>
      `${c.toFixed(1)} m/s`);
    const headingNames = Array.from({ length: profile.fuzzyHeadingSectors },
      (_, i) => `${Math.round(i * 360 / profile.fuzzyHeadingSectors)}\u00b0`);
    const pitchNames = profile.fuzzyPitchCentresRad.map((c) =>
      `${Math.round(c * 180 / Math.PI)}\u00b0`);
    const bankNames = profile.fuzzyBankCentresRad.map((c) =>
      `${Math.round(c * 180 / Math.PI)}\u00b0`);
    const turnNames = profile.fuzzyTurnCentresStdRate.map((c) =>
      `${c.toFixed(2)} SR`);
    const altNames = profile.fuzzyAltitudeCentresFt.map((c) => `${c} ft`);
    const surfaceNames = profile.fuzzyControlSurfaceCentres.map((c) =>
      `${c.toFixed(2)}`);
    const throttleNames = profile.fuzzyThrottleCentres.map((c) =>
      `${Math.round(c * 100)}%`);

    const inertialLines = [
      channelSummary("ASI", inertial.channels["inertial.asi"]!, speedNames),
      channelSummary("VSI", inertial.channels["inertial.vsi"]!, vsiNames),
      channelSummary("PITCH", inertial.channels["inertial.pitch"]!, pitchNames),
      channelSummary("BANK", inertial.channels["inertial.bank"]!, bankNames),
      channelSummary("TURNCOORDINATOR", inertial.channels["inertial.turn"]!,
        turnNames),
    ];
    const navigationLines = [
      channelSummary("ALT", navigation.channels["navigation.alt"]!, altNames),
      channelSummary("HEAD", navigation.channels["navigation.head"]!,
        headingNames),
    ];
    const interoceptiveLines = [
      `CLIMB ${Math.round((interoceptive.channels["interoceptive.climb"]![0] ?? 0) * 100)}%`,
      `DESCEND ${Math.round((interoceptive.channels["interoceptive.descend"]![0] ?? 0) * 100)}%`,
      `STALL ${Math.round((interoceptive.channels["interoceptive.stall"]![0] ?? 0) * 100)}%`,
      `SPINLEFT ${Math.round((interoceptive.channels["interoceptive.spin_left"]![0] ?? 0) * 100)}%`,
      `SPINRIGHT ${Math.round((interoceptive.channels["interoceptive.spin_right"]![0] ?? 0) * 100)}%`,
    ];
    const controlsLines = [
      channelSummary("STEER X", controls.channels["controls.steer_x"]!,
        surfaceNames),
      channelSummary("STEER Y", controls.channels["controls.steer_y"]!,
        surfaceNames),
      channelSummary("RUDDER", controls.channels["controls.rudder"]!,
        surfaceNames),
      channelSummary("THROTTLE", controls.channels["controls.throttle"]!,
        throttleNames),
    ];

    const currentSize = this.featureBuilder.currentSize;
    const internalSize = this.featureBuilder.internalDeltaSize;
    const goalSize = this.featureBuilder.goalDeltaSize;
    const temporal = features.slice(currentSize, currentSize + internalSize);
    const goal = features.slice(currentSize + internalSize,
      currentSize + internalSize + goalSize);
    const context = features.slice(currentSize + internalSize + goalSize);
    const deltaLines = [
      `current: ${currentSize} classes`,
      `temporal delta: ${summary(temporal)}`,
      `goal delta: ${summary(goal)}`,
      `context delta: ${summary(context)}`,
    ];

    const network = this.network;
    const observed = this.observeManoeuvre(this.planExecutors, frame, tick,
      missionName);
    const manoeuvreEncoding = observed.encoding;
    const plan = observed.plan;
    const intuitionBase = this.featureBuilder.intuitionBase(features);
    const resolution = network === null ? null
      : network.resolveManoeuvre(manoeuvreEncoding.selected, intuitionBase,
        manoeuvreEncoding.parameterVector);
    const selectedManoeuvre = network === null
      ? 0 : Math.min(manoeuvreEncoding.selected,
        Math.max(0, network.manoeuvreNames.length - 1));
    const resolvedManoeuvre = network === null
      ? 0 : Math.min(resolution!.manoeuvreIndex,
        Math.max(0, network.manoeuvreNames.length - 1));
    const manoeuvreDisplay = network?.manoeuvreNames[selectedManoeuvre]
      ?? missionName;
    const resolvedDisplay = network?.manoeuvreNames[resolvedManoeuvre]
      ?? manoeuvreDisplay;
    const phaseStart = plan.currentLeg.phaseStart ?? 0;
    const phase = network === null ? 0
      : resolution!.phaseIndex !== null ? resolution!.phaseIndex
      : Math.max(0, Math.min(phaseIndex - phaseStart,
        Math.max(0, (network.snapshot.phaseCounts[resolvedManoeuvre] ?? 1) - 1)));
    const manoeuvreOneHot = network?.manoeuvreWeights(selectedManoeuvre)
      ?? new Float64Array(0);
    const skills = network?.skills(resolvedManoeuvre, phase) ?? {
      elementWeights: new Float64Array(0),
      expectedAnomaly: 0,
      emergencyWeights: new Float64Array(0),
    };
    const elementNames = network?.snapshot.elementNames ?? [];
    const intuition = network === null
      ? { urgency: 0, parameters: new Float64Array(0) }
      : network.intuitionGate(resolvedManoeuvre,
        intuitionBase, skills.elementWeights,
        skills.expectedAnomaly, resolution!.parameters);
    if (this.liveMissionName !== missionName) {
      this.liveMissionName = missionName;
      this.emergencyLatch.reset();
    }
    const urgency = this.emergencyLatch.update(intuition.urgency, frame);
    const blendedElements = new Float64Array(skills.elementWeights.length);
    for (let index = 0; index < blendedElements.length; index++) {
      blendedElements[index] = (skills.elementWeights[index] ?? 0)
        * (1 - urgency) + (skills.emergencyWeights[index] ?? 0) * urgency;
    }
    const raw = network === null
      ? new Float64Array(4)
      : network.executive(resolvedManoeuvre, features, blendedElements,
        intuition.parameters);
    const parameterLines = parameterParts(manoeuvreEncoding, profile)
      .map((part) => ` \u00b7 ${part}`);
    const manoeuvreLines = [
      `manoeuvre: ${manoeuvreDisplay}`,
      `plan leg: ${plan.currentLeg.label} (${plan.legIndex + 1}/${plan.legs.length})`,
      `one-hot index: ${selectedManoeuvre} (weight 1)`,
      `manoeuvre classes: ${manoeuvreOneHot.length}`,
      `resolved skill: ${resolvedDisplay}${resolvedDisplay !== manoeuvreDisplay
        ? ` phase ${phase}` : ""}`,
      ...(parameterLines.length > 0 ? parameterLines : [" \u00b7 none"]),
    ];
    const skillsLines = [
      `phase: ${phase}`,
      `normal element: ${topElements(skills.elementWeights, elementNames)}`,
      `expected anomaly: ${skills.expectedAnomaly.toFixed(2)}`,
      `emergency: ${topElements(skills.emergencyWeights, elementNames)}`,
    ];
    const intuitionLines = [
      `urgency: ${urgency.toFixed(3)}`,
      `expected anomaly: ${skills.expectedAnomaly.toFixed(2)}`,
      `gate: ${urgency > 0.5 ? "emergency route active"
        : skills.expectedAnomaly >= 0.5
          ? "expected anomaly \u2014 mission passes"
          : "mission passes"}`,
    ];
    const executiveLines = [
      `X ${(raw[0] ?? 0).toFixed(3)} \u00b7 Y ${(raw[1] ?? 0).toFixed(3)}`,
      `R ${(raw[2] ?? 0).toFixed(3)} \u00b7 T ${(raw[3] ?? 0).toFixed(3)}`,
      `element: ${topElements(blendedElements, elementNames)}`,
      ...(parameterLines.length > 0 ? parameterLines : [" \u00b7 none"]),
    ];

    const linesById: Record<string, readonly string[]> = {
      InertialTensor: inertialLines,
      NavigationTensor: navigationLines,
      InteroceptiveTensor: interoceptiveLines,
      ControlsTensor: controlsLines,
      TemporalTensor: deltaLines,
      ManoeuvreTensor: manoeuvreLines,
      SkillsTensor: skillsLines,
      IntuitionTensor: intuitionLines,
      ExecutiveTensor: executiveLines,
    };
    const tensors = UNIFIED_TENSOR_SPECS.map((spec) =>
      makeTensorView(spec, linesById[spec.id] ?? []));
    const inertialActivity = (channelActivity(inertial.channels["inertial.asi"]!)
      + channelActivity(inertial.channels["inertial.vsi"]!)
      + channelActivity(inertial.channels["inertial.pitch"]!)
      + channelActivity(inertial.channels["inertial.bank"]!)
      + channelActivity(inertial.channels["inertial.turn"]!)) / 5;
    const navigationActivity = (channelActivity(
      navigation.channels["navigation.alt"]!)
      + channelActivity(navigation.channels["navigation.head"]!)) / 2;
    const controlsActivity = (channelActivity(
      controls.channels["controls.steer_x"]!)
      + channelActivity(controls.channels["controls.steer_y"]!)
      + channelActivity(controls.channels["controls.rudder"]!)
      + channelActivity(controls.channels["controls.throttle"]!)) / 4;
    const deltaActivity = Math.min(1,
      Math.max(...temporal.map(Math.abs), ...goal.map(Math.abs),
        ...context.map(Math.abs), 0));
    const manoeuvreActivity = Math.max(
      manoeuvreOneHot.length > 0 ? 1 : 0,
      ...manoeuvreEncoding.parameterVector,
      0);
    const activity: Record<string, number> = {
      InertialTensor: inertialActivity,
      NavigationTensor: navigationActivity,
      InteroceptiveTensor: Math.max(...interoceptive.vector, 0),
      ControlsTensor: controlsActivity,
      TemporalTensor: deltaActivity,
      ManoeuvreTensor: manoeuvreActivity,
      SkillsTensor: 1,
      IntuitionTensor: Math.max(urgency, skills.expectedAnomaly),
      ExecutiveTensor: Math.min(1, Math.max(...Array.from(raw).map(Math.abs), 0)),
    };
    const emergency = urgency > 0.5;
    this.snapshot = {
      decisionCount: this.decisionCount,
      simTick: tick,
      decision: {
        source: "UnifiedManoeuvreBrain",
        mode: "plan -> manoeuvre -> intuition -> skills -> executive",
        reason: `${manoeuvreDisplay} phase ${phase}`,
        agreement: "weight-selected",
        constraints: [],
        rejected: [],
        recoveryProfile: emergency ? "emergency skills" : null,
      },
      tensors,
      interoceptive: {
        climb: interoceptive.channels["interoceptive.climb"]![0] ?? 0,
        descend: interoceptive.channels["interoceptive.descend"]![0] ?? 0,
        stall: interoceptive.channels["interoceptive.stall"]![0] ?? 0,
        spinLeft: interoceptive.channels["interoceptive.spin_left"]![0] ?? 0,
        spinRight: interoceptive.channels["interoceptive.spin_right"]![0] ?? 0,
      },
      activity,
      pretrainedTasks: this.pretrained?.tasks() ?? [],
      learning: {
        mode: "unified weights",
        weights: network === null ? 0 : network.snapshot.executiveWeights.length,
        proposed: 0,
        updates: 0,
        lastModulator: null,
        gateReason: null,
      },
      manoeuvre: { valid: network !== null },
      intuition: {
        hazardClass: emergency ? "unexpected anomaly" : "nominal",
        severity: urgency > 0.5 ? "warning" : "none",
        recoveryProfile: emergency ? "emergency skills" : null,
        valid: true,
        authorityRequest: emergency ? "emergency" : "pass",
      },
    };
    return this.snapshot;
  }
}
