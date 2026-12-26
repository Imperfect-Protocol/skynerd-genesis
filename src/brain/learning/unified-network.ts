/**
 * Unified manoeuvre -> intuition -> skills -> executive tensor network.
 *
 * One combined network structure stores every manoeuvre's skills weights,
 * one shared per-element ExecutiveTensor, and the always-active
 * IntuitionTensor gate in a single CSV checkpoint. Manoeuvre selection is a
 * one-hot weight vector over the stacked manoeuvre dimension plus the
 * ManoeuvreTensor parameter classes; skills selection is a weight vector
 * over the shared element axis; anomaly expectation is another weight
 * dimension (0 = normal, 1 = expected).
 */
import { type AircraftProfile } from "../config/profile.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type ElementPattern } from "../../learning/school.js";
import {
  INTEROCEPTIVE_CHANNELS, FuzzyControlsTensor, FuzzyInteroceptiveTensor,
  FuzzyInertialTensor, FuzzyNavigationTensor, reluFuzzy, reluFuzzyCyclic,
  type InteroceptiveTensorWeights,
} from "../tensors/fuzzy.js";

export const UNIFIED_NETWORK_VERSION = "unified-network/1";

export interface UnifiedNetworkSnapshot {
  readonly version: typeof UNIFIED_NETWORK_VERSION;
  /** Deterministic gust/training seed used to record this checkpoint. */
  readonly trainingSeed: number;
  readonly manoeuvreNames: readonly string[];
  readonly elementNames: readonly string[];
  readonly phaseCounts: readonly number[];
  readonly featureCount: number;
  /** Width N of the ManoeuvreTensor parameter-class row. */
  readonly manoeuvreParameterWidth: number;
  readonly outputCount: number;
  readonly intuitionInputSize: number;
  readonly intuitionInteroceptiveStart: number;
  readonly intuitionInteroceptiveSize: number;
  readonly intuitionNavigationStart: number;
  readonly intuitionNavigationSize: number;
  readonly intuitionNavigationAltitudeSize: number;
  readonly interoceptiveIncipientThreshold: number;
  readonly interoceptiveDevelopedThreshold: number;
  readonly interoceptiveInputSize: number;
  readonly interoceptiveOutputCount: number;
  readonly interoceptiveWeights: readonly (readonly number[])[];
  readonly interoceptiveBiases: readonly number[];
  readonly executiveWeights: readonly (
    readonly (readonly (readonly number[])[] | null)[])[];
  readonly executiveBiases: readonly (
    readonly (readonly number[] | null)[])[];
  readonly manoeuvreWeights: readonly (readonly number[])[];
  readonly skillsElements: readonly (readonly (readonly number[])[])[];
  readonly skillsExpectedAnomaly: readonly (readonly number[])[];
  readonly skillsEmergency: readonly (readonly number[])[];
  readonly intuitionWeights: readonly (readonly number[])[];
  readonly intuitionBiases: readonly number[];
}

function frameValue(frame: SensorFrame, name: string): number | null {
  const reading = frame.get(name);
  return reading !== undefined && reading.valid
    && Number.isFinite(reading.value) ? reading.value : null;
}

/** Fuzzy class feature builder: current classes + temporal class delta +
 *  goal class delta. No exact physical value is exposed to the network. */
export class FuzzyFeatureBuilder {
  private readonly inertial: FuzzyInertialTensor;
  private readonly navigation: FuzzyNavigationTensor;
  private readonly interoceptive: FuzzyInteroceptiveTensor;
  private readonly controls: FuzzyControlsTensor;
  private previous: number[] | null = null;
  readonly currentSize: number;
  readonly internalDeltaSize: number;
  readonly goalDeltaSize: number;
  readonly contextSize: number;
  readonly featureCount: number;
  readonly intuitionBaseSize: number;
  readonly intuitionInteroceptiveStart: number;
  readonly intuitionInteroceptiveSize: number;
  readonly intuitionNavigationStart: number;
  readonly intuitionNavigationSize: number;
  readonly intuitionNavigationAltitudeSize: number;
  private readonly inertialSize: number;
  private readonly navigationSize: number;
  private readonly interoceptiveSize: number;
  private readonly controlsSize: number;
  private readonly internalStart: number;

  constructor(readonly profile: AircraftProfile,
              interoceptiveWeights: InteroceptiveTensorWeights | null = null) {
    this.inertial = new FuzzyInertialTensor(profile);
    this.navigation = new FuzzyNavigationTensor(profile);
    this.interoceptive = new FuzzyInteroceptiveTensor(profile, interoceptiveWeights);
    this.controls = new FuzzyControlsTensor(profile);
    this.inertialSize = profile.fuzzySpeedCentresMps.length
      + profile.fuzzyVerticalSpeedCentresMps.length
      + profile.fuzzyPitchCentresRad.length
      + profile.fuzzyBankCentresRad.length
      + profile.fuzzyTurnCentresStdRate.length;
    this.navigationSize = profile.fuzzyAltitudeCentresFt.length
      + profile.fuzzyHeadingSectors;
    this.interoceptiveSize = INTEROCEPTIVE_CHANNELS.length;
    this.controlsSize = profile.fuzzyControlSurfaceCentres.length * 3
      + profile.fuzzyThrottleCentres.length;
    this.currentSize = this.inertialSize + this.navigationSize
      + this.interoceptiveSize + this.controlsSize;
    this.internalDeltaSize = this.currentSize;
    this.internalStart = this.currentSize;
    this.goalDeltaSize = profile.fuzzySpeedCentresMps.length
      + profile.fuzzyVerticalSpeedCentresMps.length
      + profile.fuzzyHeadingSectors + profile.fuzzyPitchCentresRad.length
      + profile.fuzzyBankCentresRad.length
      + profile.fuzzyThrottleCentres.length;
    this.contextSize = profile.fuzzyRateCentresRadS.length * 3
      + profile.fuzzyErrorCentresRad.length * 6
      + profile.fuzzySpeedErrorCentresMps.length
      + profile.fuzzyVsErrorCentresMps.length
      + profile.fuzzyIntegralCentres.length + 1;
    this.featureCount = this.currentSize + this.internalDeltaSize
      + this.goalDeltaSize + this.contextSize;
    this.intuitionBaseSize = this.inertialSize + this.navigationSize
      + this.interoceptiveSize + this.controlsSize
      + this.inertialSize + this.navigationSize
      + this.interoceptiveSize + this.controlsSize;
    this.intuitionNavigationStart = this.inertialSize;
    this.intuitionNavigationSize = this.navigationSize;
    this.intuitionNavigationAltitudeSize =
      profile.fuzzyAltitudeCentresFt.length;
    this.intuitionInteroceptiveStart = this.inertialSize + this.navigationSize;
    this.intuitionInteroceptiveSize = this.interoceptiveSize;
  }

  /** Compact anomaly-relevant slice for the Intuition gate: Inertial +
   *  Interoceptive + Controls current classes and their temporal deltas. */
  intuitionBase(features: readonly number[]): number[] {
    const slice = (start: number, length: number): number[] => {
      const out = new Array<number>(length).fill(0.0);
      for (let index = 0; index < length; index++) {
        out[index] = features[start + index] ?? 0.0;
      }
      return out;
    };
    const inertial = slice(0, this.inertialSize);
    const navigation = slice(this.inertialSize, this.navigationSize);
    const interoceptive = slice(this.inertialSize + this.navigationSize,
      this.interoceptiveSize);
    const controls = slice(this.inertialSize + this.navigationSize
      + this.interoceptiveSize, this.controlsSize);
    const deltaInertialStart = this.internalStart;
    const deltaInertial = slice(deltaInertialStart, this.inertialSize);
    const deltaNavigation = slice(deltaInertialStart + this.inertialSize,
      this.navigationSize);
    const deltaInteroceptive = slice(deltaInertialStart + this.inertialSize
      + this.navigationSize, this.interoceptiveSize);
    const deltaControls = slice(deltaInertialStart + this.inertialSize
      + this.navigationSize + this.interoceptiveSize, this.controlsSize);
    return [
      ...inertial, ...navigation, ...interoceptive, ...controls,
      ...deltaInertial, ...deltaNavigation, ...deltaInteroceptive,
      ...deltaControls,
    ];
  }

  reset(): void {
    this.previous = null;
  }

  encode(frame: SensorFrame, pattern: ElementPattern): number[] {
    const inertial = this.inertial.encode(frame);
    const navigation = this.navigation.encode(frame);
    const interoceptive = this.interoceptive.encode(frame);
    const controls = this.controls.encode(frame);
    const current = [
      ...inertial.vector, ...navigation.vector, ...interoceptive.vector,
      ...controls.vector,
    ];
    const internalDelta = current.map((value, index) =>
      value - (this.previous?.[index] ?? 0.0));
    this.previous = current;

    const speed = frameValue(frame, "airspeed") ?? 0.0;
    const vsi = frameValue(frame, "vertical_speed") ?? 0.0;
    const heading = frameValue(frame, "heading") ?? 0.0;
    const pitch = frameValue(frame, "pitch") ?? 0.0;
    const bank = frameValue(frame, "bank") ?? 0.0;
    const throttle = frameValue(frame, "throttle_position") ?? 0.0;
    const goalDelta: number[] = [];
    const addGoal = (currentClasses: Float64Array,
                     targetClasses: Float64Array): void => {
      for (let index = 0; index < currentClasses.length; index++) {
        goalDelta.push((targetClasses[index] ?? 0.0)
          - (currentClasses[index] ?? 0.0));
      }
    };
    const targetSpeed = pattern.speedError === null ? speed
      : speed + pattern.speedError;
    const targetVsi = pattern.vsError === null ? vsi
      : vsi + pattern.vsError;
    const targetHeading = pattern.headingError === null ? heading
      : heading + pattern.headingError;
    const targetPitch = pattern.pitchError === null ? pitch
      : pitch + pattern.pitchError;
    const targetBank = pattern.bankError === null ? bank
      : bank + pattern.bankError;
    addGoal(inertial.channels["inertial.asi"]!,
      reluFuzzy(targetSpeed, this.profile.fuzzySpeedCentresMps));
    addGoal(inertial.channels["inertial.vsi"]!,
      reluFuzzy(targetVsi, this.profile.fuzzyVerticalSpeedCentresMps));
    addGoal(navigation.channels["navigation.head"]!,
      reluFuzzyCyclic(targetHeading, this.profile.fuzzyHeadingSectors));
    addGoal(inertial.channels["inertial.pitch"]!,
      reluFuzzy(targetPitch, this.profile.fuzzyPitchCentresRad));
    addGoal(inertial.channels["inertial.bank"]!,
      reluFuzzy(targetBank, this.profile.fuzzyBankCentresRad));
    addGoal(controls.channels["controls.throttle"]!,
      reluFuzzy(pattern.throttleBase, this.profile.fuzzyThrottleCentres));
    const context: number[] = [];
    const addFuzzy = (value: number | null, centres: readonly number[]):
      void => {
      if (value === null || !Number.isFinite(value)) {
        for (let index = 0; index < centres.length; index++) {
          context.push(0.0);
        }
        return;
      }
      for (const activation of reluFuzzy(value, centres)) {
        context.push(activation);
      }
    };
    addFuzzy(pattern.rateP, this.profile.fuzzyRateCentresRadS);
    addFuzzy(pattern.rateQ, this.profile.fuzzyRateCentresRadS);
    addFuzzy(pattern.rateR, this.profile.fuzzyRateCentresRadS);
    addFuzzy(pattern.bankError, this.profile.fuzzyErrorCentresRad);
    addFuzzy(pattern.pitchError, this.profile.fuzzyErrorCentresRad);
    addFuzzy(pattern.speedError, this.profile.fuzzySpeedErrorCentresMps);
    addFuzzy(pattern.vsError, this.profile.fuzzyVsErrorCentresMps);
    addFuzzy(pattern.headingError, this.profile.fuzzyErrorCentresRad);
    addFuzzy(pattern.turnRemaining, this.profile.fuzzyErrorCentresRad);
    addFuzzy(pattern.turned, this.profile.fuzzyErrorCentresRad);
    addFuzzy(pattern.pitchIntegral, this.profile.fuzzyIntegralCentres);
    addFuzzy(pattern.alpha - pitch, this.profile.fuzzyErrorCentresRad);
    context.push(pattern.captureDone ? 1.0 : 0.0);
    return [...current, ...internalDelta, ...goalDelta, ...context];
  }
}

export interface SkillsSelection {
  readonly elementWeights: Float64Array;
  readonly expectedAnomaly: number;
  readonly emergencyWeights: Float64Array;
}

export interface ManoeuvreResolution {
  readonly manoeuvreIndex: number;
  readonly parameters: Float64Array;
  readonly phaseIndex: number | null;
  readonly headTo: boolean;
}

export interface IntuitionGate {
  readonly urgency: number;
  /** ManoeuvreTensor parameters routed through Intuition to Executive. */
  readonly parameters: Float64Array;
  /** Skill selected after Intuition resolves HEAD TO into a relative turn. */
  readonly manoeuvreIndex: number;
  readonly phaseIndex: number | null;
  readonly headTo: boolean;
}

function featureVector(features: readonly number[], size: number): number[] {
  const out = new Array<number>(size).fill(0.0);
  for (let index = 0; index < size; index++) {
    out[index] = features[index] ?? 0.0;
  }
  return out;
}

/** Deep-copy EVERY mutable bank/array so one brain's online practice
 *  does not leak into another brain or the loaded checkpoint. */
export function cloneUnifiedSnapshot(
  snapshot: UnifiedNetworkSnapshot,
): UnifiedNetworkSnapshot {
  return {
    ...snapshot,
    manoeuvreNames: [...snapshot.manoeuvreNames],
    elementNames: [...snapshot.elementNames],
    phaseCounts: [...snapshot.phaseCounts],
    interoceptiveWeights: snapshot.interoceptiveWeights.map((row) => [...row]),
    interoceptiveBiases: [...snapshot.interoceptiveBiases],
    executiveWeights: snapshot.executiveWeights.map((mission) =>
      mission.map((element) => element === null ? null
        : element.map((row) => [...row]))),
    executiveBiases: snapshot.executiveBiases.map((mission) =>
      mission.map((biases) => biases === null ? null : [...biases])),
    manoeuvreWeights: snapshot.manoeuvreWeights.map((row) => [...row]),
    skillsElements: snapshot.skillsElements.map((mission) =>
      mission.map((phase) => [...phase])),
    skillsExpectedAnomaly: snapshot.skillsExpectedAnomaly.map((row) => [...row]),
    skillsEmergency: snapshot.skillsEmergency.map((row) => [...row]),
    intuitionWeights: snapshot.intuitionWeights.map((row) => [...row]),
    intuitionBiases: [...snapshot.intuitionBiases],
  };
}

function pickNumber(a: number, b: number | undefined,
                    rng: { uniform(): number }): number {
  return b !== undefined && rng.uniform() < 0.5 ? b : a;
}

/** Whole-model GA crossover: every numeric bank mixes values from the
 *  two parent snapshots by the dice stream; the result is a fresh deep
 *  copy (never aliases either parent). */
export function weaveUnifiedSnapshots(
  a: UnifiedNetworkSnapshot,
  b: UnifiedNetworkSnapshot,
  rng: { uniform(): number },
): UnifiedNetworkSnapshot {
  const mix1 = (av: readonly number[], bv: readonly number[] | undefined):
    number[] => av.map((value, index) =>
      pickNumber(value, bv?.[index], rng));
  const mix2 = (av: readonly (readonly number[])[], bv: readonly (readonly number[])[] | undefined):
    number[][] => av.map((row, index) => mix1(row, bv?.[index]));
  const mix3 = (av: readonly (readonly (readonly number[])[] | null)[],
                bv: readonly (readonly (readonly number[])[] | null)[] | undefined):
    (number[][] | null)[] => av.map((element, index) => {
      if (element === null) return null;
      const other = bv?.[index] ?? null;
      return element.map((row, rowIndex) =>
        mix1(row, other?.[rowIndex]));
    });
  return {
    ...cloneUnifiedSnapshot(a),
    interoceptiveWeights: mix2(a.interoceptiveWeights, b.interoceptiveWeights),
    interoceptiveBiases: mix1(a.interoceptiveBiases, b.interoceptiveBiases),
    executiveWeights: a.executiveWeights.map((mission, missionIndex) =>
      mix3(mission, b.executiveWeights[missionIndex])),
    executiveBiases: a.executiveBiases.map((mission, missionIndex) =>
      mission.map((biases, elementIndex) =>
        biases === null ? null : mix1(biases,
          b.executiveBiases[missionIndex]?.[elementIndex] ?? undefined))),
    manoeuvreWeights: mix2(a.manoeuvreWeights, b.manoeuvreWeights),
    skillsElements: a.skillsElements.map((mission, missionIndex) =>
      mix2(mission, b.skillsElements[missionIndex])),
    skillsExpectedAnomaly: mix2(a.skillsExpectedAnomaly,
      b.skillsExpectedAnomaly),
    skillsEmergency: mix2(a.skillsEmergency, b.skillsEmergency),
    intuitionWeights: mix2(a.intuitionWeights, b.intuitionWeights),
    intuitionBiases: mix1(a.intuitionBiases, b.intuitionBiases),
  };
}

function mutateNumericTree(value: unknown, rng: { uniform(): number },
                          rate: number, jitter: number): unknown {
  if (!Array.isArray(value)) {
    return value;
  }
  if (value.length === 0) {
    return [];
  }
  if (typeof value[0] === "number") {
    return (value as number[]).map((entry) => {
      if (rng.uniform() >= rate) {
        return entry;
      }
      const scaled = entry * (1.0 + jitter * (2.0 * rng.uniform() - 1.0));
      return Math.max(-100, Math.min(100, scaled));
    });
  }
  return value.map((child) => child === null ? null
    : mutateNumericTree(child, rng, rate, jitter));
}

/** Whole-model GA mutation: a small multiplicative jitter on a random
 *  fraction of every learned bank, returning a fresh deep copy. */
export function mutateUnifiedSnapshot(
  snapshot: UnifiedNetworkSnapshot,
  rng: { uniform(): number },
  rate: number = 0.05,
  jitter: number = 0.10,
): UnifiedNetworkSnapshot {
  const copy = cloneUnifiedSnapshot(snapshot);
  const mutate = <T>(value: T): T =>
    mutateNumericTree(value, rng, rate, jitter) as T;
  return {
    ...copy,
    interoceptiveWeights: mutate(copy.interoceptiveWeights),
    interoceptiveBiases: mutate(copy.interoceptiveBiases),
    executiveWeights: mutate(copy.executiveWeights),
    executiveBiases: mutate(copy.executiveBiases),
    manoeuvreWeights: mutate(copy.manoeuvreWeights),
    skillsElements: mutate(copy.skillsElements),
    skillsExpectedAnomaly: mutate(copy.skillsExpectedAnomaly),
    skillsEmergency: mutate(copy.skillsEmergency),
    intuitionWeights: mutate(copy.intuitionWeights),
    intuitionBiases: mutate(copy.intuitionBiases),
  };
}

export class UnifiedTensorNetwork {
  constructor(readonly snapshot: UnifiedNetworkSnapshot) {}

  static fromSnapshot(snapshot: UnifiedNetworkSnapshot): UnifiedTensorNetwork {
    if (snapshot.version !== UNIFIED_NETWORK_VERSION) {
      throw new Error("unified-network: unsupported version");
    }
    return new UnifiedTensorNetwork(snapshot);
  }

  get manoeuvreNames(): readonly string[] {
    return this.snapshot.manoeuvreNames;
  }

  manoeuvreIndex(name: string): number {
    return this.snapshot.manoeuvreNames.indexOf(name);
  }

  manoeuvreWeights(manoeuvreIndex: number): Float64Array {
    const row = this.snapshot.manoeuvreWeights[manoeuvreIndex];
    const out = new Float64Array(this.snapshot.manoeuvreNames.length);
    if (row !== undefined) {
      out.set(row);
    }
    return out;
  }

  skills(manoeuvreIndex: number, phaseIndex: number): SkillsSelection {
    const elementCount = this.snapshot.elementNames.length;
    const normal = new Float64Array(elementCount);
    const emergency = new Float64Array(elementCount);
    const phaseRows = this.snapshot.skillsElements[manoeuvreIndex];
    const row = phaseRows?.[phaseIndex];
    if (row !== undefined) {
      normal.set(row);
    }
    const emergencyRow = this.snapshot.skillsEmergency[manoeuvreIndex];
    if (emergencyRow !== undefined) {
      emergency.set(emergencyRow);
    }
    const anomaly = this.snapshot.skillsExpectedAnomaly[manoeuvreIndex]?.[
      phaseIndex] ?? 0.0;
    return {
      elementWeights: normal,
      expectedAnomaly: Math.max(0.0, Math.min(1.0, anomaly)),
      emergencyWeights: emergency,
    };
  }

  /** Build the full ExecutiveTensor input: Temporal features followed by
   *  the selected manoeuvre's parameter classes. Accepts either base
   *  features (and parameters separately) or an already-concatenated
   *  feature vector of snapshot.featureCount entries. */
  executiveInput(features: readonly number[],
                 parameters?: ArrayLike<number> | null): number[] {
    const snap = this.snapshot;
    const input = featureVector(features, snap.featureCount);
    const baseSize = Math.max(0, snap.featureCount - snap.manoeuvreParameterWidth);
    if (features.length <= baseSize && parameters !== undefined
        && parameters !== null) {
      for (let index = 0; index < snap.manoeuvreParameterWidth; index++) {
        input[baseSize + index] = parameters[index] ?? 0.0;
      }
    }
    return input;
  }

  executive(manoeuvreIndex: number, features: readonly number[],
            elementWeights: ArrayLike<number>,
            parameters?: ArrayLike<number> | null): Float64Array {
    const output = new Float64Array(this.snapshot.outputCount);
    const input = this.executiveInput(features, parameters);
    const manoeuvreWeights = this.snapshot.executiveWeights[manoeuvreIndex];
    const manoeuvreBiases = this.snapshot.executiveBiases[manoeuvreIndex];
    if (manoeuvreWeights === undefined || manoeuvreBiases === undefined) {
      return output;
    }
    for (let element = 0; element < elementWeights.length; element++) {
      const weight = elementWeights[element] ?? 0.0;
      if (Math.abs(weight) < 1e-12) {
        continue;
      }
      const weights = manoeuvreWeights[element];
      const biases = manoeuvreBiases[element];
      if (weights === null || weights === undefined
          || biases === null || biases === undefined) {
        continue;
      }
      for (let channel = 0; channel < this.snapshot.outputCount; channel++) {
        const row = weights[channel];
        if (row === undefined) {
          continue;
        }
        let sum = biases[channel] ?? 0.0;
        for (let index = 0; index < input.length; index++) {
          sum += (row[index] ?? 0.0) * input[index];
        }
        output[channel] += weight * sum;
      }
    }
    return output;
  }

  /** One online least-squares (SGD) update to a manoeuvre/element bank.
   *  Same features, manoeuvre parameters, and target scaling as offline
   *  training. */
  learnExecutive(manoeuvreIndex: number, elementId: number,
                 features: readonly number[], target: readonly number[],
                 learningRate: number = 0.02,
                 parameters?: ArrayLike<number> | null): void {
    const snap = this.snapshot;
    const manoeuvreWeights = snap.executiveWeights[manoeuvreIndex] as
      | (number[][] | null)[]
      | undefined;
    const manoeuvreBiases = snap.executiveBiases[manoeuvreIndex] as
      | (number[] | null)[]
      | undefined;
    const weights = manoeuvreWeights?.[elementId];
    const biases = manoeuvreBiases?.[elementId];
    if (weights === null || weights === undefined
        || biases === null || biases === undefined) {
      return;
    }
    const input = this.executiveInput(features, parameters);
    const rate = Math.max(0.0, Math.min(0.5, learningRate));
    for (let channel = 0; channel < snap.outputCount; channel++) {
      const row = weights[channel];
      if (row === undefined) continue;
      let prediction = biases[channel] ?? 0.0;
      for (let index = 0; index < input.length; index++) {
        prediction += (row[index] ?? 0.0) * input[index]!;
      }
      const error = (target[channel] ?? 0.0) - prediction;
      const delta = rate * error;
      for (let index = 0; index < input.length; index++) {
        row[index] = Math.max(-100, Math.min(100,
          (row[index] ?? 0.0) + delta * input[index]!));
      }
      biases[channel] = Math.max(-100, Math.min(100,
        (biases[channel] ?? 0.0) + delta));
    }
  }

  intuitionFeatures(intuitionBase: readonly number[],
                    elementWeights: ArrayLike<number>,
                    expectedAnomaly: number,
                    parameters?: ArrayLike<number> | null): number[] {
    const parameterWidth = this.snapshot.manoeuvreParameterWidth;
    const baseSize = this.snapshot.intuitionInputSize
      - elementWeights.length - 1 - parameterWidth;
    const out = featureVector(intuitionBase, Math.max(0, baseSize));
    for (let index = 0; index < elementWeights.length; index++) {
      out.push(elementWeights[index] ?? 0.0);
    }
    out.push(expectedAnomalyScalar(expectedAnomaly));
    for (let index = 0; index < parameterWidth; index++) {
      out.push(parameters?.[index] ?? 0.0);
    }
    return out;
  }

  /** Circuit-breaker hazard stage: EXPECTED only suppresses inside the
   *  INCIPIENT -> DEVELOPED window; DEVELOPED always overrides; low-speed
   *  ground roll is not an airborne stall. Returns null when no hazard
   *  is active so the learned Intuition gate decides. */
  private hazardGate(intuitionBase: readonly number[],
                     parameters?: ArrayLike<number> | null): number | null {
    const snap = this.snapshot;
    const start = snap.intuitionInteroceptiveStart;
    const size = snap.intuitionInteroceptiveSize;
    if (size <= 0 || start < 0) return null;
    const navStart = snap.intuitionNavigationStart;
    const altSize = snap.intuitionNavigationAltitudeSize;
    if (navStart >= 0 && altSize > 0) {
      let altSum = 0.0;
      let highAlt = 0.0;
      let class500 = 0.0;
      for (let index = 0; index < altSize; index++) {
        const value = intuitionBase[navStart + index] ?? 0.0;
        altSum += value;
        if (index === 1) class500 = value;
        if (index >= 2) highAlt += value;
      }
      if (altSum > 0.001 && highAlt <= 0.001 && class500 <= 0.5) {
        return 0.0;
      }
    }
    const channels = INTEROCEPTIVE_CHANNELS as readonly string[];
    const indexOf = (channel: string): number =>
      channels.indexOf(channel);
    const actual = (channel: string): number => {
      const index = indexOf(channel);
      return index >= 0 && index < size
        ? intuitionBase[start + index] ?? 0.0 : 0.0;
    };
    const expected = (channel: string): number => {
      const index = indexOf(channel);
      if (index < 0 || index >= size) return 0.0;
      const offset = snap.manoeuvreParameterWidth - size;
      if (offset < 0 || parameters === undefined || parameters === null) {
        return 0.0;
      }
      return parameters[offset + index] ?? 0.0;
    };
    const incipient = snap.interoceptiveIncipientThreshold;
    const developed = snap.interoceptiveDevelopedThreshold;
    const stallValue = actual("interoceptive.stall");
    const hazards = [
      { channel: "interoceptive.stall", value: stallValue },
      {
        channel: "interoceptive.spin_left",
        value: stallValue >= developed
          ? actual("interoceptive.spin_left") : 0.0,
      },
      {
        channel: "interoceptive.spin_right",
        value: stallValue >= developed
          ? actual("interoceptive.spin_right") : 0.0,
      },
    ];
    if (hazards.some((hazard) => hazard.value >= developed)) return 1.0;
    const incipientHazards = hazards.filter(
      (hazard) => hazard.value >= incipient);
    if (incipientHazards.length === 0) return null;
    // EXPECTED may suppress only incipient hazards; unexpected incipient
    // hazards are left to the learned Intuition gate.
    return incipientHazards.every((hazard) =>
      expected(hazard.channel) >= 0.5) ? 0.0 : null;
  }

  intuition(manoeuvreIndex: number, intuitionBase: readonly number[],
            elementWeights: ArrayLike<number>,
            expectedAnomaly: number,
            parameters?: ArrayLike<number> | null): number {
    const input = this.intuitionFeatures(intuitionBase, elementWeights,
      expectedAnomaly, parameters);
    const weights = this.snapshot.intuitionWeights[manoeuvreIndex]
      ?? this.snapshot.intuitionWeights[0] ?? [];
    const bias = this.snapshot.intuitionBiases[manoeuvreIndex]
      ?? this.snapshot.intuitionBiases[0] ?? 0.0;
    let sum = bias;
    const count = Math.min(input.length, weights.length);
    for (let index = 0; index < count; index++) {
      sum += (weights[index] ?? 0.0) * input[index];
    }
    const urgency = Math.max(0.0, Math.min(1.0, sum));
    const gated = this.hazardGate(intuitionBase, parameters);
    return gated === null ? urgency : gated;
  }

  /** HEAD TO is itself a skill: its absolute destination stays in
   *  `waypoint_bearing`, and the HeadTo skill's own phase law monitors
   *  heading feedback until capture. Intuition routes the parameters to
   *  Skills/Executive without translating HEAD TO into a relative turn. */
  resolveManoeuvre(manoeuvreIndex: number,
                   _intuitionBase: readonly number[],
                   parameters?: ArrayLike<number> | null):
    ManoeuvreResolution {
    const snap = this.snapshot;
    const passed = new Float64Array(snap.manoeuvreParameterWidth);
    if (parameters !== undefined && parameters !== null) {
      for (let index = 0; index < passed.length; index++) {
        passed[index] = parameters[index] ?? 0.0;
      }
    }
    const name = snap.manoeuvreNames[manoeuvreIndex] ?? "";
    return {
      manoeuvreIndex,
      parameters: passed,
      phaseIndex: null,
      headTo: name === "head_to",
    };
  }

  /** Intuition sees the ManoeuvreTensor parameters (including the
   *  expected interoceptive classes) and routes them onward to Skills and
   *  Executive. HEAD TO remains the selected skill. */
  intuitionGate(manoeuvreIndex: number, intuitionBase: readonly number[],
                elementWeights: ArrayLike<number>,
                expectedAnomaly: number,
                parameters?: ArrayLike<number> | null): IntuitionGate {
    const resolved = this.resolveManoeuvre(manoeuvreIndex, intuitionBase,
      parameters);
    const urgency = this.intuition(resolved.manoeuvreIndex, intuitionBase,
      elementWeights, expectedAnomaly, resolved.parameters);
    return {
      urgency,
      parameters: resolved.parameters,
      manoeuvreIndex: resolved.manoeuvreIndex,
      phaseIndex: resolved.phaseIndex,
      headTo: resolved.headTo,
    };
  }
}

function expectedAnomalyScalar(value: number): number {
  return Math.max(0.0, Math.min(1.0, value));
}

function numberText(value: number): string {
  if (!Number.isFinite(value)) {
    throw new Error("unified-network-csv: non-finite weight");
  }
  return Object.is(value, -0) ? "0" : String(value);
}

export function serializeUnifiedNetworkCsv(
  snapshot: UnifiedNetworkSnapshot,
): string {
  if (snapshot.version !== UNIFIED_NETWORK_VERSION) {
    throw new Error("unified-network-csv: unsupported version");
  }
  const lines: string[] = [
    `# version=${snapshot.version}`,
    `# trainingSeed=${snapshot.trainingSeed}`,
    `# manoeuvreCount=${snapshot.manoeuvreNames.length}`,
    `# elementCount=${snapshot.elementNames.length}`,
    `# featureCount=${snapshot.featureCount}`,
    `# manoeuvreParameterWidth=${snapshot.manoeuvreParameterWidth}`,
    `# outputCount=${snapshot.outputCount}`,
    `# intuitionInputSize=${snapshot.intuitionInputSize}`,
    `# intuitionInteroceptiveStart=${snapshot.intuitionInteroceptiveStart}`,
    `# intuitionInteroceptiveSize=${snapshot.intuitionInteroceptiveSize}`,
    `# intuitionNavigationStart=${snapshot.intuitionNavigationStart}`,
    `# intuitionNavigationSize=${snapshot.intuitionNavigationSize}`,
    `# intuitionNavigationAltitudeSize=${snapshot.intuitionNavigationAltitudeSize}`,
    `# interoceptiveIncipientThreshold=${snapshot.interoceptiveIncipientThreshold}`,
    `# interoceptiveDevelopedThreshold=${snapshot.interoceptiveDevelopedThreshold}`,
    `# interoceptiveInputSize=${snapshot.interoceptiveInputSize}`,
    `# interoceptiveOutputCount=${snapshot.interoceptiveOutputCount}`,
  ];
  snapshot.manoeuvreNames.forEach((name, index) => {
    lines.push(`# manoeuvre.${index}=${name}`);
  });
  snapshot.elementNames.forEach((name, index) => {
    lines.push(`# element.${index}=${name}`);
  });
  snapshot.phaseCounts.forEach((count, index) => {
    lines.push(`# phaseCount.${index}=${count}`);
  });
  lines.push("section,manoeuvre,phase,element,output,index,value");
  const row = (section: string, manoeuvre: number, phase: number,
               element: number, output: number, index: number,
               value: number): void => {
    lines.push(`${section},${manoeuvre},${phase},${element},${output},`
      + `${index},${numberText(value)}`);
  };
  snapshot.interoceptiveWeights.forEach((weightsRow, output) => {
    weightsRow.forEach((value, index) => {
      row("interoceptive_weight", output, 0, 0, 0, index, value);
    });
  });
  snapshot.interoceptiveBiases.forEach((value, output) => {
    row("interoceptive_bias", output, 0, 0, 0, 0, value);
  });
  snapshot.manoeuvreWeights.forEach((weightsRow, manoeuvre) => {
    weightsRow.forEach((value, index) => {
      row("manoeuvre", manoeuvre, 0, 0, 0, index, value);
    });
  });
  snapshot.skillsElements.forEach((phases, manoeuvre) => {
    phases.forEach((elements, phase) => {
      elements.forEach((value, element) => {
        row("skills_element", manoeuvre, phase, element, 0, 0, value);
      });
    });
  });
  snapshot.skillsExpectedAnomaly.forEach((phases, manoeuvre) => {
    phases.forEach((value, phase) => {
      row("skills_anomaly", manoeuvre, phase, 0, 0, 0, value);
    });
  });
  snapshot.skillsEmergency.forEach((elements, manoeuvre) => {
    elements.forEach((value, element) => {
      row("skills_emergency", manoeuvre, 0, element, 0, 0, value);
    });
  });
  snapshot.executiveWeights.forEach((manoeuvreElements, manoeuvre) => {
    manoeuvreElements.forEach((channels, element) => {
      if (channels === null) return;
      channels.forEach((weights, output) => {
        weights.forEach((value, index) => {
          row("executive_weight", manoeuvre, 0, element, output, index, value);
        });
      });
    });
  });
  snapshot.executiveBiases.forEach((manoeuvreElements, manoeuvre) => {
    manoeuvreElements.forEach((biases, element) => {
      if (biases === null) return;
      biases.forEach((value, output) => {
        row("executive_bias", manoeuvre, 0, element, output, 0, value);
      });
    });
  });
  snapshot.intuitionWeights.forEach((weights, manoeuvre) => {
    weights.forEach((value, index) => {
      row("intuition_weight", manoeuvre, 0, 0, 0, index, value);
    });
  });
  snapshot.intuitionBiases.forEach((value, manoeuvre) => {
    row("intuition_bias", manoeuvre, 0, 0, 0, 0, value);
  });
  return `${lines.join("\n")}\n`;
}

function parseInteger(text: string, label: string): number {
  const value = Number(text);
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`unified-network-csv: invalid ${label}`);
  }
  return value;
}

export function parseUnifiedNetworkCsv(text: string):
  UnifiedNetworkSnapshot {
  const meta = new Map<string, string>();
  let headerSeen = false;
  const rows: string[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.length === 0) {
      continue;
    }
    if (line.startsWith("#")) {
      const body = line.slice(1).trim();
      const equals = body.indexOf("=");
      if (equals > 0) {
        meta.set(body.slice(0, equals).trim(), body.slice(equals + 1).trim());
      }
      continue;
    }
    if (!headerSeen) {
      if (line !== "section,manoeuvre,phase,element,output,index,value") {
        throw new Error("unified-network-csv: missing header");
      }
      headerSeen = true;
      continue;
    }
    rows.push(line);
  }
  if (!headerSeen) {
    throw new Error("unified-network-csv: empty file");
  }
  const version = meta.get("version") ?? UNIFIED_NETWORK_VERSION;
  if (version !== UNIFIED_NETWORK_VERSION) {
    throw new Error("unified-network-csv: unsupported version");
  }
  const trainingSeed = Number(meta.get("trainingSeed") ?? "0");
  if (!Number.isSafeInteger(trainingSeed) || trainingSeed < 0) {
    throw new Error("unified-network-csv: invalid trainingSeed");
  }
  const manoeuvreCount = parseInteger(meta.get("manoeuvreCount") ?? "", "manoeuvreCount");
  const elementCount = parseInteger(meta.get("elementCount") ?? "", "elementCount");
  const featureCount = parseInteger(meta.get("featureCount") ?? "", "featureCount");
  const manoeuvreParameterWidth = parseInteger(
    meta.get("manoeuvreParameterWidth") ?? "0", "manoeuvreParameterWidth");
  const outputCount = parseInteger(meta.get("outputCount") ?? "", "outputCount");
  const intuitionInputSize = parseInteger(
    meta.get("intuitionInputSize") ?? "", "intuitionInputSize");
  const intuitionInteroceptiveStart = parseInteger(
    meta.get("intuitionInteroceptiveStart") ?? "0",
    "intuitionInteroceptiveStart");
  const intuitionInteroceptiveSize = parseInteger(
    meta.get("intuitionInteroceptiveSize") ?? "0",
    "intuitionInteroceptiveSize");
  const intuitionNavigationStart = parseInteger(
    meta.get("intuitionNavigationStart") ?? "0",
    "intuitionNavigationStart");
  const intuitionNavigationSize = parseInteger(
    meta.get("intuitionNavigationSize") ?? "0",
    "intuitionNavigationSize");
  const intuitionNavigationAltitudeSize = parseInteger(
    meta.get("intuitionNavigationAltitudeSize") ?? "0",
    "intuitionNavigationAltitudeSize");
  const interoceptiveIncipientThreshold = Number(
    meta.get("interoceptiveIncipientThreshold") ?? "0.5");
  const interoceptiveDevelopedThreshold = Number(
    meta.get("interoceptiveDevelopedThreshold") ?? "0.75");
  if (!Number.isFinite(interoceptiveIncipientThreshold)
      || !Number.isFinite(interoceptiveDevelopedThreshold)) {
    throw new Error("unified-network-csv: invalid interoceptive thresholds");
  }
  const interoceptiveInputSize = parseInteger(
    meta.get("interoceptiveInputSize") ?? "0", "interoceptiveInputSize");
  const interoceptiveOutputCount = parseInteger(
    meta.get("interoceptiveOutputCount") ?? "0", "interoceptiveOutputCount");
  const manoeuvreNames = Array.from({ length: manoeuvreCount }, (_, index) =>
    meta.get(`manoeuvre.${index}`) ?? "");
  const elementNames = Array.from({ length: elementCount }, (_, index) =>
    meta.get(`element.${index}`) ?? "");
  const phaseCounts = Array.from({ length: manoeuvreCount }, (_, index) =>
    parseInteger(meta.get(`phaseCount.${index}`) ?? "0", `phaseCount.${index}`));
  const executiveWeights: (number[][] | null)[][] = Array.from(
    { length: manoeuvreCount }, () => new Array(elementCount).fill(null));
  const executiveBiases: (number[] | null)[][] = Array.from(
    { length: manoeuvreCount }, () => new Array(elementCount).fill(null));
  const manoeuvreWeights = Array.from({ length: manoeuvreCount }, () =>
    new Array<number>(manoeuvreCount).fill(0.0));
  const skillsElements = Array.from({ length: manoeuvreCount }, (_, mission) =>
    Array.from({ length: phaseCounts[mission] }, () =>
      new Array<number>(elementCount).fill(0.0)));
  const skillsExpectedAnomaly = Array.from({ length: manoeuvreCount }, (_, mission) =>
    new Array<number>(phaseCounts[mission]).fill(0.0));
  const skillsEmergency = Array.from({ length: manoeuvreCount }, () =>
    new Array<number>(elementCount).fill(0.0));
  const intuitionWeights = Array.from({ length: manoeuvreCount }, () =>
    new Array<number>(intuitionInputSize).fill(0.0));
  const intuitionBiases = new Array<number>(manoeuvreCount).fill(0.0);
  const interoceptiveWeights = Array.from({ length: interoceptiveOutputCount }, () =>
    new Array<number>(interoceptiveInputSize).fill(0.0));
  const interoceptiveBiases = new Array<number>(interoceptiveOutputCount).fill(0.0);
  for (const line of rows) {
    const fields = line.split(",");
    if (fields.length !== 7) {
      throw new Error("unified-network-csv: malformed row");
    }
    const section = fields[0].trim();
    const mission = parseInteger(fields[1], "manoeuvre");
    const phase = parseInteger(fields[2], "phase");
    const element = parseInteger(fields[3], "element");
    const output = parseInteger(fields[4], "output");
    const index = parseInteger(fields[5], "index");
    const value = Number(fields[6]);
    if (!Number.isFinite(value)) {
      throw new Error("unified-network-csv: non-finite value");
    }
    if (section === "interoceptive_weight") {
      if (mission >= interoceptiveOutputCount || index >= interoceptiveInputSize) {
        throw new Error("unified-network-csv: interoceptive weight out of bounds");
      }
      interoceptiveWeights[mission][index] = value;
    } else if (section === "interoceptive_bias") {
      if (mission >= interoceptiveOutputCount) {
        throw new Error("unified-network-csv: interoceptive bias out of bounds");
      }
      interoceptiveBiases[mission] = value;
    } else if (section === "manoeuvre") {
      if (mission >= manoeuvreCount || index >= manoeuvreCount) {
        throw new Error("unified-network-csv: manoeuvre row out of bounds");
      }
      manoeuvreWeights[mission][index] = value;
    } else if (section === "skills_element") {
      if (mission >= manoeuvreCount || phase >= phaseCounts[mission]
          || element >= elementCount) {
        throw new Error("unified-network-csv: skills row out of bounds");
      }
      skillsElements[mission][phase][element] = value;
    } else if (section === "skills_anomaly") {
      if (mission >= manoeuvreCount || phase >= phaseCounts[mission]) {
        throw new Error("unified-network-csv: anomaly row out of bounds");
      }
      skillsExpectedAnomaly[mission][phase] = value;
    } else if (section === "skills_emergency") {
      if (mission >= manoeuvreCount || element >= elementCount) {
        throw new Error("unified-network-csv: emergency row out of bounds");
      }
      skillsEmergency[mission][element] = value;
    } else if (section === "executive_weight") {
      if (mission >= manoeuvreCount || element >= elementCount
          || output >= outputCount || index >= featureCount) {
        throw new Error("unified-network-csv: executive row out of bounds");
      }
      if (executiveWeights[mission][element] === null) {
        executiveWeights[mission][element] = Array.from(
          { length: outputCount }, () =>
            new Array<number>(featureCount).fill(0.0));
      }
      executiveWeights[mission][element]![output][index] = value;
    } else if (section === "executive_bias") {
      if (mission >= manoeuvreCount || element >= elementCount
          || output >= outputCount) {
        throw new Error("unified-network-csv: executive bias out of bounds");
      }
      if (executiveBiases[mission][element] === null) {
        executiveBiases[mission][element] = new Array<number>(outputCount)
          .fill(0.0);
      }
      executiveBiases[mission][element]![output] = value;
    } else if (section === "intuition_weight") {
      if (mission >= manoeuvreCount || index >= intuitionInputSize) {
        throw new Error("unified-network-csv: intuition row out of bounds");
      }
      intuitionWeights[mission][index] = value;
    } else if (section === "intuition_bias") {
      if (mission >= manoeuvreCount) {
        throw new Error("unified-network-csv: intuition bias out of bounds");
      }
      intuitionBiases[mission] = value;
    } else {
      throw new Error(`unified-network-csv: unknown section ${section}`);
    }
  }
  return {
    version: UNIFIED_NETWORK_VERSION,
    trainingSeed,
    manoeuvreNames,
    elementNames,
    phaseCounts,
    featureCount,
    manoeuvreParameterWidth,
    outputCount,
    intuitionInputSize,
    intuitionInteroceptiveStart,
    intuitionInteroceptiveSize,
    intuitionNavigationStart,
    intuitionNavigationSize,
    intuitionNavigationAltitudeSize,
    interoceptiveIncipientThreshold,
    interoceptiveDevelopedThreshold,
    interoceptiveInputSize,
    interoceptiveOutputCount,
    interoceptiveWeights,
    interoceptiveBiases,
    executiveWeights,
    executiveBiases,
    manoeuvreWeights,
    skillsElements,
    skillsExpectedAnomaly,
    skillsEmergency,
    intuitionWeights,
    intuitionBiases,
  };
}
