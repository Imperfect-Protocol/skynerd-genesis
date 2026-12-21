/**
 * Unified mission -> waypoint -> execution -> intuition tensor network.
 *
 * One combined network structure stores every mission's waypoint weights,
 * one shared per-element ExecutionTensor, and the always-active
 * IntuitionTensor gate in a single CSV checkpoint. Mission selection is a
 * one-hot weight vector over the stacked mission dimension; waypoint
 * selection is a weight vector over the shared element axis; anomaly
 * expectation is another weight dimension (0 = normal, 1 = expected).
 */
import { type AircraftProfile } from "../config/profile.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type ElementPattern } from "../../learning/school.js";
import {
  ENERGY_CHANNELS, FuzzyControlsTensor, FuzzyEnergyTensor,
  FuzzyFlightTensor, FuzzyLocationTensor, reluFuzzy, reluFuzzyCyclic,
  type EnergyTensorWeights,
} from "../tensors/fuzzy.js";

export const UNIFIED_NETWORK_VERSION = "unified-network/1";

export interface UnifiedNetworkSnapshot {
  readonly version: typeof UNIFIED_NETWORK_VERSION;
  readonly missionNames: readonly string[];
  readonly elementNames: readonly string[];
  readonly phaseCounts: readonly number[];
  readonly featureCount: number;
  readonly outputCount: number;
  readonly intuitionInputSize: number;
  readonly energyInputSize: number;
  readonly energyOutputCount: number;
  readonly energyWeights: readonly (readonly number[])[];
  readonly energyBiases: readonly number[];
  readonly executionWeights: readonly (
    readonly (readonly (readonly number[])[] | null)[])[];
  readonly executionBiases: readonly (
    readonly (readonly number[] | null)[])[];
  readonly missionWeights: readonly (readonly number[])[];
  readonly waypointElements: readonly (readonly (readonly number[])[])[];
  readonly waypointExpectedAnomaly: readonly (readonly number[])[];
  readonly waypointEmergency: readonly (readonly number[])[];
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
  private readonly flight: FuzzyFlightTensor;
  private readonly location: FuzzyLocationTensor;
  private readonly energy: FuzzyEnergyTensor;
  private readonly controls: FuzzyControlsTensor;
  private previous: number[] | null = null;
  readonly currentSize: number;
  readonly internalDeltaSize: number;
  readonly goalDeltaSize: number;
  readonly contextSize: number;
  readonly featureCount: number;
  readonly intuitionBaseSize: number;
  private readonly flightSize: number;
  private readonly locationSize: number;
  private readonly energySize: number;
  private readonly controlsSize: number;
  private readonly internalStart: number;

  constructor(readonly profile: AircraftProfile,
              energyWeights: EnergyTensorWeights | null = null) {
    this.flight = new FuzzyFlightTensor(profile);
    this.location = new FuzzyLocationTensor(profile);
    this.energy = new FuzzyEnergyTensor(profile, energyWeights);
    this.controls = new FuzzyControlsTensor(profile);
    this.flightSize = profile.fuzzySpeedCentresMps.length
      + profile.fuzzyVerticalSpeedCentresMps.length
      + profile.fuzzyHeadingSectors + profile.fuzzyPitchCentresRad.length
      + profile.fuzzyBankCentresRad.length
      + profile.fuzzyTurnCentresStdRate.length;
    this.locationSize = profile.fuzzyAltitudeCentresFt.length
      + profile.fuzzyHeadingSectors;
    this.energySize = ENERGY_CHANNELS.length;
    this.controlsSize = profile.fuzzyControlSurfaceCentres.length * 3
      + profile.fuzzyThrottleCentres.length;
    this.currentSize = this.flightSize + this.locationSize
      + this.energySize + this.controlsSize;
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
    this.intuitionBaseSize = this.flightSize + this.energySize
      + this.controlsSize + this.flightSize + this.energySize
      + this.controlsSize;
  }

  /** Compact anomaly-relevant slice for the Intuition gate: Flight +
   *  Energy + Controls current classes and their temporal deltas. */
  intuitionBase(features: readonly number[]): number[] {
    const slice = (start: number, length: number): number[] => {
      const out = new Array<number>(length).fill(0.0);
      for (let index = 0; index < length; index++) {
        out[index] = features[start + index] ?? 0.0;
      }
      return out;
    };
    const flight = slice(0, this.flightSize);
    const energy = slice(this.flightSize + this.locationSize,
      this.energySize);
    const controls = slice(this.flightSize + this.locationSize
      + this.energySize, this.controlsSize);
    const deltaFlight = slice(this.internalStart, this.flightSize);
    const deltaEnergy = slice(this.internalStart + this.flightSize
      + this.locationSize, this.energySize);
    const deltaControls = slice(this.internalStart + this.flightSize
      + this.locationSize + this.energySize, this.controlsSize);
    return [
      ...flight, ...energy, ...controls,
      ...deltaFlight, ...deltaEnergy, ...deltaControls,
    ];
  }

  reset(): void {
    this.previous = null;
  }

  encode(frame: SensorFrame, pattern: ElementPattern): number[] {
    const flight = this.flight.encode(frame);
    const location = this.location.encode(frame);
    const energy = this.energy.encode(frame);
    const controls = this.controls.encode(frame);
    const current = [
      ...flight.vector, ...location.vector, ...energy.vector,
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
    addGoal(flight.channels["flight.asi"]!,
      reluFuzzy(targetSpeed, this.profile.fuzzySpeedCentresMps));
    addGoal(flight.channels["flight.vsi"]!,
      reluFuzzy(targetVsi, this.profile.fuzzyVerticalSpeedCentresMps));
    addGoal(flight.channels["flight.head"]!,
      reluFuzzyCyclic(targetHeading, this.profile.fuzzyHeadingSectors));
    addGoal(flight.channels["flight.pitch"]!,
      reluFuzzy(targetPitch, this.profile.fuzzyPitchCentresRad));
    addGoal(flight.channels["flight.bank"]!,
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

export interface WaypointSelection {
  readonly elementWeights: Float64Array;
  readonly expectedAnomaly: number;
  readonly emergencyWeights: Float64Array;
}

function featureVector(features: readonly number[], size: number): number[] {
  const out = new Array<number>(size).fill(0.0);
  for (let index = 0; index < size; index++) {
    out[index] = features[index] ?? 0.0;
  }
  return out;
}

/** Deep-copy the mutable execution banks so one brain's online practice
 *  does not leak into another brain or the loaded checkpoint. */
export function cloneUnifiedSnapshot(
  snapshot: UnifiedNetworkSnapshot,
): UnifiedNetworkSnapshot {
  return {
    ...snapshot,
    executionWeights: snapshot.executionWeights.map((mission) =>
      mission.map((element) => element === null ? null
        : element.map((row) => [...row]))),
    executionBiases: snapshot.executionBiases.map((mission) =>
      mission.map((biases) => biases === null ? null : [...biases])),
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

  get missionNames(): readonly string[] {
    return this.snapshot.missionNames;
  }

  missionIndex(name: string): number {
    return this.snapshot.missionNames.indexOf(name);
  }

  missionWeights(missionIndex: number): Float64Array {
    const row = this.snapshot.missionWeights[missionIndex];
    const out = new Float64Array(this.snapshot.missionNames.length);
    if (row !== undefined) {
      out.set(row);
    }
    return out;
  }

  waypoint(missionIndex: number, phaseIndex: number): WaypointSelection {
    const elementCount = this.snapshot.elementNames.length;
    const normal = new Float64Array(elementCount);
    const emergency = new Float64Array(elementCount);
    const phaseRows = this.snapshot.waypointElements[missionIndex];
    const row = phaseRows?.[phaseIndex];
    if (row !== undefined) {
      normal.set(row);
    }
    const emergencyRow = this.snapshot.waypointEmergency[missionIndex];
    if (emergencyRow !== undefined) {
      emergency.set(emergencyRow);
    }
    const anomaly = this.snapshot.waypointExpectedAnomaly[missionIndex]?.[
      phaseIndex] ?? 0.0;
    return {
      elementWeights: normal,
      expectedAnomaly: Math.max(0.0, Math.min(1.0, anomaly)),
      emergencyWeights: emergency,
    };
  }

  execution(missionIndex: number, features: readonly number[],
            elementWeights: ArrayLike<number>): Float64Array {
    const output = new Float64Array(this.snapshot.outputCount);
    const input = featureVector(features, this.snapshot.featureCount);
    const missionWeights = this.snapshot.executionWeights[missionIndex];
    const missionBiases = this.snapshot.executionBiases[missionIndex];
    if (missionWeights === undefined || missionBiases === undefined) {
      return output;
    }
    for (let element = 0; element < elementWeights.length; element++) {
      const weight = elementWeights[element] ?? 0.0;
      if (Math.abs(weight) < 1e-12) {
        continue;
      }
      const weights = missionWeights[element];
      const biases = missionBiases[element];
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

  /** One online least-squares (SGD) update to a mission/element bank.
   *  Same features and target scaling as offline training. */
  learnExecution(missionIndex: number, elementId: number,
                 features: readonly number[], target: readonly number[],
                 learningRate: number = 0.02): void {
    const snap = this.snapshot;
    const missionWeights = snap.executionWeights[missionIndex] as
      | (number[][] | null)[]
      | undefined;
    const missionBiases = snap.executionBiases[missionIndex] as
      | (number[] | null)[]
      | undefined;
    const weights = missionWeights?.[elementId];
    const biases = missionBiases?.[elementId];
    if (weights === null || weights === undefined
        || biases === null || biases === undefined) {
      return;
    }
    const input = featureVector(features, snap.featureCount);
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
                    expectedAnomaly: number): number[] {
    const baseSize = this.snapshot.intuitionInputSize
      - elementWeights.length - 1;
    const out = featureVector(intuitionBase, Math.max(0, baseSize));
    for (let index = 0; index < elementWeights.length; index++) {
      out.push(elementWeights[index] ?? 0.0);
    }
    out.push(expectedAnomalyScalar(expectedAnomaly));
    return out;
  }

  intuition(missionIndex: number, intuitionBase: readonly number[],
            elementWeights: ArrayLike<number>,
            expectedAnomaly: number): number {
    const input = this.intuitionFeatures(intuitionBase, elementWeights,
      expectedAnomaly);
    const weights = this.snapshot.intuitionWeights[missionIndex]
      ?? this.snapshot.intuitionWeights[0] ?? [];
    const bias = this.snapshot.intuitionBiases[missionIndex]
      ?? this.snapshot.intuitionBiases[0] ?? 0.0;
    let sum = bias;
    const count = Math.min(input.length, weights.length);
    for (let index = 0; index < count; index++) {
      sum += (weights[index] ?? 0.0) * input[index];
    }
    return Math.max(0.0, Math.min(1.0, sum));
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
    `# missionCount=${snapshot.missionNames.length}`,
    `# elementCount=${snapshot.elementNames.length}`,
    `# featureCount=${snapshot.featureCount}`,
    `# outputCount=${snapshot.outputCount}`,
    `# intuitionInputSize=${snapshot.intuitionInputSize}`,
    `# energyInputSize=${snapshot.energyInputSize}`,
    `# energyOutputCount=${snapshot.energyOutputCount}`,
  ];
  snapshot.missionNames.forEach((name, index) => {
    lines.push(`# mission.${index}=${name}`);
  });
  snapshot.elementNames.forEach((name, index) => {
    lines.push(`# element.${index}=${name}`);
  });
  snapshot.phaseCounts.forEach((count, index) => {
    lines.push(`# phaseCount.${index}=${count}`);
  });
  lines.push("section,mission,phase,element,output,index,value");
  const row = (section: string, mission: number, phase: number,
               element: number, output: number, index: number,
               value: number): void => {
    lines.push(`${section},${mission},${phase},${element},${output},`
      + `${index},${numberText(value)}`);
  };
  snapshot.energyWeights.forEach((weightsRow, output) => {
    weightsRow.forEach((value, index) => {
      row("energy_weight", output, 0, 0, 0, index, value);
    });
  });
  snapshot.energyBiases.forEach((value, output) => {
    row("energy_bias", output, 0, 0, 0, 0, value);
  });
  snapshot.missionWeights.forEach((row, mission) => {
    row.forEach((value, index) => {
      lines.push(`mission,${mission},0,0,0,${index},${numberText(value)}`);
    });
  });
  snapshot.waypointElements.forEach((phases, mission) => {
    phases.forEach((elements, phase) => {
      elements.forEach((value, element) => {
        row("waypoint_element", mission, phase, element, 0, 0, value);
      });
    });
  });
  snapshot.waypointExpectedAnomaly.forEach((phases, mission) => {
    phases.forEach((value, phase) => {
      row("waypoint_anomaly", mission, phase, 0, 0, 0, value);
    });
  });
  snapshot.waypointEmergency.forEach((elements, mission) => {
    elements.forEach((value, element) => {
      row("waypoint_emergency", mission, 0, element, 0, 0, value);
    });
  });
  snapshot.executionWeights.forEach((missionElements, mission) => {
    missionElements.forEach((channels, element) => {
      if (channels === null) return;
      channels.forEach((weights, output) => {
        weights.forEach((value, index) => {
          row("execution_weight", mission, 0, element, output, index, value);
        });
      });
    });
  });
  snapshot.executionBiases.forEach((missionElements, mission) => {
    missionElements.forEach((biases, element) => {
      if (biases === null) return;
      biases.forEach((value, output) => {
        row("execution_bias", mission, 0, element, output, 0, value);
      });
    });
  });
  snapshot.intuitionWeights.forEach((weights, mission) => {
    weights.forEach((value, index) => {
      row("intuition_weight", mission, 0, 0, 0, index, value);
    });
  });
  snapshot.intuitionBiases.forEach((value, mission) => {
    row("intuition_bias", mission, 0, 0, 0, 0, value);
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
      if (line !== "section,mission,phase,element,output,index,value") {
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
  const missionCount = parseInteger(meta.get("missionCount") ?? "", "missionCount");
  const elementCount = parseInteger(meta.get("elementCount") ?? "", "elementCount");
  const featureCount = parseInteger(meta.get("featureCount") ?? "", "featureCount");
  const outputCount = parseInteger(meta.get("outputCount") ?? "", "outputCount");
  const intuitionInputSize = parseInteger(
    meta.get("intuitionInputSize") ?? "", "intuitionInputSize");
  const energyInputSize = parseInteger(
    meta.get("energyInputSize") ?? "0", "energyInputSize");
  const energyOutputCount = parseInteger(
    meta.get("energyOutputCount") ?? "0", "energyOutputCount");
  const missionNames = Array.from({ length: missionCount }, (_, index) =>
    meta.get(`mission.${index}`) ?? "");
  const elementNames = Array.from({ length: elementCount }, (_, index) =>
    meta.get(`element.${index}`) ?? "");
  const phaseCounts = Array.from({ length: missionCount }, (_, index) =>
    parseInteger(meta.get(`phaseCount.${index}`) ?? "0", `phaseCount.${index}`));
  const executionWeights: (number[][] | null)[][] = Array.from(
    { length: missionCount }, () => new Array(elementCount).fill(null));
  const executionBiases: (number[] | null)[][] = Array.from(
    { length: missionCount }, () => new Array(elementCount).fill(null));
  const missionWeights = Array.from({ length: missionCount }, () =>
    new Array<number>(missionCount).fill(0.0));
  const waypointElements = Array.from({ length: missionCount }, (_, mission) =>
    Array.from({ length: phaseCounts[mission] }, () =>
      new Array<number>(elementCount).fill(0.0)));
  const waypointExpectedAnomaly = Array.from({ length: missionCount }, (_, mission) =>
    new Array<number>(phaseCounts[mission]).fill(0.0));
  const waypointEmergency = Array.from({ length: missionCount }, () =>
    new Array<number>(elementCount).fill(0.0));
  const intuitionWeights = Array.from({ length: missionCount }, () =>
    new Array<number>(intuitionInputSize).fill(0.0));
  const intuitionBiases = new Array<number>(missionCount).fill(0.0);
  const energyWeights = Array.from({ length: energyOutputCount }, () =>
    new Array<number>(energyInputSize).fill(0.0));
  const energyBiases = new Array<number>(energyOutputCount).fill(0.0);
  for (const line of rows) {
    const fields = line.split(",");
    if (fields.length !== 7) {
      throw new Error("unified-network-csv: malformed row");
    }
    const section = fields[0].trim();
    const mission = parseInteger(fields[1], "mission");
    const phase = parseInteger(fields[2], "phase");
    const element = parseInteger(fields[3], "element");
    const output = parseInteger(fields[4], "output");
    const index = parseInteger(fields[5], "index");
    const value = Number(fields[6]);
    if (!Number.isFinite(value)) {
      throw new Error("unified-network-csv: non-finite value");
    }
    if (section === "energy_weight") {
      if (mission >= energyOutputCount || index >= energyInputSize) {
        throw new Error("unified-network-csv: energy weight out of bounds");
      }
      energyWeights[mission][index] = value;
    } else if (section === "energy_bias") {
      if (mission >= energyOutputCount) {
        throw new Error("unified-network-csv: energy bias out of bounds");
      }
      energyBiases[mission] = value;
    } else if (section === "mission") {
      if (mission >= missionCount || index >= missionCount) {
        throw new Error("unified-network-csv: mission row out of bounds");
      }
      missionWeights[mission][index] = value;
    } else if (section === "waypoint_element") {
      if (mission >= missionCount || phase >= phaseCounts[mission]
          || element >= elementCount) {
        throw new Error("unified-network-csv: waypoint row out of bounds");
      }
      waypointElements[mission][phase][element] = value;
    } else if (section === "waypoint_anomaly") {
      if (mission >= missionCount || phase >= phaseCounts[mission]) {
        throw new Error("unified-network-csv: anomaly row out of bounds");
      }
      waypointExpectedAnomaly[mission][phase] = value;
    } else if (section === "waypoint_emergency") {
      if (mission >= missionCount || element >= elementCount) {
        throw new Error("unified-network-csv: emergency row out of bounds");
      }
      waypointEmergency[mission][element] = value;
    } else if (section === "execution_weight") {
      if (mission >= missionCount || element >= elementCount
          || output >= outputCount || index >= featureCount) {
        throw new Error("unified-network-csv: execution row out of bounds");
      }
      if (executionWeights[mission][element] === null) {
        executionWeights[mission][element] = Array.from(
          { length: outputCount }, () =>
            new Array<number>(featureCount).fill(0.0));
      }
      executionWeights[mission][element]![output][index] = value;
    } else if (section === "execution_bias") {
      if (mission >= missionCount || element >= elementCount
          || output >= outputCount) {
        throw new Error("unified-network-csv: execution bias out of bounds");
      }
      if (executionBiases[mission][element] === null) {
        executionBiases[mission][element] = new Array<number>(outputCount)
          .fill(0.0);
      }
      executionBiases[mission][element]![output] = value;
    } else if (section === "intuition_weight") {
      if (mission >= missionCount || index >= intuitionInputSize) {
        throw new Error("unified-network-csv: intuition row out of bounds");
      }
      intuitionWeights[mission][index] = value;
    } else if (section === "intuition_bias") {
      if (mission >= missionCount) {
        throw new Error("unified-network-csv: intuition bias out of bounds");
      }
      intuitionBiases[mission] = value;
    } else {
      throw new Error(`unified-network-csv: unknown section ${section}`);
    }
  }
  return {
    version: UNIFIED_NETWORK_VERSION,
    missionNames,
    elementNames,
    phaseCounts,
    featureCount,
    outputCount,
    intuitionInputSize,
    energyInputSize,
    energyOutputCount,
    energyWeights,
    energyBiases,
    executionWeights,
    executionBiases,
    missionWeights,
    waypointElements,
    waypointExpectedAnomaly,
    waypointEmergency,
    intuitionWeights,
    intuitionBiases,
  };
}
