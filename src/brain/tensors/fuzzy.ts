/**
 * ReLU fuzzy input tensors for the unified mission network.
 *
 * Every physical reading is turned into a sparse fuzzy class vector by
 * piecewise-linear ReLU interpolation between neighbouring class
 * centres. No exact physical value enters the network: only class
 * activations and class-wise deltas do.
 */
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AircraftProfile } from "../config/profile.js";

/** ReLU ramp helper: max(0, value). */
export function relu(value: number): number {
  return value > 0.0 ? value : 0.0;
}

/**
 * Fuzzy classification with ReLU bases. Between adjacent centres the
 * two classes are linear complements; outside the range the edge class
 * is 1. The result sums to 1 for a valid reading.
 */
export function reluFuzzy(value: number, centres: readonly number[]):
  Float64Array {
  const out = new Float64Array(centres.length);
  if (!Number.isFinite(value) || centres.length === 0) {
    return out;
  }
  if (centres.length === 1) {
    out[0] = 1.0;
    return out;
  }
  if (value <= centres[0]) {
    out[0] = 1.0;
    return out;
  }
  const last = centres.length - 1;
  if (value >= centres[last]) {
    out[last] = 1.0;
    return out;
  }
  for (let index = 0; index < last; index++) {
    const low = centres[index];
    const high = centres[index + 1];
    if (value <= high) {
      const span = high - low;
      const t = span > 0 ? (value - low) / span : 0.0;
      out[index] = relu(1.0 - t);
      out[index + 1] = relu(t);
      return out;
    }
  }
  out[last] = 1.0;
  return out;
}

/** Cyclic ReLU fuzzy classification over `count` equal sectors. */
export function reluFuzzyCyclic(angleRad: number, count: number):
  Float64Array {
  const out = new Float64Array(count);
  if (!Number.isFinite(angleRad) || count <= 0) {
    return out;
  }
  if (count === 1) {
    out[0] = 1.0;
    return out;
  }
  const twoPi = Math.PI * 2.0;
  let angle = angleRad % twoPi;
  if (angle < 0.0) {
    angle += twoPi;
  }
  const width = twoPi / count;
  const position = angle / width;
  const lower = Math.floor(position) % count;
  const fraction = position - Math.floor(position);
  out[lower] = relu(1.0 - fraction);
  out[(lower + 1) % count] = relu(fraction);
  return out;
}

function frameValue(frame: SensorFrame, name: string): number | null {
  const reading = frame.get(name);
  return reading !== undefined && reading.valid
    && Number.isFinite(reading.value) ? reading.value : null;
}

export interface FuzzyTensorEncoding {
  readonly channels: Readonly<Record<string, Float64Array>>;
  readonly vector: number[];
}

export const FLIGHT_CHANNELS = [
  "flight.asi", "flight.vsi", "flight.head", "flight.pitch",
  "flight.bank", "flight.turn",
] as const;
export const LOCATION_CHANNELS = ["location.alt", "location.head"] as const;
export const ENERGY_CHANNELS = [
  "energy.climb", "energy.descend", "energy.stall",
  "energy.spin_left", "energy.spin_right",
] as const;
export const CONTROL_CHANNELS = [
  "controls.steer_x", "controls.steer_y", "controls.rudder",
  "controls.throttle",
] as const;

export const CONTROL_FUZZY_CENTRES = {
  steer_x: [-0.35, -0.175, 0.0, 0.175, 0.35],
  steer_y: [-0.35, -0.175, 0.0, 0.175, 0.35],
  rudder: [-0.35, -0.175, 0.0, 0.175, 0.35],
  throttle: [0.0, 0.25, 0.5, 0.75, 1.0],
} as const;

export const HEADING_FUZZY_SECTORS = 24;

/** FlightTensor: ASI, VSI, HEAD, PITCH, BANK, TURN COORDINATOR. */
export class FuzzyFlightTensor {
  constructor(readonly profile: AircraftProfile) {}

  encode(frame: SensorFrame): FuzzyTensorEncoding {
    const asi = frameValue(frame, "airspeed");
    const vsi = frameValue(frame, "vertical_speed");
    const head = frameValue(frame, "heading");
    const pitch = frameValue(frame, "pitch");
    const bank = frameValue(frame, "bank");
    const turn = frameValue(frame, "turn_coordinator");
    const channels: Record<string, Float64Array> = {
      "flight.asi": asi === null
        ? new Float64Array(this.profile.fuzzySpeedCentresMps.length)
        : reluFuzzy(asi, this.profile.fuzzySpeedCentresMps),
      "flight.vsi": vsi === null
        ? new Float64Array(this.profile.fuzzyVerticalSpeedCentresMps.length)
        : reluFuzzy(vsi, this.profile.fuzzyVerticalSpeedCentresMps),
      "flight.head": head === null
        ? new Float64Array(this.profile.fuzzyHeadingSectors)
        : reluFuzzyCyclic(head, this.profile.fuzzyHeadingSectors),
      "flight.pitch": pitch === null
        ? new Float64Array(this.profile.fuzzyPitchCentresRad.length)
        : reluFuzzy(pitch, this.profile.fuzzyPitchCentresRad),
      "flight.bank": bank === null
        ? new Float64Array(this.profile.fuzzyBankCentresRad.length)
        : reluFuzzy(bank, this.profile.fuzzyBankCentresRad),
      // Turn coordinator sensor is normalised to +/-3 standard rates.
      "flight.turn": turn === null
        ? new Float64Array(this.profile.fuzzyTurnCentresStdRate.length)
        : reluFuzzy(turn * 3.0, this.profile.fuzzyTurnCentresStdRate),
    };
    const vector = FLIGHT_VECTOR(channels);
    return { channels, vector };
  }
}

function FLIGHT_VECTOR(channels: Record<string, Float64Array>): number[] {
  const vector: number[] = [];
  for (const id of FLIGHT_CHANNELS) {
    for (const value of channels[id]) {
      vector.push(value);
    }
  }
  return vector;
}

/** LocationTensor: ALT, HEAD absolute fuzzy classes. */
export class FuzzyLocationTensor {
  constructor(readonly profile: AircraftProfile) {}

  encode(frame: SensorFrame): FuzzyTensorEncoding {
    const alt = frameValue(frame, "altitude");
    const head = frameValue(frame, "heading");
    const channels: Record<string, Float64Array> = {
      "location.alt": alt === null
        ? new Float64Array(this.profile.fuzzyAltitudeCentresFt.length)
        : reluFuzzy(alt * 3.28084, this.profile.fuzzyAltitudeCentresFt),
      "location.head": head === null
        ? new Float64Array(this.profile.fuzzyHeadingSectors)
        : reluFuzzyCyclic(head, this.profile.fuzzyHeadingSectors),
    };
    const vector: number[] = [];
    for (const id of LOCATION_CHANNELS) {
      for (const value of channels[id]) {
        vector.push(value);
      }
    }
    return { channels, vector };
  }
}

/** Learned EnergyTensor weights (stored in the unified network CSV). */
export interface EnergyTensorWeights {
  readonly inputSize: number;
  readonly outputCount: number;
  readonly weights: readonly (readonly number[])[];
  readonly biases: readonly number[];
}

/** Fuzzy input basis for the learned EnergyTensor: ASI, BANK, VSI, TURNCOORD
 *  classes plus ASI x BANK, ASI x TURN, and BANK x TURN interactions. */
export function energyInputFeatures(
  profile: AircraftProfile,
  asi: number | null,
  vsi: number | null,
  bank: number | null,
  turnCoord: number | null,
  slipSkid: number | null,
): number[] {
  const zeros = (length: number): number[] =>
    new Array<number>(length).fill(0.0);
  const speed = asi === null
    ? zeros(profile.fuzzySpeedCentresMps.length)
    : Array.from(reluFuzzy(asi, profile.fuzzySpeedCentresMps));
  const vertical = vsi === null
    ? zeros(profile.fuzzyVerticalSpeedCentresMps.length)
    : Array.from(reluFuzzy(vsi, profile.fuzzyVerticalSpeedCentresMps));
  const bankClasses = bank === null
    ? zeros(profile.fuzzyBankCentresRad.length)
    : Array.from(reluFuzzy(bank, profile.fuzzyBankCentresRad));
  const turn = turnCoord === null
    ? zeros(profile.fuzzyTurnCentresStdRate.length)
    : Array.from(reluFuzzy(turnCoord * 3.0,
      profile.fuzzyTurnCentresStdRate));
  const slip = slipSkid === null
    ? zeros(profile.sideslipCentresRad.length)
    : Array.from(reluFuzzy(slipSkid, profile.sideslipCentresRad));
  const out = [
    ...speed, ...vertical, ...bankClasses, ...turn, ...slip,
    vsi === null ? 0.0 : Math.tanh(vsi / profile.fuzzyVerticalSignScaleMps),
    vsi === null ? 0.0 : Math.tanh(-vsi / profile.fuzzyVerticalSignScaleMps),
  ];
  for (const s of speed) {
    for (const b of bankClasses) out.push(s * b);
  }
  for (const s of speed) {
    for (const t of turn) out.push(s * t);
  }
  for (const b of bankClasses) {
    for (const t of turn) out.push(b * t);
  }
  for (const s of speed) {
    for (const slipClass of slip) out.push(s * slipClass);
  }
  for (const t of turn) {
    for (const slipClass of slip) out.push(t * slipClass);
  }
  return out;
}

/** EnergyTensor: CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT classes learned
 *  from trained weights. Inputs are fuzzy classes of ASI, VSI, BANK, TURNCOORD
 *  and their interactions. No thresholds are hard-coded here. */
export class FuzzyEnergyTensor {
  constructor(readonly profile: AircraftProfile,
              readonly weights: EnergyTensorWeights | null = null) {}

  encode(frame: SensorFrame): FuzzyTensorEncoding {
    const features = energyInputFeatures(
      this.profile,
      frameValue(frame, "airspeed"),
      frameValue(frame, "vertical_speed"),
      frameValue(frame, "bank"),
      frameValue(frame, "turn_coordinator"),
      frameValue(frame, "sideslip"),
    );
    const values = new Float64Array(ENERGY_CHANNELS.length);
    if (this.weights !== null) {
      for (let output = 0; output < values.length; output++) {
        const row = this.weights.weights[output];
        if (row === undefined) continue;
        let sum = this.weights.biases[output] ?? 0.0;
        const count = Math.min(features.length, row.length);
        for (let index = 0; index < count; index++) {
          sum += (row[index] ?? 0.0) * features[index]!;
        }
        values[output] = Math.max(0.0, Math.min(1.0, sum));
      }
    }
    const channels: Record<string, Float64Array> = {};
    for (let index = 0; index < ENERGY_CHANNELS.length; index++) {
      channels[ENERGY_CHANNELS[index]] = Float64Array.of(values[index]!);
    }
    return { channels, vector: Array.from(values) };
  }
}

/** ControlsTensor: STEER X/Y, RUDDER, THROTTLE fuzzy classes. */
export class FuzzyControlsTensor {
  constructor(readonly profile: AircraftProfile) {}

  encode(frame: SensorFrame): FuzzyTensorEncoding {
    const steerX = frameValue(frame, "aileron_position") ?? 0.0;
    const steerY = frameValue(frame, "elevator_position") ?? 0.0;
    const rudder = frameValue(frame, "rudder_position") ?? 0.0;
    const throttle = frameValue(frame, "throttle_position") ?? 0.0;
    const channels: Record<string, Float64Array> = {
      "controls.steer_x": reluFuzzy(steerX, this.profile.fuzzyControlSurfaceCentres),
      "controls.steer_y": reluFuzzy(steerY, this.profile.fuzzyControlSurfaceCentres),
      "controls.rudder": reluFuzzy(rudder, this.profile.fuzzyControlSurfaceCentres),
      "controls.throttle": reluFuzzy(throttle,
        this.profile.fuzzyThrottleCentres),
    };
    const vector: number[] = [];
    for (const id of CONTROL_CHANNELS) {
      for (const value of channels[id]) {
        vector.push(value);
      }
    }
    return { channels, vector };
  }
}

/** Exact names requested for the unified input tensor set. */
export {
  FuzzyFlightTensor as FlightTensor,
  FuzzyLocationTensor as LocationTensor,
  FuzzyEnergyTensor as EnergyTensor,
  FuzzyControlsTensor as ControlsTensor,
};
