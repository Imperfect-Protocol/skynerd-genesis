/**
 * ManoeuvreTensor: deterministic plan output.
 *
 * The tensor is a matrix with one row per manoeuvre (skill) and one
 * selector column plus N parameter-class columns:
 *
 *   [ selection(0), P[0][0] ... P[0][N-1] ]
 *   [ selection(1), P[1][0] ... P[1][N-1] ]
 *   ...
 *
 * N is the maximum parameter-class width of any manoeuvre in the
 * SkillsTensor. Each manoeuvre owns its own parameter kinds; a row only
 * populates the class blocks for its own kinds and leaves the rest zero.
 * Parameter values are fuzzy class vectors (for example a heading delta
 * uses the same number of cyclic classes as NavigationTensor HEAD).
 */
import { type AircraftProfile } from "../config/profile.js";
import { reluFuzzy, reluFuzzyCyclic } from "./fuzzy.js";

export type ManoeuvreParameterKind =
  | "heading_delta"
  | "waypoint_bearing"
  | "altitude_target"
  | "bank_target"
  | "speed_target"
  | "throttle_target"
  | "vs_target"
  | "pitch_target";

export type ManoeuvreParameterValues =
  Readonly<Record<string, number | null | undefined>>;

export interface ManoeuvreParameterBlock {
  readonly kind: ManoeuvreParameterKind;
  readonly start: number;
  readonly width: number;
  readonly encode: (value: number) => Float64Array;
}

export interface ManoeuvreParameterEncoding {
  readonly channels: Readonly<Record<string, Float64Array>>;
  readonly vector: number[];
  readonly blocks: readonly ManoeuvreParameterBlock[];
}

const DEG = Math.PI / 180.0;

/** Parameter kinds owned by each manoeuvre/skill name. */
export function parameterKindsForManoeuvre(
  manoeuvreName: string,
): readonly ManoeuvreParameterKind[] {
  if (manoeuvreName.includes("turn")) {
    return ["heading_delta", "bank_target", "speed_target", "throttle_target"];
  }
  if (manoeuvreName.includes("climb") || manoeuvreName.includes("descend")) {
    return ["altitude_target", "speed_target", "throttle_target", "vs_target"];
  }
  if (manoeuvreName === "takeoff") {
    return ["altitude_target", "speed_target", "pitch_target", "throttle_target"];
  }
  if (manoeuvreName.includes("stall") || manoeuvreName.includes("spin")) {
    return ["altitude_target", "speed_target", "pitch_target", "vs_target"];
  }
  if (manoeuvreName === "level_cruise") {
    return ["altitude_target", "speed_target", "throttle_target"];
  }
  return ["altitude_target", "heading_delta", "speed_target", "throttle_target"];
}

function widthOfKind(profile: AircraftProfile,
                     kind: ManoeuvreParameterKind): number {
  switch (kind) {
    case "heading_delta":
    case "waypoint_bearing":
      return profile.fuzzyHeadingSectors;
    case "altitude_target":
      return profile.fuzzyAltitudeCentresFt.length;
    case "bank_target":
      return profile.fuzzyBankCentresRad.length;
    case "speed_target":
      return profile.fuzzySpeedCentresMps.length;
    case "throttle_target":
      return profile.fuzzyThrottleCentres.length;
    case "vs_target":
      return profile.fuzzyVerticalSpeedCentresMps.length;
    case "pitch_target":
      return profile.fuzzyPitchCentresRad.length;
  }
}

function encodeKind(profile: AircraftProfile, kind: ManoeuvreParameterKind,
                    value: number): Float64Array {
  switch (kind) {
    case "heading_delta":
      // Absolute heading change, classified with the same cyclic class
      // count as NavigationTensor's HEAD channel (24 sectors by default).
      return reluFuzzyCyclic(Math.abs(value), profile.fuzzyHeadingSectors);
    case "waypoint_bearing":
      return reluFuzzyCyclic(value, profile.fuzzyHeadingSectors);
    case "altitude_target":
      return reluFuzzy(value, profile.fuzzyAltitudeCentresFt);
    case "bank_target":
      return reluFuzzy(value, profile.fuzzyBankCentresRad);
    case "speed_target":
      return reluFuzzy(value, profile.fuzzySpeedCentresMps);
    case "throttle_target":
      return reluFuzzy(value, profile.fuzzyThrottleCentres);
    case "vs_target":
      return reluFuzzy(value, profile.fuzzyVerticalSpeedCentresMps);
    case "pitch_target":
      return reluFuzzy(value, profile.fuzzyPitchCentresRad);
  }
}

/** Default parameter values for a manoeuvre's own parameter kinds. These
 *  are deterministic plan defaults, not learned weights. */
export function defaultManoeuvreParameters(
  manoeuvreName: string,
  _profile?: AircraftProfile,
): Record<string, number> {
  const steep = manoeuvreName.includes("steep");
  const turn = manoeuvreName.includes("turn");
  const climbing = manoeuvreName.includes("climb");
  const descending = manoeuvreName.includes("descend");
  const recovery = manoeuvreName.includes("stall")
    || manoeuvreName.includes("spin");
  const headingDeltaMatch = /_(\d+)$/.exec(manoeuvreName);
  const headingDeltaDeg = headingDeltaMatch === null
    ? 180 : Number(headingDeltaMatch[1]);
  const values: Record<string, number> = {
    heading_delta: turn ? headingDeltaDeg * DEG : 0,
    waypoint_bearing: 0,
    altitude_target: manoeuvreName === "takeoff" ? 1000
      : manoeuvreName === "level_cruise" ? 1000
      : manoeuvreName === "climb_to_5000" ? 5000
      : manoeuvreName === "descend_to_1000" ? 1000
      : 3000,
    bank_target: turn ? (steep ? 60 * DEG : 25 * DEG) : 0,
    speed_target: steep ? 48 : climbing ? 36 : recovery ? 30 : 38,
    throttle_target: climbing || manoeuvreName === "takeoff" ? 1.0
      : descending ? 0.15 : 0.8,
    vs_target: descending ? (steep ? -6 : -4) : climbing ? 4 : 0,
    pitch_target: manoeuvreName === "takeoff" || climbing ? 15 * DEG
      : recovery ? 0 : 0,
  };
  return values;
}

/** Deterministic fuzzy parameter encoder for the ManoeuvreTensor. */
export class ManoeuvreParameterSpace {
  readonly width: number;

  constructor(readonly profile: AircraftProfile,
              manoeuvreNames: readonly string[] = []) {
    const names = manoeuvreNames.length > 0 ? manoeuvreNames
      : ["takeoff", "turn_left_180", "climb_to_5000", "comprehensive"];
    let max = 0;
    for (const name of names) {
      max = Math.max(max, this.widthForManoeuvre(name));
    }
    // The turn layout is the widest known layout (heading + bank + speed
    // + throttle); include it even when the caller passes a subset.
    max = Math.max(max, this.widthForManoeuvre("turn_left_180"));
    this.width = max;
  }

  blocksForManoeuvre(manoeuvreName: string): ManoeuvreParameterBlock[] {
    const blocks: ManoeuvreParameterBlock[] = [];
    let start = 0;
    for (const kind of parameterKindsForManoeuvre(manoeuvreName)) {
      const width = widthOfKind(this.profile, kind);
      const encode = (value: number): Float64Array =>
        encodeKind(this.profile, kind, value);
      blocks.push({ kind, start, width, encode });
      start += width;
    }
    return blocks;
  }

  widthForManoeuvre(manoeuvreName: string): number {
    let width = 0;
    for (const kind of parameterKindsForManoeuvre(manoeuvreName)) {
      width += widthOfKind(this.profile, kind);
    }
    return width;
  }

  encode(manoeuvreName: string,
         values: ManoeuvreParameterValues = {}): ManoeuvreParameterEncoding {
    const defaults = defaultManoeuvreParameters(manoeuvreName, this.profile);
    const vector = new Array<number>(this.width).fill(0.0);
    const channels: Record<string, Float64Array> = {};
    const blocks = this.blocksForManoeuvre(manoeuvreName);
    for (const block of blocks) {
      const raw = values[block.kind];
      const value = raw === null ? null
        : raw === undefined ? defaults[block.kind] ?? 0 : raw;
      const encoded = value === null
        ? new Float64Array(block.width) : block.encode(value);
      channels[`manoeuvre.${block.kind}`] = encoded;
      for (let index = 0; index < block.width; index++) {
        vector[block.start + index] = encoded[index] ?? 0.0;
      }
    }
    return { channels, vector, blocks };
  }
}

export interface ManoeuvreTensorEncoding {
  /** One-hot selector over manoeuvre/skill rows. */
  readonly selection: Float64Array;
  /** M rows, each [selector, ...N parameter classes]. */
  readonly rows: readonly (readonly number[])[];
  /** Flat row-major M x (1 + N) tensor values. */
  readonly vector: number[];
  readonly selected: number;
  /** Parameter-class row for the selected manoeuvre, length N. */
  readonly parameterVector: readonly number[];
  readonly parameters: Readonly<Record<string, Float64Array>>;
  readonly parameterValues: Readonly<Record<string, number>>;
}

export class ManoeuvreTensor {
  readonly parameterSpace: ManoeuvreParameterSpace;
  readonly rows: number;
  readonly columns: number;

  constructor(readonly profile: AircraftProfile,
              readonly manoeuvreNames: readonly string[]) {
    this.parameterSpace = new ManoeuvreParameterSpace(profile, manoeuvreNames);
    this.rows = manoeuvreNames.length;
    this.columns = 1 + this.parameterSpace.width;
  }

  encode(selectionIndex: number,
         values: ManoeuvreParameterValues = {}): ManoeuvreTensorEncoding {
    const selected = Math.max(0, Math.min(this.rows - 1, selectionIndex));
    const manoeuvreName = this.manoeuvreNames[selected] ?? "";
    const encoded = this.parameterSpace.encode(manoeuvreName, values);
    const selection = new Float64Array(this.rows);
    if (this.rows > 0) selection[selected] = 1.0;
    const rows: number[][] = Array.from({ length: this.rows }, () =>
      new Array<number>(this.columns).fill(0.0));
    if (this.rows > 0) {
      const row = rows[selected]!;
      row[0] = 1.0;
      for (let index = 0; index < encoded.vector.length; index++) {
        row[1 + index] = encoded.vector[index] ?? 0.0;
      }
    }
    const vector: number[] = [];
    for (const row of rows) {
      for (const value of row) vector.push(value);
    }
    return {
      selection,
      rows,
      vector,
      selected,
      parameterVector: encoded.vector,
      parameters: encoded.channels,
      parameterValues: {
        ...defaultManoeuvreParameters(manoeuvreName, this.profile),
        ...Object.fromEntries(Object.entries(values).filter(
          (entry): entry is [string, number] => typeof entry[1] === "number")),
      },
    };
  }
}

/** One row per trained manoeuvre/skill: 19 classroom lessons excluding
 *  the comprehensive mission plan, plus the synthetic spin-left mission.
 *  Comprehensive and Drone Attack are deterministic plans, not trained
 *  skills, so they do not occupy ManoeuvreTensor rows. */
export const MANOEUVRE_TENSOR_ROWS = 20;
