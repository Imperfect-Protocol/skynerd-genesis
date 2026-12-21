/** Canonical list of tensors shown in the boot dialog and live AI table. */
import { DEFAULT_PROFILE } from "../brain/config/profile.js";

const P = DEFAULT_PROFILE;
const flightSize = P.fuzzySpeedCentresMps.length
  + P.fuzzyVerticalSpeedCentresMps.length + P.fuzzyHeadingSectors
  + P.fuzzyPitchCentresRad.length + P.fuzzyBankCentresRad.length
  + P.fuzzyTurnCentresStdRate.length;
const locationSize = P.fuzzyAltitudeCentresFt.length + P.fuzzyHeadingSectors;
const controlsSize = P.fuzzyControlSurfaceCentres.length * 3
  + P.fuzzyThrottleCentres.length;
const currentSize = flightSize + locationSize + 3 + controlsSize;
const goalSize = P.fuzzySpeedCentresMps.length
  + P.fuzzyVerticalSpeedCentresMps.length + P.fuzzyHeadingSectors
  + P.fuzzyPitchCentresRad.length + P.fuzzyBankCentresRad.length
  + P.fuzzyThrottleCentres.length;
const contextSize = P.fuzzyRateCentresRadS.length * 3
  + P.fuzzyErrorCentresRad.length * 6
  + P.fuzzySpeedErrorCentresMps.length
  + P.fuzzyVsErrorCentresMps.length
  + P.fuzzyIntegralCentres.length + 1;
const deltaSize = currentSize + currentSize + goalSize + contextSize;
const intuitionInputSize = flightSize + 3 + controlsSize
  + flightSize + 3 + controlsSize + 21 + 1;

export interface UnifiedTensorSpec {
  readonly id: string;
  readonly role: string;
  readonly rank: number;
  readonly dims: string;
  readonly inputs: string;
  readonly outputs: string;
}

export const UNIFIED_TENSOR_SPECS: readonly UnifiedTensorSpec[] = [
  { id: "FlightTensor", role: "input", rank: 1,
    dims: `${flightSize}\u00d71`,
    inputs: "airspeed, vertical speed, heading, pitch, bank, turn coordinator",
    outputs: "ReLU fuzzy classes: ASI, VSI, HEAD, PITCH, BANK, TURNCOORDINATOR" },
  { id: "LocationTensor", role: "input", rank: 1,
    dims: `${locationSize}\u00d71`,
    inputs: "altitude, heading",
    outputs: "ReLU fuzzy classes: ALT, HEAD" },
  { id: "EnergyTensor", role: "input", rank: 1, dims: "3\u00d71",
    inputs: "angle of attack, vertical speed",
    outputs: "ReLU fuzzy classes: STALL, CLIMB, DESCEND" },
  { id: "ControlsTensor", role: "input", rank: 1,
    dims: `${controlsSize}\u00d71`,
    inputs: "aileron, elevator, rudder, throttle positions",
    outputs: "ReLU fuzzy classes: STEER X, STEER Y, RUDDER, THROTTLE" },
  { id: "DeltaTensor", role: "delta", rank: 1,
    dims: `${deltaSize}\u00d71`,
    inputs: "current fuzzy classes from Flight/Location/Energy/Controls, previous-frame classes, goal targets/errors, flight context",
    outputs: "temporal class deltas, goal class deltas, context fuzzy classes" },
  { id: "MissionTensor", role: "mission", rank: 1, dims: "21\u00d71",
    inputs: "mission selection (lesson/mission index)",
    outputs: "mission one-hot selector (21 classes)" },
  { id: "IntuitionTensor", role: "intuition", rank: 2,
    dims: `21\u00d7${intuitionInputSize}`,
    inputs: "Flight/Energy/Controls current classes + temporal deltas, Waypoint element weights, expected anomaly (mission selects weights)",
    outputs: "urgency gate 0..1 for switching to emergency recovery" },
  { id: "WaypointTensor", role: "waypoint", rank: 2, dims: "21\u00d721",
    inputs: "mission selection + phase index (checkpoint lookup)",
    outputs: "normal element weights, expected-anomaly weight, emergency element weights" },
  { id: "ExecutionTensor", role: "execution", rank: 2,
    dims: `4\u00d7${deltaSize}`,
    inputs: "DeltaTensor features, blended Waypoint element weights (mission selects execution bank)",
    outputs: "control demands X (roll), Y (pitch), R (rudder), T (throttle)" },
];

export const UNIFIED_TENSOR_IDS: readonly string[] =
  UNIFIED_TENSOR_SPECS.map((spec) => spec.id);

/** Tensor-to-tensor synapses for the boot brain view. */
export const UNIFIED_TENSOR_SYNAPSES: readonly (readonly [string, string])[] = [
  ["FlightTensor", "DeltaTensor"],
  ["LocationTensor", "DeltaTensor"],
  ["EnergyTensor", "DeltaTensor"],
  ["ControlsTensor", "DeltaTensor"],
  ["DeltaTensor", "IntuitionTensor"],
  ["MissionTensor", "IntuitionTensor"],
  ["IntuitionTensor", "WaypointTensor"],
  ["DeltaTensor", "ExecutionTensor"],
  ["WaypointTensor", "ExecutionTensor"],
];
