/** Canonical list of tensors shown in the boot dialog and live AI table. */
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import {
  INTEROCEPTIVE_CHANNELS, interoceptiveInputFeatures,
} from "../brain/tensors/fuzzy.js";
import {
  MANOEUVRE_TENSOR_ROWS, ManoeuvreParameterSpace,
} from "../brain/tensors/manoeuvre.js";

const P = DEFAULT_PROFILE;
const manoeuvreParameterWidth = new ManoeuvreParameterSpace(P).width;
const manoeuvreColumns = 1 + manoeuvreParameterWidth;
const interoceptiveInputSize =
  interoceptiveInputFeatures(P, 0, 0, 0, 0, 0).length;
const inertialSize = P.fuzzySpeedCentresMps.length
  + P.fuzzyVerticalSpeedCentresMps.length
  + P.fuzzyPitchCentresRad.length + P.fuzzyBankCentresRad.length
  + P.fuzzyTurnCentresStdRate.length;
const navigationSize = P.fuzzyAltitudeCentresFt.length + P.fuzzyHeadingSectors;
const controlsSize = P.fuzzyControlSurfaceCentres.length * 3
  + P.fuzzyThrottleCentres.length;
const interoceptiveSize = INTEROCEPTIVE_CHANNELS.length;
const currentSize = inertialSize + navigationSize + interoceptiveSize + controlsSize;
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
const intuitionInputSize = inertialSize + navigationSize + interoceptiveSize
  + controlsSize + inertialSize + navigationSize + interoceptiveSize
  + controlsSize + 21 + 1 + manoeuvreParameterWidth;

export interface UnifiedTensorSpec {
  readonly id: string;
  readonly role: string;
  readonly rank: number;
  readonly dims: string;
  /** All input axes dimensions, before the arrow. */
  readonly inputDims: string;
  /** All output axes dimensions, after the arrow. */
  readonly outputDims: string;
  readonly inputs: string;
  readonly outputs: string;
  readonly description: string;
}

export const UNIFIED_TENSOR_SPECS: readonly UnifiedTensorSpec[] = [
  { id: "InertialTensor", role: "input", rank: 1,
    dims: `${inertialSize}\u00d71`,
    inputDims: "5\u00d71", outputDims: `${inertialSize}\u00d71`,
    inputs: "airspeed, vertical speed, pitch, bank, turn coordinator",
    outputs: "ReLU fuzzy classes: ASI, VSI, PITCH, BANK, TURNCOORDINATOR",
    description: "Deterministic fuzzy perception encoder that turns the five inertial flight-instrument readings into sparse ReLU class vectors for ASI, VSI, pitch, bank and turn coordinator." },
  { id: "NavigationTensor", role: "input", rank: 1,
    dims: `${navigationSize}\u00d71`,
    inputDims: "2\u00d71", outputDims: `${navigationSize}\u00d71`,
    inputs: "altitude, heading",
    outputs: "ReLU fuzzy classes: ALT, HEAD",
    description: "Deterministic fuzzy encoding of altitude and absolute heading; PlanExecutor monitors it for waypoint/heading triggers and Intuition uses it to distinguish airborne flight from the runway." },
  { id: "InteroceptiveTensor", role: "input", rank: 1,
    dims: `${interoceptiveSize}\u00d71`,
    inputDims: `${interoceptiveInputSize}\u00d71`,
    outputDims: `${interoceptiveSize}\u00d71`,
    inputs: "ASI, VSI, BANK, TURNCOORD rate + slip/skid ball fuzzy classes; learned weights",
    outputs: "CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT",
    description: "Learned five-class interoceptive state tensor. Its trained linear map recognizes climb, descent, stall, spin-left and spin-right from fuzzy ASI, VSI, bank, turn-coordinator and slip/skid inputs." },
  { id: "ControlsTensor", role: "input", rank: 1,
    dims: `${controlsSize}\u00d71`,
    inputDims: "4\u00d71", outputDims: `${controlsSize}\u00d71`,
    inputs: "aileron, elevator, rudder, throttle positions",
    outputs: "ReLU fuzzy classes: STEER X, STEER Y, RUDDER, THROTTLE",
    description: "Deterministic fuzzy encoding of the measured actuator positions: aileron, elevator, rudder and throttle." },
  { id: "TemporalTensor", role: "temporal", rank: 1,
    dims: `${deltaSize}\u00d71`,
    inputDims: `${currentSize}\u00d71`, outputDims: `${deltaSize}\u00d71`,
    inputs: "current fuzzy classes from Inertial/Navigation/Interoceptive/Controls, previous-frame classes, goal targets/errors, flight context",
    outputs: "temporal class deltas, goal class deltas, context fuzzy classes",
    description: "Derived 480-feature vector built by FuzzyFeatureBuilder.encode(): 142 current perception classes, 142 temporal deltas, 87 goal deltas, and 109 context features (rates, errors, integral and latches). It has no weights of its own." },
  { id: "ManoeuvreTensor", role: "manoeuvre", rank: 2,
    dims: `${MANOEUVRE_TENSOR_ROWS}\u00d7${manoeuvreColumns}`,
    inputDims: `${navigationSize}\u00d71`,
    outputDims: `${MANOEUVRE_TENSOR_ROWS}\u00d7${manoeuvreColumns}`,
    inputs: "deterministic PlanExecutor monitoring NavigationTensor; one-hot selection + fuzzy parameter classes (heading delta, altitude, bank, speed, throttle...)",
    outputs: "one-hot manoeuvre selector column + N max parameter classes (P[i][j])",
    description: "Deterministic plan output: one-hot selection of the active manoeuvre/skill plus that manoeuvre's fuzzy parameter classes (heading delta or absolute waypoint bearing, bank, speed, throttle, vertical speed, expected interoceptive hazard)." },
  { id: "IntuitionTensor", role: "intuition", rank: 2,
    dims: `${MANOEUVRE_TENSOR_ROWS}\u00d7${intuitionInputSize}`,
    inputDims: `${intuitionInputSize}\u00d71`, outputDims: "1\u00d71",
    inputs: "Inertial/Navigation/Interoceptive/Controls current classes + temporal deltas, Skills element weights, expected anomaly, ManoeuvreTensor parameters including expected interoceptive classes",
    outputs: "urgency gate 0..1 for switching to emergency recovery + parameters routed to Executive",
    description: "Learned circuit-breaker gate. Expected anomaly only suppresses incipient hazards; once stall, spin-left or spin-right is developed, urgency overrides to 1. Urgency blends emergency skills and routes Manoeuvre parameters to Executive; it can also trigger PlanExecutor replanning." },
  { id: "SkillsTensor", role: "skills", rank: 2,
    dims: `${MANOEUVRE_TENSOR_ROWS}\u00d721`,
    inputDims: `${MANOEUVRE_TENSOR_ROWS}\u00d71`, outputDims: "21\u00d71",
    inputs: "manoeuvre selection + phase index (checkpoint lookup)",
    outputs: "normal element weights, expected-anomaly weight, emergency element weights",
    description: "Per-manoeuvre/phase lookup of the active normal element (task) weights, expected-anomaly flag, and emergency element weights selected by Intuition." },
  { id: "ExecutiveTensor", role: "executive", rank: 2,
    dims: `4\u00d7${deltaSize + manoeuvreParameterWidth}`,
    inputDims: `${deltaSize + manoeuvreParameterWidth}\u00d71`, outputDims: "4\u00d71",
    inputs: "TemporalTensor features + selected ManoeuvreTensor parameter classes, blended Skills element weights (manoeuvre selects executive bank)",
    outputs: "control demands X (roll), Y (pitch), R (rudder), T (throttle)",
    description: "Learned executive controller: per-manoeuvre/element linear banks map Temporal features (480) plus Manoeuvre parameters (66) to four normalized control demands X/Y/R/T." },
];

export const UNIFIED_TENSOR_IDS: readonly string[] =
  UNIFIED_TENSOR_SPECS.map((spec) => spec.id);

/** Tensor-to-tensor synapses for the boot brain view. */
export const UNIFIED_TENSOR_SYNAPSES: readonly (readonly [string, string])[] = [
  ["InertialTensor", "TemporalTensor"],
  ["NavigationTensor", "TemporalTensor"],
  ["InteroceptiveTensor", "TemporalTensor"],
  ["ControlsTensor", "TemporalTensor"],
  ["NavigationTensor", "ManoeuvreTensor"],
  ["TemporalTensor", "IntuitionTensor"],
  ["ManoeuvreTensor", "IntuitionTensor"],
  ["IntuitionTensor", "SkillsTensor"],
  ["IntuitionTensor", "ExecutiveTensor"],
  ["TemporalTensor", "ExecutiveTensor"],
  ["SkillsTensor", "ExecutiveTensor"],
];
