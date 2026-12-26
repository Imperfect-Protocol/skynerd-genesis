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
  /** Output rank = number of output axes. */
  readonly rank: number;
  /** Canonical single dimensionality string: input shape -> output shape. */
  readonly dims: string;
  /** Compatibility shape strings derived from the audited axes. */
  readonly inputDims: string;
  readonly outputDims: string;
  /** Audited numeric input/output axes from the tensor's real code path. */
  readonly inputAxes: readonly number[];
  readonly outputAxes: readonly number[];
  readonly readings?: string;
  readonly parameters?: string;
  readonly inputs?: string;
  readonly stores?: string;
  readonly outputs?: string;
  readonly passThrough?: string;
  readonly training?: string;
  readonly description: string;
}

/** Canonical shape notation: × separates axes; rank-1 keeps the column
 *  vector ×1 form (e.g. 4×1). */
export function formatTensorShape(axes: readonly number[]): string {
  if (axes.length === 1) {
    return `${axes[0] ?? 0}\u00d71`;
  }
  return axes.join("\u00d7");
}

/** Canonical tensor dimensionality: `input shape -> output shape`. */
export function formatTensorDimensions(
  inputAxes: readonly number[],
  outputAxes: readonly number[],
): string {
  const output = formatTensorShape(outputAxes);
  return inputAxes.length === 0 ? output
    : `${formatTensorShape(inputAxes)} -> ${output}`;
}

function tensorSpec(
  base: Omit<UnifiedTensorSpec, "rank" | "dims" | "inputDims" | "outputDims"
    | "inputAxes" | "outputAxes">,
  inputAxes: readonly number[],
  outputAxes: readonly number[],
): UnifiedTensorSpec {
  return {
    ...base,
    rank: outputAxes.length,
    dims: formatTensorDimensions(inputAxes, outputAxes),
    inputDims: formatTensorShape(inputAxes),
    outputDims: formatTensorShape(outputAxes),
    inputAxes,
    outputAxes,
  };
}

const ELEMENT_COUNT = 21;

// AUDITED AXES (against the real code paths):
// - InertialTensor: deterministic relay over 5 raw SensorFrame scalars ->
//   its stored fuzzy class vector [inertialSize] (show own shape only).
// - NavigationTensor: deterministic relay over 2 raw scalars (altitude,
//   heading) -> stored fuzzy class vector [navigationSize] (own shape only).
// - ControlsTensor: deterministic relay over 4 actuator scalars ->
//   stored fuzzy class vector [controlsSize] (own shape only).
// - InteroceptiveTensor: real synthesized feature vector
//   [interoceptiveInputSize] -> 5 learned classes (vector input -> output).
// - TemporalTensor: deterministic 480-feature derived vector -> own shape only.
// - ManoeuvreTensor: PlanExecutor lookup/plan table M x (1 + N params) -> own
//   table shape only (no fake vector-input arrow).
// - IntuitionTensor: per-manoeuvre weight bank [21, intuitionInputSize] ->
//   bias/urgency bank [21, 1] (one 372-weight row per manoeuvre).
// - SkillsTensor: discrete (manoeuvre, phase) lookup table M x elements ->
//   own table shape only.
// - ExecutiveTensor: real concatenated Temporal+Manoeuvre vector
//   [deltaSize + manoeuvreParameterWidth] -> 4 lever demands.
export const UNIFIED_TENSOR_SPECS: readonly UnifiedTensorSpec[] = [
  tensorSpec({
    id: "InertialTensor", role: "input",
    stores: "ReLU fuzzy classes: ASI, VSI, PITCH, BANK, TURNCOORDINATOR (63\u00d71)",
    training: "Deterministic — direct fixed fuzzy membership encoding of raw instrument readings using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.",
    description: "Stores the 63\u00d71 ReLU fuzzy class vector for ASI, VSI, pitch, bank and turn coordinator. Deterministic because it is a fixed AircraftProfile membership relay with no weights to learn." },
    [], [inertialSize]),
  tensorSpec({
    id: "NavigationTensor", role: "input",
    stores: "ReLU fuzzy classes: ALT, HEAD (32\u00d71)",
    training: "Deterministic — direct fixed fuzzy membership encoding of altitude and heading using AircraftProfile centres/sectors; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.",
    description: "Stores the 32\u00d71 fuzzy classes for altitude and absolute heading; PlanExecutor monitors it for waypoint and heading triggers. Deterministic because it is a fixed AircraftProfile membership relay with no weights." },
    [], [navigationSize]),
  tensorSpec({
    id: "InteroceptiveTensor", role: "input",
    readings: "airspeed, vertical speed, bank, turn coordinator, sideslip (596\u00d71 fuzzy instrument feature vector)",
    parameters: "AircraftProfile centres (fixed) + learned interoceptive weights (5\u00d7596) + biases (5\u00d71)",
    outputs: "CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT (5\u00d71)",
    training: "Learned/evolved weights — interoceptiveWeights (5\u00d7596) + biases (5\u00d71) are evolved by GA only in current code; no online SGD.",
    description: "Learned five-class interoceptive tensor mapping a 596\u00d71 fuzzy instrument feature vector to 5\u00d71 classes; its 5\u00d7596 weights and 5\u00d71 biases evolve through GA." },
    [interoceptiveInputSize], [interoceptiveSize]),
  tensorSpec({
    id: "ControlsTensor", role: "input",
    stores: "ReLU fuzzy classes: STEER X, STEER Y, RUDDER, THROTTLE (42\u00d71)",
    training: "Deterministic — direct fixed fuzzy membership encoding of measured actuator positions using AircraftProfile centres; no weights. Identical readings always produce identical interpretable classes; a relay has nothing to learn.",
    description: "Stores the 42\u00d71 fuzzy class vector for aileron, elevator, rudder and throttle positions. Deterministic because it is a fixed AircraftProfile membership relay with no weights to learn." },
    [], [controlsSize]),
  tensorSpec({
    id: "TemporalTensor", role: "temporal",
    parameters: "ElementPattern goals (goal-delta classes 87\u00d71) + context inputs (109\u00d71)",
    stores: "480\u00d71 derived feature vector: current classes 142\u00d71, temporal deltas 142\u00d71, goal deltas 87\u00d71, context 109\u00d71",
    training: "Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.",
    description: "Derived 480\u00d71 feature vector built by FuzzyFeatureBuilder.encode(); it has no learned weights. Deterministic fixed assembly preserves causality, reproducibility and a stable feature basis." },
    [], [deltaSize]),
  tensorSpec({
    id: "ManoeuvreTensor", role: "manoeuvre",
    parameters: "deterministic mission legs + ManoeuvreParameterSpace (66\u00d71 parameter classes)",
    stores: "PlanExecutor table (21\u00d767): one-hot manoeuvre selector 21\u00d71 + 66\u00d71 fuzzy parameter classes; stored manoeuvreWeights bank (21\u00d721)",
    training: "Learned/evolved weights + deterministic lookup — stored manoeuvreWeights bank (21\u00d721) is GA-evolved; PlanExecutor selection and fuzzy parameter layout are deterministic so manoeuvre/safety logic is verifiable and cannot be trained away.",
    description: "PlanExecutor lookup table (21\u00d767): one-hot active manoeuvre selector 21\u00d71 plus its 66\u00d71 fuzzy parameter classes. Selection and parameter layout are deterministic; only the stored manoeuvreWeights bank (21\u00d721) is GA-evolved." },
    [], [MANOEUVRE_TENSOR_ROWS, manoeuvreColumns]),
  tensorSpec({
    id: "IntuitionTensor", role: "intuition",
    inputs: "InertialTensor (63\u00d71), NavigationTensor (32\u00d71), InteroceptiveTensor (5\u00d71), ControlsTensor (42\u00d71) — current + delta (284\u00d71 = 142 current + 142 delta: 63+32+5+42 \u00d72); SkillsTensor (22\u00d71 = 21 element weights + 1 expected anomaly); ManoeuvreTensor (66\u00d71 parameters) = 372\u00d71",
    parameters: "hazard-gate thresholds (incipient 0.5\u00d71, developed 0.9\u00d71) and emergency latch (fixed safety invariants)",
    outputs: "urgency gate 0..1 (1\u00d71 scalar per selected manoeuvre)",
    passThrough: "resolved manoeuvre parameters (66\u00d71), manoeuvreIndex (1\u00d71 scalar), phaseIndex (1\u00d71 scalar or null), headTo (1\u00d71 boolean) — routed to Skills/Executive/plan resolution, not produced by learned weights",
    training: "Learned/evolved weights + deterministic safety gate — intuitionWeights bank (21\u00d7372) + biases (21\u00d71) are GA-evolved; hazardGate thresholds (incipient 0.5\u00d71, developed 0.9\u00d71) and the emergency latch are fixed deterministic safety invariants that learned urgency cannot override.",
    description: "Stored tensor is the per-manoeuvre weight bank 21\u00d7372 plus biases 21\u00d71; per selected manoeuvre the active row maps 372\u00d71 -> 1\u00d71 urgency. intuitionGate() also routes resolution metadata (parameters 66\u00d71, manoeuvreIndex 1\u00d71, phaseIndex 1\u00d71 or null, headTo 1\u00d71) unchanged. Weights are GA-evolved; hazard gate and emergency latch are deterministic safety guards." },
    [MANOEUVRE_TENSOR_ROWS, intuitionInputSize],
    [MANOEUVRE_TENSOR_ROWS, 1]),
  tensorSpec({
    id: "SkillsTensor", role: "skills",
    parameters: "(manoeuvreIndex, phaseIndex) lookup selection (1\u00d71 indices; up to 8 phases per manoeuvre)",
    stores: "normal element weights (21\u00d71), expected-anomaly flag (1\u00d71), emergency element weights (21\u00d71) per selected manoeuvre/phase; stored tables skillsElements (21\u00d74\u00d721), skillsExpectedAnomaly (21\u00d74), skillsEmergency (21\u00d721)",
    training: "Learned/evolved weights + deterministic lookup — stored skillsElements/skillsExpectedAnomaly/skillsEmergency tables are GA-evolved; (manoeuvreIndex, phaseIndex) table selection is deterministic.",
    description: "Per-manoeuvre/phase lookup table of normal element weights (21\u00d71), expected-anomaly flag (1\u00d71) and emergency element weights (21\u00d71). Table selection by indices is deterministic; the stored weight tables are GA-evolved." },
    [], [MANOEUVRE_TENSOR_ROWS, ELEMENT_COUNT]),
  tensorSpec({
    id: "ExecutiveTensor", role: "executive",
    inputs: "TemporalTensor (480\u00d71), ManoeuvreTensor parameters (66\u00d71) = 546\u00d71",
    parameters: "Skills blended element weights (21\u00d71) selecting executive banks (4\u00d7546 weights + 4\u00d71 biases per manoeuvre/element)",
    outputs: "control demands X roll, Y pitch, R rudder, T throttle (4\u00d71 normalized)",
    training: "Online-trained weights (SGD) + GA — executiveWeights (4\u00d7546 per manoeuvre/element) + biases (4\u00d71) update via learnExecutive()/learnFromInstructor() and GA; servo limits and gentle guard remain fixed deterministic safety limits.",
    description: "Learned executive controller mapping the 546\u00d71 Temporal+Manoeuvre input to 4\u00d71 normalized lever demands. Weights train online via SGD and GA; servo limits and gentle guard are fixed deterministic safety guards." },
    [deltaSize + manoeuvreParameterWidth], [4]),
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
