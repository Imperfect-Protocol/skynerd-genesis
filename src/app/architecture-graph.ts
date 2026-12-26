/**
 * Architecture graph shown in the full-screen pretraining page.
 *
 * Layers (top to bottom):
 *   0-1  spec providers (AircraftProfile fuzzy centres / thresholds /
 *        ManoeuvreParameterSpace)
 *   2    fuzzy logic encoders (perception tensor encoders)
 *   3    perception tensors + deterministic PlanExecutor
 *   4    FuzzyFeatureBuilder providers (current / temporal delta / goal
 *        delta / context / intuitionBase / encode)
 *   5    TemporalTensor + ManoeuvreTensor
 *   6    IntuitionTensor + SkillsTensor
 *   7    ExecutiveTensor
 */
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import {
  UNIFIED_TENSOR_SPECS, UNIFIED_TENSOR_SYNAPSES,
} from "./unified-tensor-view.js";
import { type NodeFields } from "./architecture-fields.js";

export type ArchitectureNodeKind = "spec" | "fuzzy" | "plan" | "tensor";

export interface ArchitectureNodeSpec extends NodeFields {
  readonly id: string;
  readonly name: string;
  readonly kind: ArchitectureNodeKind;
  readonly layer: number;
  readonly role: string;
  readonly rank: number;
  readonly dims: string;
  readonly label: string;
  readonly description: string;
}

const P = DEFAULT_PROFILE;

function specNode(id: string, layer: number, dims: string,
                  outputs: string): ArchitectureNodeSpec {
  return {
    id, name: id, kind: "spec", layer, role: "spec provider",
    rank: 1, dims, label: id,
    parameters: "AircraftProfile configuration (fixed class-centre tables + 1\u00d71 thresholds)",
    outputs: `${outputs} (${dims})`,
    training: "Deterministic — fixed AircraftProfile configuration constants; no weights or learning.",
    description: `Fixed AircraftProfile specification provider for ${outputs} (${dims}). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.`,
  };
}

function fuzzyNode(id: string, layer: number, fields: NodeFields,
                   description: string, dims: string = "fuzzy"):
  ArchitectureNodeSpec {
  return {
    id, name: id, kind: "fuzzy", layer, role: "fuzzy logic",
    rank: 1, dims, label: id, ...fields, description,
  };
}

function tensorNodes(): ArchitectureNodeSpec[] {
  const layers: Readonly<Record<string, number>> = {
    InertialTensor: 3, NavigationTensor: 3,
    InteroceptiveTensor: 3, ControlsTensor: 3,
    TemporalTensor: 5, ManoeuvreTensor: 5,
    IntuitionTensor: 6, SkillsTensor: 6,
    ExecutiveTensor: 7,
  };
  return UNIFIED_TENSOR_SPECS.map((spec) => ({
    id: spec.id,
    name: spec.id,
    kind: "tensor" as const,
    layer: layers[spec.id] ?? 3,
    role: spec.role,
    rank: spec.outputAxes.length,
    dims: spec.dims,
    label: spec.dims,
    readings: spec.readings,
    parameters: spec.parameters,
    inputs: spec.inputs,
    stores: spec.stores,
    outputs: spec.outputs,
    passThrough: spec.passThrough,
    training: spec.training,
    description: spec.description,
  }));
}

export const ARCHITECTURE_NODES: readonly ArchitectureNodeSpec[] = [
  // Layer 0 — fuzzy centre specs.
  specNode("fuzzySpeedCentresMps", 0,
    `${P.fuzzySpeedCentresMps.length}\u00d71`,
    "speed fuzzy class centres"),
  specNode("fuzzyVerticalSpeedCentresMps", 0,
    `${P.fuzzyVerticalSpeedCentresMps.length}\u00d71`,
    "vertical-speed fuzzy class centres"),
  specNode("fuzzyPitchCentresRad", 0,
    `${P.fuzzyPitchCentresRad.length}\u00d71`,
    "pitch fuzzy class centres"),
  specNode("fuzzyBankCentresRad", 0,
    `${P.fuzzyBankCentresRad.length}\u00d71`,
    "bank fuzzy class centres"),
  specNode("fuzzyTurnCentresStdRate", 0,
    `${P.fuzzyTurnCentresStdRate.length}\u00d71`,
    "turn-coordinator fuzzy class centres"),
  specNode("fuzzyAltitudeCentresFt", 0,
    `${P.fuzzyAltitudeCentresFt.length}\u00d71`,
    "altitude fuzzy class centres"),
  specNode("fuzzyHeadingSectors", 0, "1\u00d71",
    "number of cyclic heading sectors"),
  specNode("fuzzyControlSurfaceCentres", 0,
    `${P.fuzzyControlSurfaceCentres.length}\u00d71`,
    "control-surface fuzzy class centres"),
  specNode("fuzzyThrottleCentres", 0,
    `${P.fuzzyThrottleCentres.length}\u00d71`,
    "throttle fuzzy class centres"),

  // Layer 1 — remaining specs / thresholds / parameter layout.
  specNode("sideslipCentresRad", 1,
    `${P.sideslipCentresRad.length}\u00d71`,
    "slip/skid fuzzy class centres"),
  specNode("fuzzyRateCentresRadS", 1,
    `${P.fuzzyRateCentresRadS.length}\u00d71`,
    "angular-rate context fuzzy class centres"),
  specNode("fuzzyErrorCentresRad", 1,
    `${P.fuzzyErrorCentresRad.length}\u00d71`,
    "attitude/heading error fuzzy class centres"),
  specNode("fuzzySpeedErrorCentresMps", 1,
    `${P.fuzzySpeedErrorCentresMps.length}\u00d71`,
    "speed-error fuzzy class centres"),
  specNode("fuzzyVsErrorCentresMps", 1,
    `${P.fuzzyVsErrorCentresMps.length}\u00d71`,
    "vertical-speed-error fuzzy class centres"),
  specNode("fuzzyIntegralCentres", 1,
    `${P.fuzzyIntegralCentres.length}\u00d71`,
    "pitch-integral fuzzy class centres"),
  specNode("interoceptiveIncipientThreshold", 1, "1\u00d71",
    "incipient hazard threshold"),
  specNode("interoceptiveDevelopedThreshold", 1, "1\u00d71",
    "developed hazard override threshold"),
  specNode("ManoeuvreParameterSpace", 1, "layout",
    "manoeuvre parameter kinds and class widths (66\u00d71 parameter classes across 21 manoeuvres)"),

  // Layer 2 — fuzzy encoders.
  fuzzyNode("FuzzyInertialTensor.encode()", 2, {
    readings: "airspeed (1\u00d71), vertical speed (1\u00d71), pitch (1\u00d71), bank (1\u00d71), turn coordinator (1\u00d71) — 5 raw SensorFrame scalars",
    parameters: "AircraftProfile centres (63\u00d71 total: speed 11\u00d71, vertical speed 13\u00d71, pitch 13\u00d71, bank 17\u00d71, turn 9\u00d71)",
    outputs: "ReLU fuzzy classes: ASI, VSI, PITCH, BANK, TURNCOORDINATOR (63\u00d71)",
    training: "Deterministic — fixed AircraftProfile centres + reluFuzzy membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.",
  }, "Deterministic fuzzy relay encoding 5 raw inertial readings into 63\u00d71 ReLU classes using fixed AircraftProfile centres. Deterministic for explainable, reproducible perception; learning happens only in downstream weight banks."),
  fuzzyNode("FuzzyNavigationTensor.encode()", 2, {
    readings: "altitude (1\u00d71), heading (1\u00d71) — 2 raw SensorFrame scalars",
    parameters: "AircraftProfile centres + SensorFrame (altitude 8\u00d71 centres, heading 24\u00d71 cyclic sectors)",
    outputs: "ReLU fuzzy classes: ALT, HEAD (32\u00d71 = 8 altitude + 24 heading)",
    training: "Deterministic — fixed AircraftProfile centres/sectors + reluFuzzyCyclic membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.",
  }, "Deterministic fuzzy relay encoding altitude and absolute heading into 32\u00d71 classes; heading is cyclic over 24 sectors. Deterministic for explainable, reproducible perception; learning happens only in downstream weight banks."),
  fuzzyNode("FuzzyInteroceptiveTensor.encode()", 2, {
    readings: "airspeed, vertical speed, bank, turn coordinator, sideslip (596\u00d71 fuzzy instrument feature vector)",
    parameters: "AircraftProfile centres (fixed) + learned interoceptive weights (5\u00d7596) + biases (5\u00d71)",
    outputs: "InteroceptiveTensor classes: CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT (5\u00d71)",
    training: "Learned/evolved weights — interoceptiveWeights (5\u00d7596) + biases (5\u00d71) are evolved by GA only in current code; no online SGD.",
  }, "Learned five-output interoceptive linear map over a 596\u00d71 fuzzy instrument feature vector producing 5\u00d71 classes; weights and biases evolve through GA."),
  fuzzyNode("FuzzyControlsTensor.encode()", 2, {
    readings: "aileron (1\u00d71), elevator (1\u00d71), rudder (1\u00d71), throttle (1\u00d71) positions — 4 raw SensorFrame scalars",
    parameters: "AircraftProfile centres (42\u00d71 total: control surfaces 11\u00d71 \u00d73 + throttle 9\u00d71)",
    outputs: "ReLU fuzzy classes: STEER X, STEER Y, RUDDER, THROTTLE (42\u00d71)",
    training: "Deterministic — fixed AircraftProfile centres + reluFuzzy membership; no weights. Identical readings always produce identical interpretable classes; there is nothing to learn in a relay.",
  }, "Deterministic fuzzy relay encoding measured aileron, elevator, rudder and throttle positions into 42\u00d71 classes using fixed AircraftProfile centres. Deterministic for explainable, reproducible perception; learning happens only in downstream weight banks."),

  // Layer 3 — perception tensors + deterministic plan executor.
  ...tensorNodes().filter((node) => node.layer === 3),
  {
    id: "PlanExecutor", name: "PlanExecutor", kind: "plan", layer: 3,
    role: "plan executor", rank: 1, dims: "plan",
    label: "PlanExecutor",
    inputs: "NavigationTensor (32\u00d71), IntuitionTensor urgency (1\u00d71)",
    parameters: "deterministic mission legs + ManoeuvreParameterSpace (66\u00d71 parameter classes across 21 manoeuvres)",
    outputs: "ManoeuvreTensor selection (21\u00d71 one-hot) + waypoint/emergency parameters (66\u00d71)",
    training: "Deterministic — explicit mission state machine and fuzzy parameter layout; no weights. Kept deterministic so manoeuvre selection and safety/phase logic are verifiable and cannot be trained away.",
    description: "Deterministic mission plan runner with no weights. It monitors NavigationTensor (32\u00d71) triggers, accepts IntuitionTensor urgency (1\u00d71) for emergency replanning, and emits ManoeuvreTensor selection (21\u00d71) plus parameters (66\u00d71).",
  },

  // Layer 4 — FuzzyFeatureBuilder providers.
  fuzzyNode("FuzzyFeatureBuilder.encode()", 4, {
    inputs: "InertialTensor (63\u00d71), NavigationTensor (32\u00d71), InteroceptiveTensor (5\u00d71), ControlsTensor (42\u00d71) — current 142\u00d71 + temporal delta 142\u00d71",
    parameters: "ElementPattern goals (goal-delta classes 87\u00d71) + context inputs (109\u00d71)",
    outputs: "TemporalTensor: current classes (142\u00d71), temporal delta (142\u00d71), goal delta (87\u00d71), context (109\u00d71) = 480\u00d71",
    training: "Deterministic — fixed feature assembly from existing fuzzy classes and ElementPattern; no weights. Kept deterministic to preserve causality, reproducibility and a stable feature basis for downstream learned weights.",
  }, "Assembles the 480\u00d71 TemporalTensor: 142\u00d71 current perception classes, 142\u00d71 temporal deltas, 87\u00d71 goal deltas and 109\u00d71 context features. Deterministic fixed assembly preserves causality and reproducibility; no weights."),
  fuzzyNode("FuzzyFeatureBuilder.current", 4, {
    inputs: "InertialTensor (63\u00d71), NavigationTensor (32\u00d71), InteroceptiveTensor (5\u00d71), ControlsTensor (42\u00d71)",
    outputs: "current class block (142\u00d71)",
    training: "Deterministic — fixed concatenation of current perception class vectors; no weights.",
  }, "Concatenates the 142\u00d71 current fuzzy class blocks from the four perception tensors. Deterministic fixed concatenation with no weights."),
  fuzzyNode("FuzzyFeatureBuilder.temporalDelta", 4, {
    inputs: "InertialTensor (63\u00d71), NavigationTensor (32\u00d71), InteroceptiveTensor (5\u00d71), ControlsTensor (42\u00d71) current and previous-frame classes (142\u00d71 each)",
    outputs: "temporal delta block (142\u00d71)",
    training: "Deterministic — fixed class-wise current minus previous-frame subtraction; no weights.",
  }, "Computes the 142\u00d71 class-wise current minus previous-frame differences; the first frame compares against zero. Deterministic fixed subtraction with no weights."),
  fuzzyNode("FuzzyFeatureBuilder.goalDelta", 4, {
    inputs: "InertialTensor (63\u00d71), NavigationTensor (32\u00d71), InteroceptiveTensor (5\u00d71), ControlsTensor (42\u00d71) current classes",
    parameters: "ElementPattern goals (goal class targets 87\u00d71)",
    outputs: "goal delta block (87\u00d71)",
    training: "Deterministic — fixed target-minus-current fuzzy class difference; no weights.",
  }, "Computes the 87\u00d71 target-minus-current fuzzy classes for speed, VSI, heading, pitch, bank and throttle. Deterministic fixed difference with no weights."),
  fuzzyNode("FuzzyFeatureBuilder.context", 4, {
    parameters: "ElementPattern rates, errors, integral, latches (109\u00d71 context features)",
    outputs: "context fuzzy classes (109\u00d71)",
    training: "Deterministic — fixed encoding of rates, errors, integral, turn progress and capture latch; no weights.",
  }, "Encodes the 109\u00d71 context block: rates, attitude/heading errors, speed/VSI errors, pitch integral, turn progress and capture latch. Deterministic fixed encoding with no weights."),
  fuzzyNode("FuzzyFeatureBuilder.intuitionBase()", 4, {
    inputs: "InertialTensor (63\u00d71), NavigationTensor (32\u00d71), InteroceptiveTensor (5\u00d71), ControlsTensor (42\u00d71) current + delta classes (284\u00d71)",
    outputs: "compact IntuitionTensor perception base (284\u00d71)",
    training: "Deterministic — fixed slice of current and delta perception classes; no weights.",
  }, "Slices the 284\u00d71 current and delta perception classes into the compact feature base consumed by IntuitionTensor. Deterministic fixed slice with no weights."),

  // Layers 5-7 — remaining tensors.
  ...tensorNodes().filter((node) => node.layer >= 5),
];

export const ARCHITECTURE_EDGES: readonly (readonly [string, string])[] = [
  // Specs -> fuzzy encoders.
  ["fuzzySpeedCentresMps", "FuzzyInertialTensor.encode()"],
  ["fuzzySpeedCentresMps", "FuzzyInteroceptiveTensor.encode()"],
  ["fuzzySpeedCentresMps", "FuzzyFeatureBuilder.goalDelta"],
  ["fuzzyVerticalSpeedCentresMps", "FuzzyInertialTensor.encode()"],
  ["fuzzyVerticalSpeedCentresMps", "FuzzyInteroceptiveTensor.encode()"],
  ["fuzzyVerticalSpeedCentresMps", "FuzzyFeatureBuilder.goalDelta"],
  ["fuzzyPitchCentresRad", "FuzzyInertialTensor.encode()"],
  ["fuzzyPitchCentresRad", "FuzzyFeatureBuilder.goalDelta"],
  ["fuzzyBankCentresRad", "FuzzyInertialTensor.encode()"],
  ["fuzzyBankCentresRad", "FuzzyInteroceptiveTensor.encode()"],
  ["fuzzyBankCentresRad", "FuzzyFeatureBuilder.goalDelta"],
  ["fuzzyTurnCentresStdRate", "FuzzyInertialTensor.encode()"],
  ["fuzzyTurnCentresStdRate", "FuzzyInteroceptiveTensor.encode()"],
  ["fuzzyAltitudeCentresFt", "FuzzyNavigationTensor.encode()"],
  ["fuzzyHeadingSectors", "FuzzyNavigationTensor.encode()"],
  ["fuzzyHeadingSectors", "FuzzyFeatureBuilder.goalDelta"],
  ["fuzzyControlSurfaceCentres", "FuzzyControlsTensor.encode()"],
  ["fuzzyThrottleCentres", "FuzzyControlsTensor.encode()"],
  ["fuzzyThrottleCentres", "FuzzyFeatureBuilder.goalDelta"],
  ["sideslipCentresRad", "FuzzyInteroceptiveTensor.encode()"],
  ["fuzzyRateCentresRadS", "FuzzyFeatureBuilder.context"],
  ["fuzzyErrorCentresRad", "FuzzyFeatureBuilder.context"],
  ["fuzzySpeedErrorCentresMps", "FuzzyFeatureBuilder.context"],
  ["fuzzyVsErrorCentresMps", "FuzzyFeatureBuilder.context"],
  ["fuzzyIntegralCentres", "FuzzyFeatureBuilder.context"],
  ["interoceptiveIncipientThreshold", "IntuitionTensor"],
  ["interoceptiveDevelopedThreshold", "IntuitionTensor"],
  ["ManoeuvreParameterSpace", "ManoeuvreTensor"],

  // Fuzzy encoders -> perception tensors.
  ["FuzzyInertialTensor.encode()", "InertialTensor"],
  ["FuzzyNavigationTensor.encode()", "NavigationTensor"],
  ["FuzzyInteroceptiveTensor.encode()", "InteroceptiveTensor"],
  ["FuzzyControlsTensor.encode()", "ControlsTensor"],

  // Perception tensors -> plan / feature builder.
  ["NavigationTensor", "PlanExecutor"],
  ["IntuitionTensor", "PlanExecutor"],
  ["PlanExecutor", "ManoeuvreTensor"],
  ["InertialTensor", "FuzzyFeatureBuilder.encode()"],
  ["NavigationTensor", "FuzzyFeatureBuilder.encode()"],
  ["InteroceptiveTensor", "FuzzyFeatureBuilder.encode()"],
  ["ControlsTensor", "FuzzyFeatureBuilder.encode()"],
  ["InertialTensor", "FuzzyFeatureBuilder.intuitionBase()"],
  ["NavigationTensor", "FuzzyFeatureBuilder.intuitionBase()"],
  ["InteroceptiveTensor", "FuzzyFeatureBuilder.intuitionBase()"],
  ["ControlsTensor", "FuzzyFeatureBuilder.intuitionBase()"],

  // FuzzyFeatureBuilder providers -> tensors.
  ["FuzzyFeatureBuilder.encode()", "FuzzyFeatureBuilder.current"],
  ["FuzzyFeatureBuilder.encode()", "FuzzyFeatureBuilder.temporalDelta"],
  ["FuzzyFeatureBuilder.encode()", "FuzzyFeatureBuilder.goalDelta"],
  ["FuzzyFeatureBuilder.encode()", "FuzzyFeatureBuilder.context"],
  ["FuzzyFeatureBuilder.encode()", "FuzzyFeatureBuilder.intuitionBase()"],
  ["FuzzyFeatureBuilder.current", "TemporalTensor"],
  ["FuzzyFeatureBuilder.temporalDelta", "TemporalTensor"],
  ["FuzzyFeatureBuilder.goalDelta", "TemporalTensor"],
  ["FuzzyFeatureBuilder.context", "TemporalTensor"],
  ["FuzzyFeatureBuilder.intuitionBase()", "IntuitionTensor"],

  // Existing tensor-to-tensor synapses.
  ...UNIFIED_TENSOR_SYNAPSES,
];
