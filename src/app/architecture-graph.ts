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

export type ArchitectureNodeKind = "spec" | "fuzzy" | "plan" | "tensor";

export interface ArchitectureNodeSpec {
  readonly id: string;
  readonly name: string;
  readonly kind: ArchitectureNodeKind;
  readonly layer: number;
  readonly role: string;
  readonly rank: number;
  readonly dims: string;
  readonly label: string;
  readonly inputs: string;
  readonly outputs: string;
  readonly description: string;
}

const P = DEFAULT_PROFILE;

function specNode(id: string, layer: number, dims: string,
                  outputs: string): ArchitectureNodeSpec {
  return {
    id, name: id, kind: "spec", layer, role: "spec provider",
    rank: 1, dims, label: id,
    inputs: "AircraftProfile configuration",
    outputs,
    description: `AircraftProfile specification provider: ${outputs}. It defines the fuzzy class centres/thresholds used by the perception and feature-building components.`,
  };
}

function fuzzyNode(id: string, layer: number, inputs: string,
                   outputs: string, dims: string = "fuzzy",
                   description?: string): ArchitectureNodeSpec {
  return {
    id, name: id, kind: "fuzzy", layer, role: "fuzzy logic",
    rank: 1, dims, label: id, inputs, outputs,
    description: description
      ?? `Fuzzy logic component: converts ${inputs} into ${outputs}.`,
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
    rank: spec.rank,
    dims: spec.dims,
    label: `${spec.inputDims}->${spec.outputDims}`,
    inputs: spec.inputs,
    outputs: spec.outputs,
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
    "manoeuvre parameter kinds and class widths"),

  // Layer 2 — fuzzy encoders.
  fuzzyNode("FuzzyInertialTensor.encode()", 2,
    "AircraftProfile centres + SensorFrame",
    "InertialTensor fuzzy classes", "fuzzy",
    "Encodes ASI, VSI, pitch, bank and turn-coordinator readings into ReLU fuzzy classes."),
  fuzzyNode("FuzzyNavigationTensor.encode()", 2,
    "AircraftProfile centres + SensorFrame",
    "NavigationTensor fuzzy classes", "fuzzy",
    "Encodes altitude and absolute heading into fuzzy classes; heading is cyclic over 24 sectors."),
  fuzzyNode("FuzzyInteroceptiveTensor.encode()", 2,
    "AircraftProfile centres + learned interoceptive weights + SensorFrame",
    "InteroceptiveTensor classes", "fuzzy",
    "Runs the learned five-output interoceptive linear map over fuzzy instrument features to produce CLIMB/DESCEND/STALL/SPINLEFT/SPINRIGHT."),
  fuzzyNode("FuzzyControlsTensor.encode()", 2,
    "AircraftProfile centres + SensorFrame",
    "ControlsTensor fuzzy classes", "fuzzy",
    "Encodes measured aileron, elevator, rudder and throttle positions into ReLU fuzzy classes."),

  // Layer 3 — perception tensors + deterministic plan executor.
  ...tensorNodes().filter((node) => node.layer === 3),
  {
    id: "PlanExecutor", name: "PlanExecutor", kind: "plan", layer: 3,
    role: "plan executor", rank: 1, dims: "plan",
    label: "PlanExecutor",
    inputs: "NavigationTensor + IntuitionTensor urgency + deterministic mission legs",
    outputs: "ManoeuvreTensor selection + waypoint parameters / emergency replan",
    description: "Deterministic mission plan runner. It monitors NavigationTensor waypoint/heading/altitude triggers, accepts IntuitionTensor urgency for emergency replanning, and emits ManoeuvreTensor selection plus parameters.",
  },

  // Layer 4 — FuzzyFeatureBuilder providers.
  fuzzyNode("FuzzyFeatureBuilder.encode()", 4,
    "perception tensors + ElementPattern",
    "current classes, temporal delta, goal delta, context -> TemporalTensor",
    "fuzzy",
    "Assembles the 480-value TemporalTensor: 142 current perception classes, 142 temporal deltas, 87 goal deltas and 109 context features."),
  fuzzyNode("FuzzyFeatureBuilder.current", 4,
    "Inertial/Navigation/Interoceptive/Controls current classes",
    "current class block", "fuzzy",
    "Concatenates the current fuzzy class blocks from all four perception tensors."),
  fuzzyNode("FuzzyFeatureBuilder.temporalDelta", 4,
    "current - previous-frame current classes",
    "temporal delta block", "fuzzy",
    "Computes class-wise current minus previous-frame differences; the first frame compares against zero."),
  fuzzyNode("FuzzyFeatureBuilder.goalDelta", 4,
    "ElementPattern goals - current fuzzy classes",
    "goal delta block", "fuzzy",
    "Computes target-minus-current fuzzy classes for speed, VSI, heading, pitch, bank and throttle."),
  fuzzyNode("FuzzyFeatureBuilder.context", 4,
    "ElementPattern rates, errors, integral, latches",
    "context fuzzy classes", "fuzzy",
    "Encodes rates, attitude/heading errors, speed/VSI errors, pitch integral, turn progress and capture latch."),
  fuzzyNode("FuzzyFeatureBuilder.intuitionBase()", 4,
    "perception current classes + temporal deltas",
    "compact IntuitionTensor perception base", "fuzzy",
    "Slices current and delta perception classes into the compact feature base consumed by IntuitionTensor."),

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
