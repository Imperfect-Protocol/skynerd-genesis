/**
 * Configurable tensor map: JSON loading/validation, rank/axis dimensions,
 * delta banks (internal how / goal what), connections and outputs.
 */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import {
  DEFAULT_TENSOR_MAP, TensorMapError, defineTensorMap, loadTensorMap,
  type TensorMapConfig,
} from "../src/brain/tensors/tensor-map.js";

section("default tensor map JSON defines the known inputs and outputs");
{
  const raw = JSON.parse(readFileSync(
    "config/learning/tensor-map-default.json", "utf8")) as unknown;
  const fromJson = loadTensorMap(raw);
  check("JSON default matches the loaded default tensor map",
    fromJson.version === DEFAULT_TENSOR_MAP.version
    && fromJson.outputs.length === DEFAULT_TENSOR_MAP.outputs.length
    && fromJson.inputs.instruments.length === 7
    && fromJson.inputs.tactile.length === 3
    && fromJson.inputs.goal.length === 6
    && fromJson.inputs.phase.labels.length === 21);
  check("outputs are steering x/y, rudder and throttle",
    fromJson.outputs.map((output) => output.label).join("|")
      === "Steering X|Steering Y|Rudder|Throttle"
    && fromJson.outputs.map((output) => output.channel).join("|")
      === "aileron|elevator|rudder|throttle");
  check("delta banks are split into internal how and goal what",
    DEFAULT_TENSOR_MAP.bank("pattern_internal").group === "internal"
    && DEFAULT_TENSOR_MAP.bank("dynamics_internal").group === "internal"
    && DEFAULT_TENSOR_MAP.bank("goal").group === "goal"
    && DEFAULT_TENSOR_MAP.bank("pattern_internal").terms.length === 69
    && DEFAULT_TENSOR_MAP.bank("dynamics_internal").terms.length === 145
    && DEFAULT_TENSOR_MAP.bank("goal").terms.length === 12
    && DEFAULT_TENSOR_MAP.bank("pattern_internal").terms.length
      + DEFAULT_TENSOR_MAP.bank("goal").terms.length === 81
    && DEFAULT_TENSOR_MAP.bank("dynamics_internal").terms.length
      + DEFAULT_TENSOR_MAP.bank("goal").terms.length === 157);
  check("tensors declare rank, axis dimensions and role",
    DEFAULT_TENSOR_MAP.tensors.InstrumentTensor.spec.rank === 1
    && DEFAULT_TENSOR_MAP.tensors.InstrumentTensor.axisSizes.join(",") === "7"
    && DEFAULT_TENSOR_MAP.tensors.TactileTensor.axisSizes.join(",") === "3"
    && DEFAULT_TENSOR_MAP.tensors.GoalTensor.axisSizes.join(",") === "6"
    && DEFAULT_TENSOR_MAP.tensors.PhaseTensor.axisSizes.join(",") === "21"
    && DEFAULT_TENSOR_MAP.tensors.InternalDeltaTensor.spec.role === "how"
    && DEFAULT_TENSOR_MAP.tensors.GoalDeltaTensor.spec.role === "what"
    && DEFAULT_TENSOR_MAP.tensors.ServoPolicyTensor.spec.rank === 2
    && DEFAULT_TENSOR_MAP.tensors.ServoPolicyTensor.axisSizes.join(",")
      === "4,81");
  check("actuator semantics are force inputs with hold-on-zero",
    fromJson.actuator.outputSemantics === "force"
    && fromJson.actuator.integration === "rate_limited"
    && fromJson.actuator.holdOnZero === true
    && fromJson.actuator.tactileFeedback === "delta"
    && fromJson.actuator.maxSurfaceRateRadS === 0.25);
  const best = loadTensorMap(JSON.parse(readFileSync(
    "config/learning/tensor-map-takeoff-best.json", "utf8")) as unknown);
  check("takeoff best fuzzed map is a valid loadable configuration",
    best.version === "tensor-map-v1"
    && best.outputs.length === 4
    && best.bank("pattern_internal").terms.length === 60
    && best.bank("goal").terms.length === 1
    && best.tensors.ServoPolicyTensor.axisSizes.join(",") === "4,61");
  check("connections wire goal deltas as what and internal as how",
    DEFAULT_TENSOR_MAP.connections.some((connection) =>
      connection.from === "GoalDeltaTensor"
      && connection.to === "ServoPolicyTensor"
      && connection.kind === "what")
    && DEFAULT_TENSOR_MAP.connections.some((connection) =>
      connection.from === "InternalDeltaTensor"
      && connection.to === "ServoPolicyTensor"
      && connection.kind === "how")
    && DEFAULT_TENSOR_MAP.connections.some((connection) =>
      connection.from === "GoalTensor"
      && connection.to === "GoalDeltaTensor"
      && connection.kind === "goal_delta")
    && DEFAULT_TENSOR_MAP.connections.some((connection) =>
      connection.from === "ServoPolicyTensor"
      && connection.to === "outputs"
      && connection.kind === "output"));
}

section("tensor map is fail-closed and code-configurable");
{
  const base = DEFAULT_TENSOR_MAP.config;
  const broken = JSON.parse(JSON.stringify(base)) as Record<string, unknown>;
  (broken as { tensors: Array<{ rank: number }> }).tensors[0].rank = 2;
  let rankError = false;
  try {
    loadTensorMap(broken);
  } catch (error) {
    rankError = error instanceof TensorMapError;
  }
  check("rank must equal the number of declared axes", rankError);

  const unknownBank = JSON.parse(JSON.stringify(base)) as
    Record<string, unknown>;
  (unknownBank as { deltaBanks: Record<string, unknown> })
    .deltaBanks.extra = { group: "internal", crossChannel: ["nope", "asi"] };
  let bankError = false;
  try {
    loadTensorMap(unknownBank);
  } catch (error) {
    bankError = error instanceof TensorMapError;
  }
  check("unknown delta-bank channels are rejected", bankError);

  const custom: TensorMapConfig = {
    version: "tensor-map-v1",
    inputs: {
      instruments: [
        { id: "asi", label: "ASI", sensor: "airspeed", unit: "m/s",
          scale: 40 },
        { id: "pitch", label: "PITCH", sensor: "pitch", unit: "rad",
          scale: 0.35 },
      ],
      tactile: [
        { id: "tactile_x", label: "Tactile X", sensor: "roll_force",
          unit: "N", scale: 100 },
      ],
      goal: [
        { id: "goal_pitch", label: "Desired pitch", actual: "pitch",
          source: "error", error: "pitchError", has: "hasPitchTarget",
          scale: 0.35 },
      ],
      phase: {
        id: "phase", label: "Phase", kind: "categorical",
        source: "cursor.elementId", labels: ["roll", "rotate"],
      },
    },
    outputs: [
      { id: "control_x", label: "Steering X", channel: "aileron",
        limit: [-0.35, 0.35] },
      { id: "control_y", label: "Steering Y", channel: "elevator",
        limit: [-0.35, 0.35] },
    ],
    deltaBanks: {
      internal: {
        group: "internal", crossChannel: ["asi", "pitch"],
        temporal: ["asi", "pitch"],
      },
      goal: {
        group: "goal", goalPairs: [["pitch", "goal_pitch"]],
      },
    },
    tensors: [
      {
        id: "InternalDeltaTensor", role: "how", rank: 1,
        axes: [{ id: "internal_delta", kind: "delta_bank",
          bank: "internal" }],
        inputs: ["instruments", "tactile"], outputs: [],
      },
      {
        id: "GoalDeltaTensor", role: "what", rank: 1,
        axes: [{ id: "goal_delta", kind: "delta_bank", bank: "goal" }],
        inputs: ["goal", "phase"], outputs: [],
      },
      {
        id: "ServoPolicyTensor", role: "output", rank: 2,
        axes: [
          { id: "output", kind: "outputs", channels: "outputs", size: 2 },
          { id: "input", kind: "delta_bank", bank: ["internal", "goal"] },
        ],
        inputs: ["InternalDeltaTensor", "GoalDeltaTensor"],
        outputs: ["control_x", "control_y"],
      },
    ],
    connections: [
      { from: "InternalDeltaTensor", to: "ServoPolicyTensor",
        kind: "how" },
      { from: "GoalDeltaTensor", to: "ServoPolicyTensor",
        kind: "what" },
      { from: "ServoPolicyTensor", to: "outputs", kind: "output" },
    ],
  };
  const map = defineTensorMap(custom);
  check("code-configured maps validate and compute axis sizes",
    map.tensors.InternalDeltaTensor.axisSizes.join(",") === "3"
    && map.tensors.GoalDeltaTensor.axisSizes.join(",") === "1"
    && map.tensors.ServoPolicyTensor.axisSizes.join(",") === "2,4"
    && map.termCount("internal") === 3);
}

finish("brain-tensor-map.test");
