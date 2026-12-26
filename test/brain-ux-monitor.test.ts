/**
 * UX monitor test: the read-only unified monitor feeds the AI State table
 * with the unified fuzzy/decision/execution tensors live without writing
 * to the aircraft.
 */
import { check, section, finish } from "./harness.js";
import { AstraMonitor } from "../src/app/astra-monitor.js";
import {
  ASTRA_CUBE_SPOTS, synapsesForUnified,
} from "../src/app/boot-brain.js";
import {
  ARCHITECTURE_EDGES, ARCHITECTURE_NODES,
} from "../src/app/architecture-graph.js";
import {
  UNIFIED_TENSOR_IDS, UNIFIED_TENSOR_SPECS, UNIFIED_TENSOR_SYNAPSES,
} from "../src/app/unified-tensor-view.js";
import { SimulatorPlant, TRIM_COMMAND }
  from "../src/brain/adapters/simulator-adapter.js";
import { episodeId } from "../src/brain/core/ids.js";

section("full-screen pretraining architecture graph");
{
  check("architecture graph has tensors, fuzzy components, specs and PlanExecutor",
    ASTRA_CUBE_SPOTS.length === ARCHITECTURE_NODES.length
    && UNIFIED_TENSOR_IDS.every((id) =>
      ASTRA_CUBE_SPOTS.some((spot) => spot.id === id))
    && ARCHITECTURE_NODES.some((node) =>
      node.kind === "spec" && node.id === "fuzzySpeedCentresMps")
    && ARCHITECTURE_NODES.some((node) =>
      node.kind === "fuzzy" && node.id === "FuzzyFeatureBuilder.encode()")
    && ARCHITECTURE_NODES.some((node) =>
      node.kind === "plan" && node.id === "PlanExecutor")
    && new Set(ARCHITECTURE_NODES.map((node) => node.layer)).size >= 5);
  check("tensor cubes keep their audited dimensionality labels",
    ASTRA_CUBE_SPOTS.every((spot) => {
      const spec = UNIFIED_TENSOR_SPECS.find((entry) => entry.id === spot.id);
      if (spec !== undefined) {
        return spot.dims === spec.dims
          && spot.label === spec.dims
          && (spec.inputAxes.length === 0 || spot.label.includes(" -> "));
      }
      return spot.label.length > 0 && spot.kind !== "tensor";
    }));
  const pairs = ARCHITECTURE_EDGES.map(([from, to]) => `${from}->${to}`);
  check("synapses route Manoeuvre parameters through Intuition to Executive",
    pairs.includes("IntuitionTensor->PlanExecutor")
    && pairs.includes("NavigationTensor->ManoeuvreTensor")
    && pairs.includes("ManoeuvreTensor->IntuitionTensor")
    && pairs.includes("IntuitionTensor->ExecutiveTensor")
    && pairs.includes("IntuitionTensor->SkillsTensor")
    && pairs.includes("SkillsTensor->ExecutiveTensor")
    && pairs.includes("TemporalTensor->IntuitionTensor")
    && pairs.includes("TemporalTensor->ExecutiveTensor")
    && !pairs.includes("ManoeuvreTensor->ExecutiveTensor")
    && !pairs.includes("ManoeuvreTensor->SkillsTensor")
    && !pairs.includes("SkillsTensor->IntuitionTensor")
    && synapsesForUnified().length >= UNIFIED_TENSOR_SYNAPSES.length);
}

section("AstraMonitor shows every unified tensor live without touching controls");
{
  const plant = new SimulatorPlant({
    episodeId: episodeId("ux-monitor"), seed: 31, perturb: true });
  const monitor = new AstraMonitor();
  check("no snapshot before the first observation", monitor.latest() === null);
  let snapshot = null;
  for (let tick = 0; tick < 240; tick++) {
    plant.step(TRIM_COMMAND);
    const beforeActuators = [...plant.aircraft.surfacePositions];
    const beforeCommand = [...plant.aircraft.handCommands];
    snapshot = monitor.update(plant.aircraft, tick, "level_cruise", 0);
    const afterActuators = [...plant.aircraft.surfacePositions];
    const afterCommand = [...plant.aircraft.handCommands];
    if (JSON.stringify(beforeActuators) !== JSON.stringify(afterActuators)
        || JSON.stringify(beforeCommand) !== JSON.stringify(afterCommand)) {
      check("monitor never writes to the aircraft", false);
    }
  }
  const finalSnapshot = snapshot!;
  check("snapshot produced after first decision window",
    finalSnapshot !== null);
  check("only the nine unified tensors are present in the table snapshot",
    finalSnapshot.tensors.length === UNIFIED_TENSOR_IDS.length
    && UNIFIED_TENSOR_IDS.every((id, i) =>
      finalSnapshot.tensors[i].id === id));
  check("every unified tensor has live lines and shape",
    finalSnapshot.tensors.every((tensor) => tensor.lines.length > 0
      && tensor.shape.includes("->")));
  const byId = new Map(finalSnapshot.tensors.map((t) => [t.id, t]));
  check("InertialTensor shows ASI/VSI/PITCH/BANK/TURNCOORDINATOR classes",
    ["ASI:", "VSI:", "PITCH:", "BANK:", "TURNCOORDINATOR:"]
      .every((prefix) => byId.get("InertialTensor")!.lines.some((line) =>
        line.startsWith(prefix))));
  check("NavigationTensor shows ALT/HEAD classes",
    byId.get("NavigationTensor")!.lines.some((line) => line.startsWith("ALT:"))
    && byId.get("NavigationTensor")!.lines.some((line) =>
      line.startsWith("HEAD:")));
  check("InteroceptiveTensor shows CLIMB/DESCEND/STALL/SPINLEFT/SPINRIGHT",
    byId.get("InteroceptiveTensor")!.lines.some((line) => line.startsWith("STALL"))
    && byId.get("InteroceptiveTensor")!.lines.some((line) => line.startsWith("CLIMB"))
    && byId.get("InteroceptiveTensor")!.lines.some((line) =>
      line.startsWith("DESCEND"))
    && byId.get("InteroceptiveTensor")!.lines.some((line) =>
      line.startsWith("SPINLEFT"))
    && byId.get("InteroceptiveTensor")!.lines.some((line) =>
      line.startsWith("SPINRIGHT")));
  check("ControlsTensor shows STEER X/Y/RUDDER/THROTTLE",
    ["STEER X:", "STEER Y:", "RUDDER:", "THROTTLE:"]
      .every((prefix) => byId.get("ControlsTensor")!.lines.some((line) =>
        line.startsWith(prefix))));
  check("TemporalTensor shows temporal/goal/context deltas",
    byId.get("TemporalTensor")!.lines.some((line) =>
      line.startsWith("temporal delta:"))
    && byId.get("TemporalTensor")!.lines.some((line) =>
      line.startsWith("goal delta:"))
    && byId.get("TemporalTensor")!.lines.some((line) =>
      line.startsWith("context delta:")));
  check("ManoeuvreTensor shows plan leg, one-hot selection and wrapped parameters",
    byId.get("ManoeuvreTensor")!.lines.some((line) =>
      line.startsWith("manoeuvre:"))
    && byId.get("ManoeuvreTensor")!.lines.some((line) =>
      line.startsWith("plan leg:"))
    && byId.get("ManoeuvreTensor")!.lines.some((line) =>
      line.startsWith("one-hot index:"))
    && byId.get("ManoeuvreTensor")!.lines.some((line) =>
      line.startsWith("resolved skill:"))
    && byId.get("ManoeuvreTensor")!.lines.some((line) =>
      line.startsWith(" \u00b7 ")));
  check("SkillsTensor shows normal/emergency elements and expected anomaly",
    byId.get("SkillsTensor")!.lines.some((line) =>
      line.startsWith("normal element:"))
    && byId.get("SkillsTensor")!.lines.some((line) =>
      line.startsWith("expected anomaly:"))
    && byId.get("SkillsTensor")!.lines.some((line) =>
      line.startsWith("emergency:")));
  check("IntuitionTensor shows urgency and gate state",
    byId.get("IntuitionTensor")!.lines.some((line) =>
      line.startsWith("urgency:"))
    && byId.get("IntuitionTensor")!.lines.some((line) =>
      line.startsWith("gate:")));
  check("ExecutiveTensor shows X/Y/R/T demands",
    byId.get("ExecutiveTensor")!.lines.some((line) =>
      line.startsWith("X "))
    && byId.get("ExecutiveTensor")!.lines.some((line) =>
      line.startsWith("R ")));
  check("unified monitor reports its source and learning mode",
    finalSnapshot.decision.source === "UnifiedManoeuvreBrain"
    && finalSnapshot.learning.mode === "unified weights"
    && finalSnapshot.decision.mode.includes("manoeuvre"));
  check("decisions advance only on decision windows",
    finalSnapshot.decisionCount === 12
    && monitor.update(plant.aircraft, 235, "level_cruise", 0) === finalSnapshot
    && monitor.update(plant.aircraft, 239, "level_cruise", 0) === finalSnapshot);
  const next = monitor.update(plant.aircraft, 240, "level_cruise", 0);
  check("next decision window produces a new snapshot",
    next !== null && next.decisionCount === 13);
  check("per-tensor activity present and bounded",
    finalSnapshot.tensors.every((tensor) => {
      const value = finalSnapshot.activity[tensor.id];
      return typeof value === "number" && value >= 0 && value <= 1;
    })
    && Object.values(finalSnapshot.activity).some((value) => value > 0));
}

finish("brain-ux-monitor.test");
