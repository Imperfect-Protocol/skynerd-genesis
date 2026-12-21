/**
 * UX monitor test: the read-only AstraMonitor feeds the AI State table
 * with ALL new brain tensors during flight, at the decision cadence,
 * without writing to the aircraft or changing control outputs.
 */
import { check, section, finish } from "./harness.js";
import { AstraMonitor } from "../src/app/astra-monitor.js";
import { ASTRA_CUBE_SPOTS } from "../src/app/boot-brain.js";
import { SimulatorPlant, TRIM_COMMAND }
  from "../src/brain/adapters/simulator-adapter.js";
import { episodeId } from "../src/brain/core/ids.js";
import { DEFAULT_TENSOR_MAP, tensorShapeText }
  from "../src/brain/tensors/tensor-map.js";

const EXPECTED_TENSORS = [
  "MissionTensor", "IntuitionTensor", "LocationTensor", "FlightTensor",
  "EnergyTensor", "ControlsTensor", "ManeuverTensor", "ServoTensor",
  "ActuatorFeedbackTensor", "ErrorTensor",
];
const BOOT_TENSORS = DEFAULT_TENSOR_MAP.config.tensors.map((t) => t.id);

section("boot dialog brain view reflects the loaded tensor map");
{
  check("boot brain layout has one cube per configured tensor",
    ASTRA_CUBE_SPOTS.length === BOOT_TENSORS.length
    && BOOT_TENSORS.every((id) =>
      ASTRA_CUBE_SPOTS.some((spot) => spot.id === id)));
  check("every boot cube shows its configured tensor shape",
    ASTRA_CUBE_SPOTS.every((spot) =>
      spot.dims === tensorShapeText(
        DEFAULT_TENSOR_MAP.tensors[spot.id].axisSizes)));
}

section("AstraMonitor shows every tensor live without touching controls");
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
    snapshot = monitor.update(plant.aircraft, tick);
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
  check("all ten Astra tensors present in the table snapshot",
    finalSnapshot.tensors.length === EXPECTED_TENSORS.length
    && EXPECTED_TENSORS.every((id, i) => finalSnapshot.tensors[i].id === id));
  check("every tensor has live axis lines and a preserved shape",
    finalSnapshot.tensors.every((tensor) => tensor.lines.length > 0
      && tensor.shape.includes("->")));
  const byId = new Map(finalSnapshot.tensors.map((t) => [t.id, t]));
  check("MissionTensor shows navigate mode",
    byId.get("MissionTensor")!.lines.some((line) =>
      line.startsWith("MissionMode: navigate")));
  check("FlightTensor shows attitude classes",
    byId.get("FlightTensor")!.lines.some((line) =>
      line.startsWith("PitchClass:")));
  check("EnergyTensor stall margin populated via labelled synthetic AoA",
    byId.get("EnergyTensor")!.lines.some((line) =>
      line.startsWith("StallMargin:") && !line.includes("unknown")));
  check("ManeuverTensor shows pattern and phase",
    byId.get("ManeuverTensor")!.lines.some((line) =>
      line.startsWith("ManeuverPattern:"))
    && byId.get("ManeuverTensor")!.lines.some((line) =>
      line.startsWith("PatternPhase:")));
  check("ControlsTensor honestly reports unknown force channels",
    byId.get("ControlsTensor")!.lines.some((line) =>
      line.includes("unknown")));
  check("ServoTensor shows bounded demands",
    byId.get("ServoTensor")!.lines.some((line) =>
      line.startsWith("PowerDemand:")));
  check("ActuatorFeedbackTensor and ErrorTensor populated",
    byId.get("ActuatorFeedbackTensor")!.lines.some((line) =>
      line.startsWith("CommandTracking:"))
    && byId.get("ErrorTensor")!.lines.some((line) =>
      line.startsWith("AltitudeError:")));
  check("arbiter decision and shadow learning visible",
    finalSnapshot.decision.source.length > 0
    && finalSnapshot.decision.reason.length > 0
    && finalSnapshot.learning.mode === "shadow"
    && finalSnapshot.learning.proposed >= 0);
  check("decisions advance only on decision windows",
    finalSnapshot.decisionCount === 12
    && monitor.update(plant.aircraft, 235) === finalSnapshot
    && monitor.update(plant.aircraft, 239) === finalSnapshot);
  const next = monitor.update(plant.aircraft, 240);
  check("next decision window produces a new snapshot",
    next !== null && next.decisionCount === 13);
  check("per-tensor activity EMA present and bounded",
    finalSnapshot.tensors.every((tensor) => {
      const value = finalSnapshot.activity[tensor.id];
      return typeof value === "number" && value >= 0 && value <= 1;
    })
    && Object.values(finalSnapshot.activity).some((value) => value > 0));
}

finish("brain-ux-monitor.test");
