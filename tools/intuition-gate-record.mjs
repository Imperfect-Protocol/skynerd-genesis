/** Train the Intuition gate network from instructor spin/stall flights.
 *
 * The network learns three continuous gate signals from EnergyTensor +
 * flight state + mission waypoint/phase context:
 *   expectedAnomaly, spinEstablished, spinCleared
 *
 * Labels come from the instructor's demonstrated phase sequence. The
 * runtime waypoint script consumes only the trained network outputs.
 *
 * Usage:
 *   node tools/intuition-gate-record.mjs
 */
import { register } from "node:module";
import { writeFileSync } from "node:fs";
register("./graphics-loader.mjs", import.meta.url);

const {
  buildIntuitionGateFeatures, INTUITION_GATE_CONTEXT_COUNT,
  INTUITION_GATE_INPUT_SIZE, INTUITION_GATE_OUTPUT_SIZE,
  SPIN_LEFT_WAYPOINTS,
} = await import("../build/src/app/recovery-mission.js");
const { makeSchool } = await import("../build/src/app/boot-curriculum.js");
const {
  ELEMENT_VOCABULARY, InstructorTwin, SCHOOL_DT, wrapPi,
} = await import("../build/src/learning/school.js");
const { EnergyTensor } = await import("../build/src/brain/tensors/energy.js");
const { DEFAULT_PROFILE } = await import("../build/src/brain/config/profile.js");
const { observeAircraft } = await import("../build/src/brain/adapters/simulator-adapter.js");
const { episodeId, frameId } = await import("../build/src/brain/core/ids.js");
const { PatternPolicy } = await import("../build/src/brain/learning/pattern-policy.js");
const { serializePatternPolicyCsv } =
  await import("../build/src/brain/learning/pattern-policy-csv.js");

const INTENTIONAL_ENTRY = new Set([
  "stall entry", "wait", "break", "drop wing", "spin",
]);
const NORTH = Math.PI / 2;
const WEST = Math.PI;
function waypointMission(waypoint, heading) {
  if (waypoint === "cause_spin") {
    return { headingDelta: 0.0, altitudeDelta: 0.0,
      vsDelta: 0.0, speedDelta: 0.0 };
  }
  const target = waypoint === "fly_west" ? WEST : NORTH;
  return {
    headingDelta: wrapPi(target - heading),
    altitudeDelta: 0.0,
    vsDelta: 0.0,
    speedDelta: 0.0,
  };
}

const school = makeSchool();
const lessons = ["spin_recovery_left", "spin_recovery_right", "stall_recovery"];
const states = [];

for (const lessonName of lessons) {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`unknown lesson: ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const spinLesson = lessonName.startsWith("spin_");
  let lastPhase = "";
  let ticks = 0;
  for (let tick = 0; tick < 20000 && twin.flying; tick++) {
    const phase = twin.cursor.current;
    const readings = twin.cursor.readings(twin.aircraft.body);
    const frame = observeAircraft(twin.aircraft, school.world,
      episodeId(`gate-${lessonName}`), frameId(`gate-${lessonName}-${tick}`),
      tick, SCHOOL_DT, { syntheticAerodynamicChannels: true });
    const energyFrame = energy.observe(frame,
      frameId(`gate-${lessonName}-${tick}:energy`));
    const spinEstablished = spinLesson
      && (phase.name === "spin"
        || (phase.name === "opposite rudder"
          && Math.abs(readings.rateR) > 0.1));
    const recoveryPhase = phase.name === "opposite rudder"
      || phase.name === "dive" || phase.name === "push"
      || phase.name === "climb" || phase.name === "level off";
    const spinCleared = !spinEstablished && recoveryPhase;
    if (tick === 0 || phase.name !== lastPhase || tick % 10 === 0) {
      states.push({
        frame,
        energy: energyFrame,
        phaseId: phase.elementId,
        phaseName: phase.name,
        spinEstablished: spinEstablished ? 1.0 : 0.0,
        spinCleared: spinCleared ? 1.0 : 0.0,
      });
      ticks += 1;
    }
    lastPhase = phase.name;
    twin.observe();
    if (!twin.step(school)) {
      break;
    }
  }
  console.log(lessonName, "states", ticks);
}

const entries = [];
for (const state of states) {
  const heading = state.frame.get("heading")?.value ?? 0.0;
  for (let waypoint = 0; waypoint < SPIN_LEFT_WAYPOINTS.length; waypoint++) {
    const mission = waypointMission(SPIN_LEFT_WAYPOINTS[waypoint], heading);
    const waypointName = SPIN_LEFT_WAYPOINTS[waypoint];
    const recoveryWaypoint = waypointName === "recover_spin"
      || waypointName === "reach_3000" || waypointName === "fly_west";
    entries.push({
      features: buildIntuitionGateFeatures({
        frame: state.frame,
        energy: state.energy,
        mission,
        context: { waypoint },
      }),
      elementId: waypoint,
      target: [
        waypointName === "cause_spin" ? 1.0 : 0.0,
        state.spinEstablished,
        recoveryWaypoint ? state.spinCleared : 0.0,
      ],
    });
  }
  for (let phaseId = 0; phaseId < ELEMENT_VOCABULARY.length; phaseId++) {
    const mission = { headingDelta: 0, altitudeDelta: 0,
      vsDelta: 0, speedDelta: 0 };
    entries.push({
      features: buildIntuitionGateFeatures({
        frame: state.frame,
        energy: state.energy,
        mission,
        context: { phaseId },
      }),
      elementId: SPIN_LEFT_WAYPOINTS.length + phaseId,
      target: [
        INTENTIONAL_ENTRY.has(ELEMENT_VOCABULARY[phaseId]) ? 1.0 : 0.0,
        state.spinEstablished,
        state.spinCleared,
      ],
    });
  }
}

console.log("entries", entries.length,
  "inputSize", INTUITION_GATE_INPUT_SIZE,
  "outputSize", INTUITION_GATE_OUTPUT_SIZE);

const policy = new PatternPolicy(INTUITION_GATE_INPUT_SIZE,
  INTUITION_GATE_OUTPUT_SIZE, INTUITION_GATE_CONTEXT_COUNT, 9101);
const t0 = Date.now();
policy.fitLeastSquares(entries, 1e-6);
console.log("trained in", Date.now() - t0, "ms");

const sumAbs = new Array(INTUITION_GATE_OUTPUT_SIZE).fill(0);
const maxAbs = new Array(INTUITION_GATE_OUTPUT_SIZE).fill(0);
let correct = 0;
for (const entry of entries) {
  const predicted = policy.predict(entry.features, entry.elementId);
  let allCorrect = true;
  for (let output = 0; output < INTUITION_GATE_OUTPUT_SIZE; output++) {
    const error = Math.abs(predicted[output] - entry.target[output]);
    sumAbs[output] += error;
    if (error > maxAbs[output]) {
      maxAbs[output] = error;
    }
    if ((predicted[output] >= 0.5 ? 1 : 0)
        !== (entry.target[output] >= 0.5 ? 1 : 0)) {
      allCorrect = false;
    }
  }
  if (allCorrect) {
    correct += 1;
  }
}
console.log("fit mean abs", sumAbs.map((sum) => +(sum / entries.length).toFixed(5)));
console.log("fit max abs", maxAbs.map((value) => +value.toFixed(5)));
console.log("fit all-output accuracy", (correct / entries.length).toFixed(5));

const csv = serializePatternPolicyCsv(policy.snapshot(), {
  name: "spin-left-intuition-gate",
  featureCount: INTUITION_GATE_INPUT_SIZE,
});
writeFileSync("weights/spin-left-intuition-gate.csv", csv);
console.log("wrote weights/spin-left-intuition-gate.csv");
