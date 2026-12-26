/**
 * Whole-model brain inventory (N = 4, N + 1 = 5), PIC/Student invariant,
 * Drone Attack first-3-pairs originals + copies, AstraMonitor PIC vs
 * Student mapping, early-Done equivalence, Free Flight mission bounds,
 * and scenario menu order.
 */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import {
  DEFAULT_PIC, DEFAULT_SECOND_SEAT, picOptions, secondSeatOptions,
  resolveSeating, resolveSecondSeat, resolveStudentBrain,
  seatingFromLegacy, seatingFromMode,
} from "../src/app/seating.js";
import {
  FREE_FLIGHT_SCENARIO, WAVES_SCENARIO, scenarioOptions,
} from "../src/app/scenario-options.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { WavesShow, droneSeatFor } from "../src/app/waves-show.js";
import {
  PRETRAIN_STUDENTS, PRETRAIN_ELITES,
} from "../src/app/pretrain-orchestrator.js";
import { StudentSession } from "../src/app/pretrain-session.js";
import {
  cloneUnifiedSnapshot, mutateUnifiedSnapshot, weaveUnifiedSnapshots,
  type UnifiedNetworkSnapshot,
} from "../src/brain/learning/unified-network.js";
import {
  getAiBaselineSnapshot, getUnifiedNetwork,
} from "../src/app/weights-store.js";
import {
  FlightSchool, SoloFlight, RUNWAY,
} from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";
import { Vec3 } from "../src/core/vec.js";
import { NumpyPcg64 } from "../src/core/rng.js";
import { RNG0_STATE, RNG0_INC, SYLLABUS } from "../src/learning/school.js";
import { PANEL_HIDE_PX, dragPanelWidth } from "../src/app/panel-layout.js";
import { syncLessonScenario } from "../src/app/scenario-sync.js";
import {
  UNIFIED_TENSOR_SPECS, formatTensorDimensions,
} from "../src/app/unified-tensor-view.js";
import { ASTRA_CUBE_SPOTS } from "../src/app/boot-brain.js";
import {
  DOCUMENTATION_GITHUB_BASE, NODE_DOCUMENTATION_PATHS,
  documentationIndexUrl, documentationPathForNode, documentationUrlForNode,
} from "../src/app/documentation.js";
const fileExists = (path: string): boolean => {
  try {
    readFileSync(path);
    return true;
  } catch {
    return false;
  }
};
import { ARCHITECTURE_NODES } from "../src/app/architecture-graph.js";
import { nodeFieldRows } from "../src/app/architecture-fields.js";

// SYLLABUS re-exported from school for convenience in tests.
const loaded = getUnifiedNetwork();
if (loaded === null) {
  throw new Error("test: unified network weights not loaded");
}
const BASE_MODEL = cloneUnifiedSnapshot(loaded);

function modelWithMarker(value: number): UnifiedNetworkSnapshot {
  const base = cloneUnifiedSnapshot(BASE_MODEL);
  return {
    ...base,
    interoceptiveBiases: base.interoceptiveBiases.map((entry, index) =>
      index === 0 ? value : entry),
  };
}

function markerOf(model: UnifiedNetworkSnapshot): number {
  return model.interoceptiveBiases[0] ?? -1;
}

function bankSample(model: UnifiedNetworkSnapshot): string {
  return JSON.stringify(model.executiveWeights[1] ?? null);
}

function mutateFirstExecutive(model: UnifiedNetworkSnapshot): number {
  for (const mission of model.executiveWeights) {
    for (const element of mission) {
      if (element !== null && element[0] !== undefined) {
        const row = element[0] as number[];
        const before = row[0] ?? 0;
        row[0] = 12345;
        return before;
      }
    }
  }
  return 0;
}

function modelJson(model: UnifiedNetworkSnapshot): string {
  return JSON.stringify(model);
}

section("PIC / Student dropdowns and mapping (PIC always in command)");
{
  check("N = 4 students and 2 elites are configured",
    PRETRAIN_STUDENTS === 4 && PRETRAIN_ELITES === 2);
  const pic4 = picOptions(PRETRAIN_STUDENTS).map((option) => option.label);
  check("PIC options are Player, Instructor, AI, Student 1..4 (6 options)",
    JSON.stringify(pic4)
    === JSON.stringify(["Player", "Instructor", "AI",
      "Student 1", "Student 2", "Student 3", "Student 4"]));
  const secondSeats = secondSeatOptions(PRETRAIN_STUDENTS)
    .map((option) => option.label);
  check("Second Seat options are None, Instructor, Passenger, AI, Student 1..4 (8)",
    JSON.stringify(secondSeats)
    === JSON.stringify(["None", "Instructor", "Passenger", "AI",
      "Student 1", "Student 2", "Student 3", "Student 4"]));
  check("default PIC is Player and default Second Seat is None",
    DEFAULT_PIC === "player" && DEFAULT_SECOND_SEAT === "none"
    && resolveSeating(DEFAULT_PIC, DEFAULT_SECOND_SEAT).mode === "player");

  const pics = ["player", "instructor", "ai",
    "student:1", "student:2", "student:3", "student:4"];
  const studentChoices = ["none", "instructor", "passenger", "ai",
    "student:1", "student:2", "student:3", "student:4"];
  let invariant = true;
  for (const pic of pics) {
    const expectedMode = pic === "player" ? "player"
      : pic === "instructor" ? "instructor" : "ai";
    const expectedPicBrain = pic.startsWith("student:")
      ? Number.parseInt(pic.slice(8), 10) : 0;
    for (const secondSeat of studentChoices) {
      const resolved = resolveSeating(pic, secondSeat);
      if (resolved.mode !== expectedMode
          || resolved.mode.startsWith("both-")
          || resolved.brainIndex !== expectedPicBrain
          || resolved.secondSeatKind !== resolveSecondSeat(secondSeat).kind
          || resolved.secondSeatBrainIndex
            !== resolveSecondSeat(secondSeat).brainIndex) {
        invariant = false;
      }
    }
  }
  check("all PIC × Second Seat combinations depend on PIC only and never use both-*",
    invariant);
  check("Second Seat distinguishes None/Instructor/Passenger/model",
    resolveSecondSeat("none").kind === "none"
    && resolveSecondSeat("instructor").kind === "instructor"
    && resolveSecondSeat("passenger").kind === "passenger"
    && resolveSecondSeat("ai").brainIndex === 0
    && resolveSecondSeat("student:2").brainIndex === 2
    && resolveStudentBrain("none") === null
    && resolveStudentBrain("instructor") === null
    && resolveStudentBrain("passenger") === null);
  check("legacy selection/mode helpers stay mapped onto full-control PIC",
    seatingFromLegacy("ai#2").pic === "student:2"
    && seatingFromLegacy("both-player#1").pic === "player"
    && seatingFromMode("both-guarded").pic === "ai"
    && seatingFromMode("both-suggest").pic === "instructor");
}

section("whole-model copy + GA isolation");
{
  const baseline = getAiBaselineSnapshot();
  check("AI baseline is a whole-model clone of the loaded CSV model",
    baseline !== null && modelJson(baseline) === modelJson(loaded)
    && baseline !== loaded);
  const copy = cloneUnifiedSnapshot(loaded);
  const loadedBefore = modelJson(loaded);
  mutateFirstExecutive(copy);
  (copy.interoceptiveWeights[0] as number[])[0] = 12345;
  (copy.interoceptiveBiases as number[])[0] = 12345;
  (copy.manoeuvreWeights[0] as number[])[0] = 12345;
  (copy.skillsElements[0]![0] as number[])[0] = 12345;
  (copy.skillsExpectedAnomaly[0] as number[])[0] = 12345;
  (copy.skillsEmergency[0] as number[])[0] = 12345;
  (copy.intuitionWeights[0] as number[])[0] = 12345;
  (copy.intuitionBiases as number[])[0] = 12345;
  check("cloneUnifiedSnapshot deep-copies every mutable bank",
    modelJson(loaded) === loadedBefore
    && loaded.interoceptiveWeights[0]![0] !== 12345
    && loaded.interoceptiveBiases[0] !== 12345
    && loaded.manoeuvreWeights[0]![0] !== 12345
    && loaded.skillsElements[0]![0]![0] !== 12345
    && loaded.skillsExpectedAnomaly[0]![0] !== 12345
    && loaded.skillsEmergency[0]![0] !== 12345
    && loaded.intuitionWeights[0]![0] !== 12345
    && loaded.intuitionBiases[0] !== 12345);
  const rng = new NumpyPcg64(RNG0_STATE, RNG0_INC);
  const parentA = modelWithMarker(11);
  const parentB = modelWithMarker(22);
  const child = weaveUnifiedSnapshots(parentA, parentB, rng);
  const mutated = mutateUnifiedSnapshot(parentA, rng);
  check("GA crossover/mutation returns fresh whole-model copies",
    child !== parentA && child !== parentB && mutated !== parentA
    && markerOf(parentA) === 11 && markerOf(parentB) === 22
    && modelJson(parentA) !== modelJson(child)
    && modelJson(parentA) !== modelJson(mutated));

  // Fine-tuning one StudentSession changes only its own whole model.
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const session = new StudentSession(school, ["level_cruise"], 25, {
    id: 1, snapshot: BASE_MODEL, rngState: 42n, rngInc: 99n,
  });
  const beforeStudent = modelJson(session.snapshot());
  const beforeBase = modelJson(BASE_MODEL);
  session.startClass();
  for (let epoch = 0; epoch < 25; epoch++) {
    session.advanceTick(epoch);
  }
  check("pre-training fine-tunes the student whole model only",
    modelJson(session.snapshot()) !== beforeStudent
    && modelJson(BASE_MODEL) === beforeBase);
}

section("FlightSchoolShow: whole-model instances + persistence + PIC/Student");
{
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const baseline = modelWithMarker(10);
  const students = [1, 2, 3, 4].map((n) => modelWithMarker(n));
  const show = new FlightSchoolShow(school, baseline, true, null, students);
  check("five canonical model instances are held (AI + Student 1..4)",
    show.modelCopies.length === 5
    && show.aiModel === baseline
    && show.studentModels.every((model, i) => model === students[i]));
  check("the flight school defaults to PIC Player / Student None",
    show.picValue === "player" && show.studentValue === "none"
    && show.moment.controlsMode === "player"
    && show.picModelSnapshot === null);
  show.setPic("instructor");
  check("changing PIC does not rewrite the Student dropdown",
    show.picValue === "instructor" && show.studentValue === "none"
    && show.moment.controlsMode === "instructor");
  show.setStudentChoice("student:2");
  check("Student selection does not change the PIC mode",
    show.picValue === "instructor" && show.studentValue === "student:2"
    && show.moment.controlsMode === "instructor"
    && show.moment.studentLabel === "Student 2");

  // PIC AI flies AI (instance 0) in full control; Student 2 learns
  // separately while AI stays pristine.
  show.setPic("ai");
  check("PIC AI selects the AI whole model regardless of Student",
    show.moment.controlsMode === "ai"
    && show.picModelSnapshot === show.aiModel
    && show.moment.picLabel === "AI");
  show.flyLesson("level_cruise");
  const aiBefore = modelJson(show.aiModel);
  const student2Before = bankSample(show.studentModels[1]!);
  for (let tick = 0; tick < 60; tick++) show.step();
  check("Student 2's learning updates its own model while PIC AI stays pristine",
    bankSample(show.studentModels[1]!) !== student2Before
    && modelJson(show.aiModel) === aiBefore);
  const lastFrame = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("PIC/Student trace has both lines for PIC AI + Student 2",
    lastFrame !== undefined && lastFrame.pic.length === 4
    && lastFrame.student !== null && lastFrame.student.length === 4);

  // PIC Student 3 flies Student 3's persistent whole-model instance;
  // Student 1 learns separately; Student 3's weights persist across
  // lesson/scenario/restart changes.
  show.setPic("student:3");
  show.setStudentChoice("student:1");
  check("PIC Student 3 selects instance 3 independent of Student 1",
    show.moment.controlsMode === "ai"
    && show.picModelSnapshot === show.studentModels[2]
    && show.moment.picLabel === "Student 3");
  show.flyLesson("level_cruise");
  const student3Ref = show.studentModels[2]!;
  const student3Before = bankSample(student3Ref);
  const student1Before = bankSample(show.studentModels[0]!);
  for (let tick = 0; tick < 60; tick++) show.step();
  check("PIC Student 3 and learning Student 1 both update their own models",
    bankSample(student3Ref) !== student3Before
    && bankSample(show.studentModels[0]!) !== student1Before);
  const student3After = modelJson(student3Ref);
  show.flyLesson("takeoff");
  show.enterFreeFlight();
  show.restartFreeFlight();
  check("Student 3's learned weights persist across scenario/restart changes",
    show.studentModels[2] === student3Ref
    && modelJson(show.studentModels[2]) === student3After);

  // Second Seat None / Passenger hide the orange series.
  show.setPic("player");
  show.setSecondSeat("none");
  show.flyLesson("level_cruise");
  for (let tick = 0; tick < 5; tick++) show.step();
  const noneFrame = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("Second Seat None produces no orange series",
    noneFrame !== undefined && noneFrame.student === null);
  show.setSecondSeat("passenger");
  for (let tick = 0; tick < 5; tick++) show.step();
  const passengerFrame = show.controlTrace.frames[
    show.controlTrace.frames.length - 1];
  check("Second Seat Passenger produces no orange series or band",
    passengerFrame !== undefined && passengerFrame.student === null);
  show.setPic("ai");
  show.setSecondSeat("instructor");
  show.flyLesson("level_cruise");
  for (let tick = 0; tick < 25; tick++) show.step();
  const instructorFrame = show.controlTrace.frames[
    show.controlTrace.frames.length - 1];
  check("Second Seat Instructor plots the deterministic instructor hand",
    instructorFrame !== undefined && instructorFrame.student !== null
    && instructorFrame.student.length === 4
    && show.picModelSnapshot === show.aiModel);
  // AI as Second Seat is comparison-only: instance 0 never learns.
  const aiPristine = modelJson(show.aiModel);
  show.setSecondSeat("ai");
  show.flyLesson("level_cruise");
  for (let tick = 0; tick < 80; tick++) show.step();
  check("Second Seat AI proposes without ever updating instance 0",
    modelJson(show.aiModel) === aiPristine
    && show.controlTrace.frames[show.controlTrace.frames.length - 1]?.student
      !== null);
}

section("early-Done equivalence: PIC AI vs PIC Student 1 trajectories");
{
  const makeShow = (pic: string): FlightSchoolShow => {
    const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
    const baseline = cloneUnifiedSnapshot(BASE_MODEL);
    const students = Array.from({ length: PRETRAIN_STUDENTS },
      () => cloneUnifiedSnapshot(BASE_MODEL));
    const show = new FlightSchoolShow(school, baseline, true, null, students);
    show.setPic(pic);
    show.flyLesson("level_cruise");
    return show;
  };
  const aiShow = makeShow("ai");
  const studentShow = makeShow("student:1");
  let maxDiff = 0;
  for (let tick = 0; tick < 40; tick++) {
    aiShow.step();
    studentShow.step();
    const a = aiShow.controlTrace.frames[aiShow.controlTrace.frames.length - 1];
    const b = studentShow.controlTrace.frames[
      studentShow.controlTrace.frames.length - 1];
    if (a === undefined || b === undefined) continue;
    for (let channel = 0; channel < 4; channel++) {
      maxDiff = Math.max(maxDiff,
        Math.abs((a.pic[channel] ?? 0) - (b.pic[channel] ?? 0)));
    }
  }
  check("PIC AI and PIC Student 1 fly nearly identical early trajectories",
    maxDiff < 0.5);
}

section("scenario dropdown order and default PIC in the page");
{
  const options = scenarioOptions(["takeoff", "level_cruise"]);
  check("scenario order is lessons → Drone Attack → Free Flight",
    options[0]!.value === "takeoff"
    && options[1]!.value === "level_cruise"
    && options[2]!.value === WAVES_SCENARIO
    && options[2]!.label === "Scenario 1: Drone Attack"
    && options[3]!.value === FREE_FLIGHT_SCENARIO
    && options[3]!.label === "Scenario 2: Free Flight");
  const html = readFileSync(new URL("../../index.html", import.meta.url).pathname, "utf8");
  check("index.html has PIC and Second Seat selects with PIC Player default",
    html.includes('id="pic"') && html.includes('id="secondSeat"')
    && html.includes('Second Seat')
    && /<option value="player" selected[^>]*>Player<\/option>/.test(html)
    && /<option value="none" selected[^>]*>None<\/option>/.test(html));
}

section("Drone Attack: pairs, originals for first 3, copies after");
{
  const left0 = droneSeatFor(0, -1, PRETRAIN_STUDENTS);
  const right0 = droneSeatFor(0, 1, PRETRAIN_STUDENTS);
  check("pair 1 seats Instructor (left) + AI (right)",
    left0.pilot === "instructor" && left0.label === "Instructor"
    && left0.controlsMode === "instructor"
    && right0.pilot === "ai" && right0.label === "AI"
    && right0.controlsMode === "ai");
  const pairStudents = (pair: number): string => {
    const left = droneSeatFor(pair, -1, PRETRAIN_STUDENTS);
    const right = droneSeatFor(pair, 1, PRETRAIN_STUDENTS);
    return `${left.studentNumber},${right.studentNumber}`;
  };
  check("later pairs seat (1,2), (3,4), (1,2), (3,4) forever for N=4",
    pairStudents(1) === "1,2"
    && pairStudents(2) === "3,4"
    && pairStudents(3) === "1,2"
    && pairStudents(4) === "3,4");

  const seed = {
    state: "35399562948360463058890781895381311971",
    inc: "87136372517582989555478159403783844777",
  };
  const baseline = modelWithMarker(10);
  const students = [1, 2, 3, 4].map((n) => modelWithMarker(n));
  const waves = new WavesShow(seed, baseline, students);
  const stored = waves.modelSnapshots;
  check("WavesShow stores 5 independent whole-model copies",
    stored.length === 5
    && stored.every((model) => model !== null)
    && stored[0] !== baseline
    && stored[1] !== students[0]);
  // Mutating source models after construction must not touch WavesShow.
  const baseAfter = cloneUnifiedSnapshot(baseline);
  (baseAfter.interoceptiveBiases as number[])[0] = 99;
  check("source mutation after WavesShow construction leaves its models unchanged",
    markerOf(waves.modelSnapshots[0]!) === 10);
  type DroneView = {
    pair: number;
    pilot: {
      extract(): UnifiedNetworkSnapshot;
      inherit(snapshot: UnifiedNetworkSnapshot): void;
    };
    flight: { controlsMode: string };
    entry: { label: string };
    modelSnapshot: UnifiedNetworkSnapshot | null;
    workingModel: UnifiedNetworkSnapshot | null;
  };
  const drones = (waves as unknown as { drones: DroneView[] }).drones;
  check("first pair labels name the seated pilots and modes",
    drones.length === 2
    && drones[0]!.entry.label.includes("Instructor")
    && drones[0]!.flight.controlsMode === "instructor"
    && drones[1]!.entry.label.includes("AI")
    && drones[1]!.flight.controlsMode === "ai");
  check("pair 1 AI uses stored original instance 0 by value, not reference",
    drones[1]!.modelSnapshot === waves.modelSnapshots[0]
    && drones[1]!.pilot.extract() !== waves.modelSnapshots[0]
    && modelJson(drones[1]!.pilot.extract())
      === modelJson(waves.modelSnapshots[0]!));
  // Mutating a drone's working brain leaves stored models/others alone.
  const aiWorkingBefore = modelJson(drones[1]!.pilot.extract());
  drones[1]!.pilot.inherit(modelWithMarker(555));
  check("mutating one drone's brain leaves stored models and neighbours intact",
    markerOf(drones[1]!.pilot.extract()) === 555
    && markerOf(waves.modelSnapshots[0]!) === 10
    && modelJson(waves.modelSnapshots[0]!) === aiWorkingBefore);
  for (let tick = 0; tick < 502; tick++) waves.step();
  const pair1 = drones.filter((drone) => drone.pair === 1);
  check("pair 2 seats original Student 1 + Student 2 models",
    waves.pairCount >= 2 && pair1.length === 2
    && pair1[0]!.modelSnapshot === waves.modelSnapshots[1]
    && pair1[1]!.modelSnapshot === waves.modelSnapshots[2]
    && markerOf(pair1[0]!.pilot.extract()) === 1
    && markerOf(pair1[1]!.pilot.extract()) === 2);
  for (let tick = 0; tick < 502; tick++) waves.step();
  const pair2 = drones.filter((drone) => drone.pair === 2);
  check("pair 3 seats original Student 3 + Student 4 models",
    waves.pairCount >= 3 && pair2.length === 2
    && pair2[0]!.modelSnapshot === waves.modelSnapshots[3]
    && pair2[1]!.modelSnapshot === waves.modelSnapshots[4]
    && markerOf(pair2[0]!.pilot.extract()) === 3
    && markerOf(pair2[1]!.pilot.extract()) === 4);
  for (let tick = 0; tick < 502; tick++) waves.step();
  const pair3 = drones.filter((drone) => drone.pair === 3);
  check("pair 4+ receives fresh copies of the stored originals",
    waves.pairCount >= 4 && pair3.length === 2
    && pair3[0]!.modelSnapshot !== waves.modelSnapshots[1]
    && pair3[1]!.modelSnapshot !== waves.modelSnapshots[2]
    && modelJson(pair3[0]!.modelSnapshot!)
      === modelJson(waves.modelSnapshots[1]!)
    && modelJson(pair3[1]!.modelSnapshot!)
      === modelJson(waves.modelSnapshots[2]!)
    && markerOf(pair3[0]!.pilot.extract()) === 1
    && markerOf(pair3[1]!.pilot.extract()) === 2);
}

section("Free Flight: state machine, bounds, ground tolerance");
{
  const show = FlightSchoolShow.withFreshPolicy();
  show.enterFreeFlight();
  const flightOf = (): SoloFlight =>
    (show as unknown as { flight: SoloFlight }).flight;
  let flight = flightOf();
  let body = flight.aircraft.body;
  const clearBody = (x: number, y: number, z: number,
                     vx: number, vy: number, vz = 0): void => {
    body.position = new Vec3(x, y, z);
    body.velocity = new Vec3(vx, vy, vz);
  };
  check("Free Flight starts on the runway at rest with PIC Player",
    show.moment.lessonName === "free_flight"
    && show.moment.controlsMode === "player"
    && show.moment.flying === true
    && flight.freeFlightState === "runway-roll"
    && flight.freeFlightElapsedSeconds === 0
    && flight.freeFlightCheckpointReached === false
    && Math.abs(body.position.x) < 1e-9
    && Math.abs(body.position.y) < 1e-9
    && Math.abs(body.position.z - SYLLABUS.runwayM) < 1e-6
    && body.velocity.length() < 1e-9);
  for (let tick = 0; tick < 20; tick++) show.step();
  check("early ground contact during takeoff does not trigger landed",
    show.moment.flying === true && show.moment.finished === false
    && flight.freeFlightLanded === false
    && flight.freeFlightState === "runway-roll");
  clearBody(0, 0, SYLLABUS.runwayM, SYLLABUS.rotateMps + 2, 0);
  show.step();
  check("accelerating to rotate speed enters Rotate",
    flight.freeFlightState === "rotate");
  clearBody(0, 0, SYLLABUS.runwayM + 3, SYLLABUS.rotateMps + 2, 0);
  show.step();
  check("liftoff enters ClimbTo1000Ft without the checkpoint yet",
    flight.freeFlightState === "climb-to-1000"
    && flight.freeFlightCheckpointReached === false);
  clearBody(0, 0, SYLLABUS.runwayM, 0, 0);
  for (let tick = 0; tick < 60; tick++) show.step();
  check("landing before the 1000 ft checkpoint does not complete",
    flight.freeFlightLanded === false && show.moment.finished === false
    && flight.freeFlightState === "runway-roll");
  clearBody(0, 0, SYLLABUS.climbToM + 1, 20, 0);
  show.step();
  check("crossing 1000 ft sets the checkpoint and enters AirTime",
    flight.freeFlightCheckpointReached === true
    && flight.freeFlightState === "air-time");
  // Normal climb well past x = 800 m must not trip out-of-bounds.
  clearBody(1200, 0, SYLLABUS.climbToM + 10, 30, 0);
  show.step();
  check("normal climb past 800 m along +X stays in the mission area",
    flight.freeFlightFailed === false
    && flight.freeFlightState === "air-time"
    && show.aircraftEntry.dead === false);
  // Flying ~100 ft above the runway is airborne, not a landing.
  clearBody(100, 0, SYLLABUS.runwayM + 30, 20, 0);
  show.step();
  check("flying near 100 ft above the runway is not treated as landing",
    flight.freeFlightState === "air-time"
    && flight.freeFlightLanded === false);
  // Out-of-bounds ends as a bounded mission (not dead).
  clearBody(9500, 0, SYLLABUS.climbToM + 10, 20, 0);
  show.step();
  check("leaving the 9000 m mission area ends non-dead with narration",
    show.moment.finished === true
    && flight.freeFlightFailed === true
    && flight.freeFlightFailureReason === "out-of-bounds"
    && show.aircraftEntry.dead === false
    && show.moment.narration.includes("left mission area"));

  show.restartFreeFlight();
  flight = flightOf();
  body = flight.aircraft.body;
  check("restart resets Free Flight state, timer, and runway spawn",
    show.moment.finished === false && show.moment.flying === true
    && flight.freeFlightState === "runway-roll"
    && flight.freeFlightElapsedSeconds === 0
    && flight.freeFlightCheckpointReached === false
    && Math.abs(body.position.z - SYLLABUS.runwayM) < 1e-6);
  clearBody(0, 0, SYLLABUS.runwayM, SYLLABUS.rotateMps + 2, 0);
  show.step();
  clearBody(0, 0, SYLLABUS.runwayM + 3, SYLLABUS.rotateMps + 2, 0);
  show.step();
  clearBody(0, 0, SYLLABUS.climbToM + 1, 20, 0);
  show.step();
  clearBody(100, 0, SYLLABUS.runwayM, 10, 0);
  show.step();
  check("runway touchdown alone does not end the flight",
    flight.freeFlightState === "land-on-runway"
    && flight.freeFlightLanded === false
    && show.moment.flying === true);
  let stopped = false;
  for (let tick = 0; tick < 80; tick++) {
    clearBody(100, 0, SYLLABUS.runwayM, 0, 0);
    show.step();
    if (show.moment.finished) {
      stopped = true;
      break;
    }
  }
  check("runway full stop ends safely with velocity zeroed",
    stopped && flight.freeFlightLanded === true
    && flight.freeFlightFailed === false
    && show.aircraftEntry.dead === false
    && show.moment.narration.includes("landed and stopped")
    && show.aircraftEntry.aircraft.body.velocity.length() < 1e-9);
  show.restartFreeFlight();
  flight = flightOf();
  const timed = flight as unknown as { freeFlightElapsed: number };
  timed.freeFlightElapsed = 30 * 60 - 0.005;
  show.step();
  check("the 30-minute mission cap ends in Failed with narration",
    flight.freeFlightFailed === true
    && flight.freeFlightFailureReason === "time-cap"
    && show.moment.finished === true
    && show.moment.narration.includes("30 min time cap")
    && show.aircraftEntry.dead === true);
}


section("panel splitter collapse law + full-screen plots transparency");
{
  check("panels stay visible at 64 px and collapse below 64 px",
    PANEL_HIDE_PX === 64
    && dragPanelWidth(200, -136, 800, false).width === 64
    && dragPanelWidth(200, -136, 800, false).hidden === false
    && dragPanelWidth(200, -137, 800, false).hidden === true
    && dragPanelWidth(200, -137, 800, false).width === 0);
  check("hidden panels need a >64 px reverse pull to reopen and track the pointer",
    dragPanelWidth(0, 64, 800, true).hidden === true
    && dragPanelWidth(0, 65, 800, true).hidden === false
    && dragPanelWidth(0, 65, 800, true).width === 65
    && dragPanelWidth(0, 300, 800, true).width === 300
    && dragPanelWidth(0, 2000, 800, true).width === 800);
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  check("full-screen plots panel is 80% transparent without blur",
    /#app\.fullscreen #leftPanel \{[^}]*background: rgba\(8, 19, 29, 0\.20\);[^}]*backdrop-filter: none;/s.test(css));
  check("collapsed panel classes hide stage and left panel",
    css.includes("#app.map-hidden #stage { display: none; }")
    && css.includes("#app.plots-hidden #leftPanel { display: none; }"));
}

section("scenario dropdown follows auto-advanced lesson");
{
  const show = FlightSchoolShow.withFreshPolicy();
  const first = show.currentScenario();
  show.skipToNextManeuver();
  const second = show.currentScenario();
  let wrapped = false;
  for (let i = 0; i < show.lessonNames.length; i++) {
    show.skipToNextManeuver();
    if (show.currentScenario() === first) wrapped = true;
  }
  check("skipToNextManeuver advances currentScenario and wraps",
    first === "takeoff" && second !== first && wrapped);
  const mainSelect = { value: "takeoff" };
  const fullSelect = { value: "takeoff" };
  const syncState = { scenario: "takeoff" };
  const syncEls = { scenario: mainSelect, fullscreenScenario: fullSelect };
  const changed = syncLessonScenario(syncState, syncEls, second, false);
  check("syncLessonScenario mirrors the school's new lesson into both selects",
    changed && syncState.scenario === second
    && mainSelect.value === second && fullSelect.value === second);
  const wavesState = { scenario: WAVES_SCENARIO };
  const freeState = { scenario: FREE_FLIGHT_SCENARIO };
  const wavesEls = { scenario: { value: WAVES_SCENARIO },
    fullscreenScenario: { value: WAVES_SCENARIO } };
  const freeEls = { scenario: { value: FREE_FLIGHT_SCENARIO },
    fullscreenScenario: { value: FREE_FLIGHT_SCENARIO } };
  check("syncLessonScenario leaves Drone Attack / Free Flight untouched",
    syncLessonScenario(wavesState, wavesEls, "takeoff", true) === false
    && wavesState.scenario === WAVES_SCENARIO
    && syncLessonScenario(freeState, freeEls, "takeoff", true) === false
    && freeState.scenario === FREE_FLIGHT_SCENARIO
    && syncLessonScenario(syncState, syncEls, second, false) === false);
}


section("tensor dimensionality notation (T9)");
{
  check("formatter renders relay/vector/table shapes canonically",
    formatTensorDimensions([4], [3]) === "4\u00d71 -> 3\u00d71"
    && formatTensorDimensions([2, 3], [4, 5, 6])
      === "2\u00d73 -> 4\u00d75\u00d76"
    && formatTensorDimensions([], [32]) === "32\u00d71");
  const tensorSpots = ASTRA_CUBE_SPOTS.filter((spot) =>
    spot.kind === "tensor");
  const labelOf = (id: string): string =>
    tensorSpots.find((spot) => spot.id === id)?.label ?? "";
  check("relay vectors show only their actual stored dimensions (no arrow)",
    labelOf("InertialTensor") === "63\u00d71"
    && labelOf("NavigationTensor") === "32\u00d71"
    && labelOf("ControlsTensor") === "42\u00d71");
  check("all 9 tensor labels show their audited actual dimensions",
    labelOf("InertialTensor") === "63\u00d71"
    && labelOf("NavigationTensor") === "32\u00d71"
    && labelOf("InteroceptiveTensor") === "596\u00d71 -> 5\u00d71"
    && labelOf("ControlsTensor") === "42\u00d71"
    && labelOf("TemporalTensor") === "480\u00d71"
    && labelOf("ManoeuvreTensor") === "21\u00d767"
    && labelOf("IntuitionTensor") === "21\u00d7372 -> 21\u00d71"
    && labelOf("SkillsTensor") === "21\u00d721"
    && labelOf("ExecutiveTensor") === "546\u00d71 -> 4\u00d71");
  check("every tensor label equals the formatter output for its audited axes",
    UNIFIED_TENSOR_SPECS.every((spec) => {
      const spot = tensorSpots.find((entry) => entry.id === spec.id);
      return spot !== undefined
        && spec.dims === formatTensorDimensions(spec.inputAxes, spec.outputAxes)
        && spot.label === spec.dims
        && spot.dims === spec.dims;
    }));
  check("tensor labels have no duplicated dims or ASCII x",
    tensorSpots.every((spot) =>
      !spot.label.includes(" \u00b7 ")
      && !/[a-z]x/i.test(spot.label)
      && spot.label.length > 0));
}


section("diagram description taxonomy (T10)");
{
  const nodeOf = (id: string) =>
    ARCHITECTURE_NODES.find((node) => node.id === id);
  const navFuzzy = nodeOf("FuzzyNavigationTensor.encode()");
  check("FuzzyNavigationTensor.encode shows READINGS/PARAMETERS/OUTPUTS/TRAINING",
    navFuzzy !== undefined
    && (navFuzzy.readings ?? "").startsWith("altitude (1\u00d71), heading (1\u00d71)")
    && (navFuzzy.parameters ?? "").includes("AircraftProfile centres")
    && (navFuzzy.outputs ?? "").startsWith("ReLU fuzzy classes: ALT, HEAD")
    && (navFuzzy.outputs ?? "").includes("32\u00d71")
    && navFuzzy.inputs === undefined
    && navFuzzy.stores === undefined
    && (navFuzzy.training ?? "").startsWith("Deterministic")
    && nodeFieldRows(navFuzzy).map((row) => row.label).join(",")
      === "READINGS,PARAMETERS,OUTPUTS,TRAINING");
  const navTensor = nodeOf("NavigationTensor");
  check("NavigationTensor shows only STORES: ReLU fuzzy classes: ALT, HEAD (32×1)",
    navTensor !== undefined
    && navTensor.stores === "ReLU fuzzy classes: ALT, HEAD (32\u00d71)"
    && navTensor.inputs === undefined
    && navTensor.outputs === undefined
    && navTensor.readings === undefined
    && navTensor.parameters === undefined
    && navTensor.passThrough === undefined
    && nodeFieldRows(navTensor).map((row) => row.label).join(",")
      === "STORES,TRAINING");
  check("relay and derived tensors have no misleading INPUTS row",
    ["InertialTensor", "NavigationTensor", "InteroceptiveTensor",
      "ControlsTensor", "TemporalTensor", "ManoeuvreTensor", "SkillsTensor"]
      .every((id) => nodeOf(id)?.inputs === undefined)
    && ["IntuitionTensor", "ExecutiveTensor"].every((id) =>
      (nodeOf(id)?.inputs ?? "").includes("Tensor")));
  check("nodeFieldRows emits all seven fields in taxonomy order and omits empties",
    nodeFieldRows({
      training: "train", passThrough: "pass", outputs: "out",
      stores: "store", inputs: "in", parameters: "params", readings: "read",
    }).map((row) => row.label).join(",")
      === "READINGS,PARAMETERS,INPUTS,STORES,OUTPUTS,PASS-THROUGH,TRAINING"
    && nodeFieldRows({ outputs: "out", readings: "  " }).length === 1
    && nodeFieldRows({}).length === 0);
  const intuition = nodeOf("IntuitionTensor");
  check("IntuitionTensor shows 21×372 bank, 372 breakdown, urgency and pass-through",
    intuition !== undefined
    && intuition.dims === "21\u00d7372 -> 21\u00d71"
    && (intuition.inputs ?? "").includes("284\u00d71 = 142 current + 142 delta")
    && (intuition.inputs ?? "").includes("SkillsTensor (22\u00d71 = 21 element weights + 1 expected anomaly)")
    && (intuition.inputs ?? "").includes("ManoeuvreTensor (66\u00d71 parameters) = 372\u00d71")
    && (intuition.outputs ?? "").includes("1\u00d71")
    && (intuition.passThrough ?? "").includes("manoeuvreIndex (1\u00d71")
    && (intuition.passThrough ?? "").includes("phaseIndex (1\u00d71")
    && (intuition.passThrough ?? "").includes("headTo (1\u00d71")
    && (intuition.passThrough ?? "").includes("parameters (66\u00d71)")
    && (intuition.parameters ?? "").includes("thresholds")
    && !(intuition.parameters ?? "").includes("expected anomaly")
    && (intuition.training ?? "").startsWith("Learned/evolved"));
  check("every architecture node has honest field rows, training status and cube spots mirror them",
    ARCHITECTURE_NODES.every((node) =>
      nodeFieldRows(node).length > 0
      && (node.training ?? "").length > 0
      && /deterministic|learned|evolved|trained/i.test(node.description)
      && nodeFieldRows(node)
        .filter((row) => row.label !== "TRAINING")
        .every((row) => row.value.includes("\u00d7")))
    && ASTRA_CUBE_SPOTS.every((spot) => {
      const node = nodeOf(spot.id);
      return node !== undefined
        && JSON.stringify(nodeFieldRows(node)) === JSON.stringify(nodeFieldRows(spot));
    }));
}


section("deep-dive documentation and in-app links (T11)");
{
  const repoRoot = new URL("../..", import.meta.url).pathname;
  const docRoot = `${repoRoot}docs/documentation/`;
  const docs = readFileSync(`${docRoot}README.md`, "utf8");
  const headingSlugs = (text: string): Set<string> =>
    new Set([...text.matchAll(/^#{1,6}\s+(.*?)\s*$/gm)].map((match) =>
      match[1]!.toLowerCase().replace(/<[^>]+>/g, "")
        .replace(/[^\p{L}\p{N}\s-]/gu, "").trim().replace(/\s+/g, "-")));
  check("every diagram node maps to an existing documentation page or anchor",
    ASTRA_CUBE_SPOTS.every((spot) => {
      const path = documentationPathForNode(spot.id);
      const hash = path.indexOf("#");
      const filePath = hash >= 0 ? path.slice(0, hash) : path;
      const anchor = hash >= 0 ? path.slice(hash + 1) : null;
      const full = `${docRoot}${filePath}`;
      if (path === "README.md" || !fileExists(full)) return false;
      if (anchor !== null && !headingSlugs(readFileSync(full, "utf8")).has(anchor)) {
        return false;
      }
      return documentationUrlForNode(spot.id)
        === `${DOCUMENTATION_GITHUB_BASE}/${path}`
        && documentationUrlForNode(spot.id).startsWith(
          "https://github.com/Imperfect-Protocol/skynerd-genesis/blob/main/docs/documentation/");
    })
    && Object.keys(NODE_DOCUMENTATION_PATHS).length
      >= ASTRA_CUBE_SPOTS.length);
  check("README links all 11 chapters and they exist",
    Array.from({ length: 11 }, (_, i) => {
      const prefix = String(i + 1).padStart(2, "0");
      const direct = docs.match(new RegExp(
        `\\(${prefix}-[a-z0-9-]+\\.md\\)`));
      if (direct !== null) {
        return fileExists(`${docRoot}${direct[0].slice(1, -1)}`);
      }
      const dir = docs.match(new RegExp(
        `\\(${prefix}-[a-z0-9-]+/README\\.md\\)`));
      return dir !== null
        && fileExists(`${docRoot}${dir[0].slice(1, -1)}`);
    }).every(Boolean)
    && documentationIndexUrl()
      === `${DOCUMENTATION_GITHUB_BASE}/README.md`);
  check("documentation tree includes chapters, per-tensor/fuzzy/ML pages, glossary and review",
    fileExists(`${docRoot}glossary.md`)
    && fileExists(`${docRoot}REVIEW_CHECKLIST.md`)
    && fileExists(`${docRoot}CONTRIBUTING.md`)
    && ["inertial-tensor.md", "navigation-tensor.md", "interoceptive-tensor.md",
      "controls-tensor.md", "temporal-tensor.md", "manoeuvre-tensor.md",
      "intuition-tensor.md", "skills-tensor.md", "executive-tensor.md"]
      .every((name) => fileExists(`${docRoot}07-tensors-and-fuzzy-components/${name}`))
    && ["fuzzy-inertial-encoder.md", "fuzzy-navigation-encoder.md",
      "fuzzy-interoceptive-encoder.md", "fuzzy-controls-encoder.md",
      "fuzzy-feature-builder-encode.md", "fuzzy-feature-builder-current.md",
      "fuzzy-feature-builder-temporal-delta.md",
      "fuzzy-feature-builder-goal-delta.md",
      "fuzzy-feature-builder-context.md",
      "fuzzy-feature-builder-intuition-base.md", "plan-executor.md",
      "manoeuvre-parameter-space.md", "spec-providers.md"]
      .every((name) => fileExists(`${docRoot}07-tensors-and-fuzzy-components/${name}`))
    && ["executive-tensor.md", "interoceptive-tensor.md", "intuition-tensor.md",
      "skills-tensor.md", "manoeuvre-tensor.md", "inertial-tensor.md",
      "navigation-tensor.md", "controls-tensor.md", "temporal-tensor.md"]
      .every((name) => fileExists(`${docRoot}08-machine-learning/${name}`)));
  const html = readFileSync(`${repoRoot}index.html`, "utf8");
  const bootSource = readFileSync(`${repoRoot}src/app/boot-brain.ts`, "utf8");
  const css = readFileSync(`${repoRoot}web/style.css`, "utf8");
  check("boot header has Documentation link and info panel renders Read documentation",
    html.includes('id="bootDocs"')
    && html.includes(`${DOCUMENTATION_GITHUB_BASE}/README.md`)
    && /id="bootDocs"[^>]*target="_blank"[^>]*rel="noopener noreferrer"/.test(html)
    && bootSource.includes("documentationUrlForNode(spot.id)")
    && bootSource.includes("Read documentation")
    && bootSource.includes('target="_blank" rel="noopener noreferrer"')
    && css.includes(".bi-doc-link")
    && css.includes(".boot-doc-link"));
  check("documentation checker script and dictionary exist",
    fileExists(`${repoRoot}tools/docs-check.mjs`)
    && fileExists(`${repoRoot}tools/docs-dictionary.txt`));
}

finish("nexus-medium.test");
