/**
 * Whole-model brain inventory (N = 4, N + 1 = 5), PIC/Student invariant,
 * Drone Attack first-3-pairs originals + copies, AstraMonitor PIC vs
 * Student mapping, early-Done equivalence, Free Flight mission bounds,
 * and scenario menu order.
 */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import {
  DEFAULT_PIC, DEFAULT_STUDENT, picOptions, studentOptions,
  resolveSeating, resolveStudentBrain, seatingFromLegacy, seatingFromMode,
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
  const student4 = studentOptions(PRETRAIN_STUDENTS)
    .map((option) => option.label);
  check("Student options are None, AI, Student 1..4 (6 options)",
    JSON.stringify(student4)
    === JSON.stringify(["None", "AI", "Student 1", "Student 2",
      "Student 3", "Student 4"]));
  check("default PIC is Player and default Student is None",
    DEFAULT_PIC === "player" && DEFAULT_STUDENT === "none"
    && resolveSeating(DEFAULT_PIC, DEFAULT_STUDENT).mode === "player");

  const pics = ["player", "instructor", "ai",
    "student:1", "student:2", "student:3", "student:4"];
  const studentChoices = ["none", "ai", "student:1", "student:2",
    "student:3", "student:4"];
  let invariant = true;
  for (const pic of pics) {
    const expectedMode = pic === "player" ? "player"
      : pic === "instructor" ? "instructor" : "ai";
    const expectedPicBrain = pic.startsWith("student:")
      ? Number.parseInt(pic.slice(8), 10) : 0;
    for (const student of studentChoices) {
      const resolved = resolveSeating(pic, student);
      if (resolved.mode !== expectedMode
          || resolved.mode.startsWith("both-")
          || resolved.brainIndex !== expectedPicBrain
          || resolved.studentBrainIndex !== resolveStudentBrain(student)) {
        invariant = false;
      }
    }
  }
  check("all PIC × Student combinations depend on PIC only and never use both-*",
    invariant);
  check("Student dropdown selects a separate learning brain (None=null)",
    resolveStudentBrain("none") === null
    && resolveStudentBrain("ai") === 0
    && resolveStudentBrain("student:2") === 2);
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

  // Student = None hides the Student series.
  show.setPic("player");
  show.setStudentChoice("none");
  show.flyLesson("level_cruise");
  for (let tick = 0; tick < 5; tick++) show.step();
  const noneFrame = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("Student = None produces no orange series",
    noneFrame !== undefined && noneFrame.student === null);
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
  check("index.html has independent PIC and Student selects with PIC Player default",
    html.includes('id="pic"') && html.includes('id="student"')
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

finish("nexus-medium.test");
