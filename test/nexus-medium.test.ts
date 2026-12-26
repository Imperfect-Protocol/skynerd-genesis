/**
 * PIC/Student selection, N = 4 brain inventory, Drone Attack side-by-side
 * seating + two-level per-drone copies, Free Flight mission state machine
 * (runway roll -> rotate -> 1000 ft checkpoint -> air time -> runway
 * landing -> full stop / failed states), and scenario menu order.
 */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import {
  DEFAULT_PIC, DEFAULT_STUDENT, picOptions, studentOptions,
  resolveSeating, seatingFromLegacy, seatingFromMode,
} from "../src/app/seating.js";
import {
  FREE_FLIGHT_SCENARIO, WAVES_SCENARIO, scenarioOptions,
} from "../src/app/scenario-options.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { WavesShow, droneSeatFor } from "../src/app/waves-show.js";
import {
  PRETRAIN_STUDENTS, PRETRAIN_ELITES,
} from "../src/app/pretrain-orchestrator.js";
import {
  FlightSchool, SoloFlight, SYLLABUS, RUNWAY,
} from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";
import { ServoPolicy, type BrainSnapshot } from "../src/learning/servo-tensor.js";
import { Vec3 } from "../src/core/vec.js";

function brainWithMarker(key: number, value: number): ServoPolicy {
  const policy = new ServoPolicy();
  const snapshot = policy.snapshot();
  snapshot.location.values.set(key, Float32Array.of(value, value, value, value, value));
  snapshot.location.epochs.set(key, Int32Array.of(1, 1, 1, 1, 1));
  policy.restore(snapshot);
  return policy;
}

function markerOf(snapshot: BrainSnapshot, key: number): number {
  return snapshot.location.values.get(key)?.[0] ?? -1;
}

section("PIC / Student dropdowns and mapping");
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
  check("Player/Instructor/AI/Student mapping preserves control roles",
    resolveSeating("player", "none").mode === "player"
    && resolveSeating("instructor", "none").mode === "instructor"
    && resolveSeating("ai", "none").mode === "ai"
    && resolveSeating("ai", "none").brainIndex === 0
    && resolveSeating("student:4", "none").mode === "ai"
    && resolveSeating("student:4", "none").brainIndex === 4
    && resolveSeating("instructor", "student:2").mode === "both-suggest"
    && resolveSeating("instructor", "student:2").brainIndex === 2
    && resolveSeating("player", "student:2").mode === "both-player"
    && resolveSeating("ai", "student:2").mode === "both-guarded");
  check("legacy mode#i selection maps onto the two dropdowns",
    JSON.stringify(seatingFromLegacy("both-player#1"))
      === JSON.stringify({ pic: "player", student: "student:1" })
    && JSON.stringify(seatingFromLegacy("ai#2"))
      === JSON.stringify({ pic: "student:2", student: "none" }));
  check("mode → dropdown sync keeps the selected Drone Attack role",
    seatingFromMode("instructor").pic === "instructor"
    && seatingFromMode("ai").pic === "ai"
    && seatingFromMode("both-suggest").student === "ai");

  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const baseline = brainWithMarker(1000, 10);
  const students = [1, 2, 3, 4].map((n) =>
    brainWithMarker(2000 + n, n));
  const show = new FlightSchoolShow(school, baseline, true, null, students);
  check("the flight school defaults to PIC Player / Student None",
    show.picValue === "player" && show.studentValue === "none"
    && show.moment.controlsMode === "player");
  show.setPic("instructor");
  check("changing PIC does not rewrite the Student dropdown",
    show.picValue === "instructor" && show.studentValue === "none"
    && show.moment.controlsMode === "instructor");
  show.setStudentChoice("student:2");
  check("Student 2 selection swaps in Student 2's independent brain",
    show.picValue === "instructor" && show.studentValue === "student:2"
    && show.moment.controlsMode === "both-suggest"
    && markerOf(show.student.extract(), 2002) === 2
    && markerOf(show.student.extract(), 1000) === -1);
  show.setStudentChoice("none");
  check("Student None returns to the trained-weights AI baseline brain",
    markerOf(show.student.extract(), 1000) === 10
    && markerOf(show.student.extract(), 2002) === -1);
  show.setPic("student:3");
  check("PIC Student 3 flies Student 3's brain",
    show.picValue === "student:3" && show.moment.controlsMode === "ai"
    && markerOf(show.student.extract(), 2003) === 3);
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

section("Drone Attack default seating and per-drone brain copies");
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
    && pairStudents(4) === "3,4"
    && droneSeatFor(3, -1, PRETRAIN_STUDENTS).label === "Student 1");

  const seed = {
    state: "35399562948360463058890781895381311971",
    inc: "87136372517582989555478159403783844777",
  };
  const baseline = brainWithMarker(1000, 10);
  const students = [1, 2, 3, 4].map((n) =>
    brainWithMarker(2000 + n, n));
  const waves = new WavesShow(seed, baseline, students);
  type DroneView = {
    pair: number;
    pilot: {
      extract(): BrainSnapshot;
      inherit(snapshot: BrainSnapshot): void;
    };
    flight: { controlsMode: string };
    entry: { label: string };
  };
  const drones = (waves as unknown as { drones: DroneView[] }).drones;
  check("first pair labels name the seated pilots and modes",
    drones.length === 2
    && drones[0]!.entry.label.includes("Instructor")
    && drones[0]!.flight.controlsMode === "instructor"
    && drones[1]!.entry.label.includes("AI")
    && drones[1]!.flight.controlsMode === "ai");
  check("the AI seat receives an independent copy of the AI model copy",
    markerOf(drones[1]!.pilot.extract(), 1000) === 10);
  // Mutating source models after WavesShow construction must not touch
  // the model snapshots or the spawned drones.
  baseline.restore(brainWithMarker(1000, 99).snapshot());
  students[0]!.restore(brainWithMarker(2001, 77).snapshot());
  check("source model mutation leaves the spawned AI drone unchanged",
    markerOf(drones[1]!.pilot.extract(), 1000) === 10);
  // Mutating one drone's brain must not affect another drone or models.
  drones[1]!.pilot.inherit(brainWithMarker(1000, 555).snapshot());
  check("mutating one drone's brain leaves its neighbours unchanged",
    markerOf(drones[0]!.pilot.extract(), 1000) === -1
    && markerOf(drones[1]!.pilot.extract(), 1000) === 555);
  for (let tick = 0; tick < 502; tick++) {
    waves.step();
  }
  const pair1 = drones.filter((drone) => drone.pair === 1);
  check("the second pair seats Student 1 (left) + Student 2 (right)",
    waves.pairCount >= 2 && pair1.length === 2
    && pair1[0]!.entry.label.includes("Student 1")
    && pair1[0]!.flight.controlsMode === "ai"
    && pair1[1]!.entry.label.includes("Student 2")
    && pair1[1]!.flight.controlsMode === "ai");
  check("Student 1/2 drones receive fresh copies of their seated models",
    markerOf(pair1[0]!.pilot.extract(), 2001) === 1
    && markerOf(pair1[1]!.pilot.extract(), 2002) === 2);
  for (let tick = 0; tick < 502; tick++) {
    waves.step();
  }
  const pair2 = drones.filter((drone) => drone.pair === 2);
  check("the third pair seats Student 3 (left) + Student 4 (right)",
    waves.pairCount >= 3 && pair2.length === 2
    && pair2[0]!.entry.label.includes("Student 3")
    && pair2[1]!.entry.label.includes("Student 4")
    && markerOf(pair2[0]!.pilot.extract(), 2003) === 3
    && markerOf(pair2[1]!.pilot.extract(), 2004) === 4);
  for (let tick = 0; tick < 502; tick++) {
    waves.step();
  }
  const pair3 = drones.filter((drone) => drone.pair === 3);
  check("the fourth pair repeats fresh copies of Student 1 + Student 2",
    waves.pairCount >= 4 && pair3.length === 2
    && pair3[0]!.entry.label.includes("Student 1")
    && pair3[1]!.entry.label.includes("Student 2")
    && markerOf(pair3[0]!.pilot.extract(), 2001) === 1
    && markerOf(pair3[1]!.pilot.extract(), 2002) === 2
    && pair3[0]!.pilot.extract() !== pair1[0]!.pilot.extract());
}

section("Free Flight: runway roll → rotate → 1000 ft → runway landing → stop");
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
  // Sitting on the runway during takeoff is never "landed".
  for (let tick = 0; tick < 20; tick++) {
    show.step();
  }
  check("early ground contact during takeoff does not trigger landed",
    show.moment.flying === true && show.moment.finished === false
    && flight.freeFlightLanded === false
    && flight.freeFlightState === "runway-roll");

  // Accelerate to rotate speed, rotate, and lift off.
  clearBody(0, 0, SYLLABUS.runwayM, SYLLABUS.rotateMps + 2, 0);
  show.step();
  check("accelerating to rotate speed enters Rotate",
    flight.freeFlightState === "rotate");
  clearBody(0, 0, SYLLABUS.runwayM + 3, SYLLABUS.rotateMps + 2, 0);
  show.step();
  check("liftoff enters ClimbTo1000Ft without the checkpoint yet",
    flight.freeFlightState === "climb-to-1000"
    && flight.freeFlightCheckpointReached === false);

  // Landing before the 1000 ft checkpoint does not complete the mission.
  clearBody(0, 0, SYLLABUS.runwayM, 0, 0);
  for (let tick = 0; tick < 60; tick++) {
    show.step();
  }
  check("landing before the 1000 ft checkpoint does not complete",
    flight.freeFlightLanded === false && show.moment.finished === false
    && flight.freeFlightState === "runway-roll");

  // Climb through 1000 ft -> AirTime checkpoint.
  clearBody(0, 0, SYLLABUS.climbToM + 1, 20, 0);
  show.step();
  check("crossing 1000 ft sets the checkpoint and enters AirTime",
    flight.freeFlightCheckpointReached === true
    && flight.freeFlightState === "air-time"
    && show.moment.flying === true);

  // Off-runway touchdown fails the mission instead of completing it.
  clearBody(0, RUNWAY.half + 80, SYLLABUS.runwayM, 0, 0);
  show.step();
  check("off-runway touchdown fails and does not complete the mission",
    show.moment.finished === true
    && show.moment.flying === false
    && flight.freeFlightLanded === false
    && flight.freeFlightFailed === true
    && flight.freeFlightFailureReason === "crashed"
    && show.aircraftEntry.dead === true
    && show.moment.narration.includes("crashed"));

  // Restart resets state, timer, and position to the runway.
  show.restartFreeFlight();
  flight = flightOf();
  body = flight.aircraft.body;
  check("restart resets Free Flight state, timer, and runway spawn",
    show.moment.finished === false && show.moment.flying === true
    && flight.freeFlightState === "runway-roll"
    && flight.freeFlightElapsedSeconds === 0
    && flight.freeFlightCheckpointReached === false
    && Math.abs(body.position.z - SYLLABUS.runwayM) < 1e-6
    && body.velocity.length() < 1e-9);

  // Go around the state machine to AirTime, then land on the runway.
  clearBody(0, 0, SYLLABUS.runwayM, SYLLABUS.rotateMps + 2, 0);
  show.step();
  clearBody(0, 0, SYLLABUS.runwayM + 3, SYLLABUS.rotateMps + 2, 0);
  show.step();
  clearBody(0, 0, SYLLABUS.climbToM + 1, 20, 0);
  show.step();
  check("checkpoint reached again before landing",
    flight.freeFlightState === "air-time"
    && flight.freeFlightCheckpointReached === true);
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
  for (let tick = 0; tick < 400; tick++) {
    show.step();
  }
  check("Free Flight does not auto-advance after landing",
    show.moment.lessonName === "free_flight"
    && show.moment.finished === true);

  // The 30-minute mission cap fails with explicit narration.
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
