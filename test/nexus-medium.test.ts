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
  FREE_FLIGHT_1500_SCENARIO, FREE_FLIGHT_SCENARIO, WAVES_SCENARIO,
  scenarioOptions,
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
  CruiseElement, DECISION_EVERY, DEFAULT_WAYPOINT_TIMEOUT_S, DemoFlight,
  ExamFlight, FlightElement, FlightSchool, GoalChecks, GoalTrace,
  InstructorTwin, LEVEL_FLIGHT_TOLERANCES, LEVEL_HOLD_SAMPLES, Lesson,
  LevelOffElement, RollOutElement, RUNWAY, SettleElement, SoloFlight,
  type ElementName, type PatternBrain, type PhaseReadings,
} from "../src/learning/school.js";
import { ServoPolicy } from "../src/learning/servo-tensor.js";
import type { MissionFlight } from "../src/learning/mission.js";
import type { SceneAircraft } from "../src/app/scene.js";
import {
  blocksPlayerKeys, isEditableTarget,
} from "../src/app/keyboard-focus.js";
import {
  EpisodeOutcome, FlightInstruments, classifyOutcome,
} from "../src/learning/instruments.js";
import { LandscapeCollision } from "../src/app/landscape-collision.js";
import { World } from "../src/core/world.js";
import { TRIM_COMMAND, TRIM_SPEED } from "../src/learning/flight.js";
import { Vec3 } from "../src/core/vec.js";
import { NumpyPcg64 } from "../src/core/rng.js";
import { RNG0_STATE, RNG0_INC, SYLLABUS } from "../src/learning/school.js";
import { PANEL_HIDE_PX, dragPanelWidth } from "../src/app/panel-layout.js";
import { syncLessonScenario } from "../src/app/scenario-sync.js";
import {
  MOOD_DEFAULT_FLARE, SCENARIO_TIME_OF_DAY, resolveSeatingDefaults,
  scenarioDefaultsFor,
} from "../src/app/scenario-defaults.js";
import {
  UNIFIED_TENSOR_SPECS, formatTensorDimensions,
} from "../src/app/unified-tensor-view.js";
import { ASTRA_CUBE_SPOTS } from "../src/app/boot-brain.js";
import {
  PlayerInput, PlayerOverlay, PlayerPilot, playerInput,
} from "../src/learning/player-pilot.js";
import {
  buildCorrectionExport, correctionFilename, correctionsCsv, snapshotHash,
} from "../src/app/correction-recorder.js";
import { parseCsv } from "./csv-helper.js";
import { RigidBody } from "../src/physics/rigid-body.js";
import { SurfacesState } from "../src/physics/surfaces.js";
import { GustField, CALM_WIND_SCENARIO } from "../src/physics/gusts.js";
import { SURFACE_LIMITS } from "../src/physics/surfaces.js";
import type { PilotSighting } from "../src/learning/pilot-contracts.js";
import {
  windScenarioForCondition, conditionsForLesson,
} from "../src/learning/training-scenarios.js";
import {
  CONTROL_TOWER_BOXES, buildControlTowerFaces,
} from "../src/app/cockpit.js";
import {
  BIG_GHOST_RING_FRACTION, ExposureEma, FLARE_ANGULAR, FLARE_ASPECT,
  FLARE_COLOURS, FLARE_SIZE_SCALE, FLARE_VERTICAL_SQUASH, FlareVisibilityEma,
  GHOST_SIZE_PATTERN, SMALL_STREAK_COLOURS, SMALL_STREAK_COUNT,
  SMALL_STREAK_GLOW_MULTIPLIER, SMALL_STREAK_RING_FRACTION,
  eyePolarFlare, flareAngularGeometry, flareRayExposureGain, flareRayStrength,
  flareTintFor,
  flareVisibleCentreOffset, flareVisibilityScale, lensFlareGeometry,
  lensFlareStrength,
  sampleSunVisibility, screenGhosts, screenStreak,
} from "../src/app/lens-flare.js";
import {
  PROJECTION_FOV, clampProjectionFov, curvedSideParams, eyeToWorld,
  focalForFov, frontRay, paneRay, projectDirectionToPanel,
  projectEyeDirectionToPane, projectWorldToPane, worldToEye,
} from "../src/app/windshield-projection.js";
import { gustCompensationOf } from "../src/learning/gust-compensation.js";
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
  check("Second Seat options are None, Instructor, Player, AI, Student 1..4 (8)",
    JSON.stringify(secondSeats)
    === JSON.stringify(["None", "Instructor", "Player", "AI",
      "Student 1", "Student 2", "Student 3", "Student 4"]));
  check("default PIC is AI and default Second Seat is Instructor",
    DEFAULT_PIC === "ai" && DEFAULT_SECOND_SEAT === "instructor"
    && resolveSeating(DEFAULT_PIC, DEFAULT_SECOND_SEAT).mode === "ai");

  const pics = ["player", "instructor", "ai",
    "student:1", "student:2", "student:3", "student:4"];
  const studentChoices = ["none", "instructor", "player", "ai",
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
  check("Second Seat distinguishes None/Instructor/Player/model",
    resolveSecondSeat("none").kind === "none"
    && resolveSecondSeat("instructor").kind === "instructor"
    && resolveSecondSeat("player").kind === "player"
    && resolveSecondSeat("ai").brainIndex === 0
    && resolveSecondSeat("student:2").brainIndex === 2
    && resolveStudentBrain("none") === null
    && resolveStudentBrain("instructor") === null
    && resolveStudentBrain("player") === null);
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
  check("the flight school defaults to PIC AI / Second Seat Instructor",
    show.picValue === "ai" && show.studentValue === "instructor"
    && show.moment.controlsMode === "ai"
    && show.picModelSnapshot === show.aiModel);
  show.setPic("instructor");
  check("changing PIC does not rewrite the Second Seat dropdown",
    show.picValue === "instructor" && show.studentValue === "instructor"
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

  // Second Seat None hides the orange series; Player shows final corrected controls.
  show.setPic("player");
  show.setSecondSeat("none");
  show.flyLesson("level_cruise");
  for (let tick = 0; tick < 5; tick++) show.step();
  const noneFrame = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("Second Seat None produces no orange series",
    noneFrame !== undefined && noneFrame.student === null);
  show.setSecondSeat("player");
  for (let tick = 0; tick < 5; tick++) show.step();
  const playerFrame = show.controlTrace.frames[
    show.controlTrace.frames.length - 1];
  check("Second Seat Player shows the final corrected controls",
    playerFrame !== undefined && playerFrame.student !== null
    && playerFrame.student.length === 4);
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

section("Second Seat Player overlay + downloadable corrections (T14)");
{
  // Pure overlay math on top of a base PIC command.
  const input = new PlayerInput();
  const overlay = new PlayerOverlay(input);
  const sighting = { dt: 0.01 } as PilotSighting;
  const base = [0.10, 0.05, 0.02, 0.50];
  input.setKey("ArrowRight", true);
  input.setKey("ArrowDown", true);
  input.setKey("KeyX", true);
  input.setKey("KeyQ", true);
  let out = Float64Array.from(base);
  for (let tick = 0; tick < 100; tick++) out = overlay.step(sighting, base);
  check("PlayerOverlay adds bounded corrections on top of base PIC levers",
    out[0]! > base[0]! && out[1]! > base[1]!
    && out[2]! > base[2]! && out[3]! > base[3]!
    && overlay.correction[0]! > 0 && overlay.correction[1]! > 0
    && overlay.correction[2]! > 0 && overlay.correction[3]! > 0);
  input.setKey("ArrowRight", false);
  input.setKey("ArrowDown", false);
  input.setKey("KeyX", false);
  input.setKey("KeyQ", false);
  input.setKey("KeyF", true);
  input.setKey("KeyC", true);
  input.setKey("KeyD", true);
  out = overlay.step(sighting, base);
  check("PlayerOverlay carries trim, flap and wheel-brake auxiliary inputs",
    overlay.trim < 0 && overlay.auxiliaryTargets.flapSelector === 1
    && overlay.auxiliaryTargets.brakeLeft === 1
    && out[1]! > base[1]!);
  const clamped = overlay.step(sighting, [0.35, 0.35, 0.31, 0.98]);
  check("PlayerOverlay clamps final commands to mechanical limits",
    clamped[0]! <= 0.349 && clamped[1]! <= 0.489
    && clamped[2]! <= 0.31 && clamped[3]! <= 1.0);
  input.clear();

  // PIC Instructor + Second Seat Player: keyboard corrects instructor and records.
  const show = FlightSchoolShow.withFreshPolicy();
  show.setPic("instructor");
  show.setSecondSeat("player");
  show.flyLesson("level_cruise");
  playerInput.clear();
  playerInput.setKey("ArrowRight", true);
  for (let tick = 0; tick < 30; tick++) show.step();
  playerInput.clear();
  const frame = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  const runs = show.correctionRecorder.runs;
  const firstRun = runs[0];
  check("PIC Instructor + Second Seat Player overlays keyboard corrections",
    frame !== undefined && frame.student !== null
    && frame.student[0] !== frame.pic[0]
    && runs.length === 1 && firstRun !== undefined
    && firstRun.rows.length === 30
    && firstRun.metadata.picChoice === "instructor"
    && firstRun.metadata.secondSeatChoice === "player"
    && firstRun.rows.some((row) => row.playerCorrection[0] !== 0));
  const row = firstRun?.rows[firstRun.rows.length - 1];
  check("correction recorder captures base, correction, final controls and state",
    row !== undefined && row.runId === firstRun!.metadata.runId
    && row.picControls.length === 4 && row.playerCorrection.length === 4
    && row.finalControls.length === 4 && row.surfaces.length === 4
    && row.position.length === 3 && row.velocity.length === 3
    && row.attitude.length === 3 && row.rates.length === 3
    && Number.isFinite(row.asi) && Number.isFinite(row.alpha)
    && Number.isFinite(row.beta) && Number.isFinite(row.altitude)
    && Number.isFinite(row.vsi) && row.gustWind !== null
    && row.gustAlpha !== null
    && Object.keys(row.surfaceAoA).length === 10
    && Object.keys(row.stall).length === 10);

  // Multi-run persistence across lesson switch/restart; export includes Students + AI.
  show.flyLesson("takeoff");
  for (let tick = 0; tick < 5; tick++) show.step();
  const afterLesson = show.correctionRecorder.runs;
  check("lesson switch creates a new run and never erases earlier runs",
    afterLesson.length === 2 && afterLesson[0]!.rows.length === 30
    && afterLesson[1]!.rows.length === 5
    && afterLesson[0]!.metadata.runId !== afterLesson[1]!.metadata.runId
    && afterLesson[0]!.metadata.endedAt !== null);
  const countBeforeExport = show.correctionRecorder.count;
  const exported = buildCorrectionExport(show.correctionRecorder, {
    students: show.studentModels.map((snapshot, index) => ({
      id: index + 1, snapshot,
    })),
    ai: show.aiModel,
    pretraining: { checkpoint: "weights/unified-tensor-network.csv" },
    exportedAt: "2026-12-26T10:00:00Z",
  });
  const csv = correctionsCsv(exported);
  const parsed = parseCsv(csv);
  const header = parsed[0] ?? [];
  const dataRows = parsed.slice(1);
  const snapshots = JSON.parse(
    dataRows[0]![header.indexOf("studentSnapshots")] ?? "null");
  const aiSnapshot = JSON.parse(
    dataRows[0]![header.indexOf("aiSnapshot")] ?? "null");
  const pretraining = JSON.parse(
    dataRows[0]![header.indexOf("pretraining")] ?? "null");
  check("CSV export flattens all runs with Students and pristine AI metadata",
    csv.endsWith("\n")
    && header.includes("runId") && header.includes("attemptId")
    && header.includes("lesson") && header.includes("scenario")
    && header.includes("picChoice") && header.includes("secondSeatChoice")
    && header.includes("gustSeed") && header.includes("sampleRateHz")
    && header.includes("startedAt") && header.includes("endedAt")
    && header.includes("endReason")
    && dataRows.length === 35
    && dataRows[0]![header.indexOf("runId")] !==
      dataRows[30]![header.indexOf("runId")]
    && dataRows[30]![header.indexOf("attemptId")] ===
      exported.runs[1]!.metadata.attemptId
    && snapshots.length === 4
    && snapshots.every((entry: { id: number; order: number;
      hash: string; snapshot: unknown }, index: number) =>
      entry.id === index + 1 && entry.order === index + 1
      && typeof entry.hash === "string" && entry.snapshot !== null)
    && snapshots[0].hash === snapshotHash(show.studentModels[0]!)
    && aiSnapshot.id === 0 && aiSnapshot.pristine === true
    && aiSnapshot.referenceHash === snapshotHash(show.aiModel)
    && pretraining.checkpoint === "weights/unified-tensor-network.csv"
    && dataRows[1]![header.indexOf("studentSnapshots")] === ""
    && dataRows[1]![header.indexOf("aiSnapshot")] === ""
    && show.correctionRecorder.count === countBeforeExport);
  check("CSV filename is safe and timestamped",
    correctionFilename("2026-12-26T10:00:00Z")
      === "skynerd-corrections-2026-12-26T10-00-00Z.csv");

  // PIC AI + Second Seat Player: corrections apply, AI instance 0 stays pristine.
  show.setPic("ai");
  show.setSecondSeat("player");
  show.flyLesson("level_cruise");
  const aiBefore = modelJson(show.aiModel);
  playerInput.setKey("ArrowLeft", true);
  for (let tick = 0; tick < 20; tick++) show.step();
  playerInput.clear();
  const aiFrame = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("PIC AI + Second Seat Player corrects AI controls without changing AI weights",
    aiFrame !== undefined && aiFrame.student !== null
    && aiFrame.student[0] !== aiFrame.pic[0]
    && modelJson(show.aiModel) === aiBefore);

  // Restart and Second-Seat changes start fresh runs without erasing any.
  show.flyLesson("level_cruise");
  for (let tick = 0; tick < 3; tick++) show.step();
  const afterRestart = show.correctionRecorder.runs;
  check("restart creates a new run and preserves all earlier runs",
    afterRestart.length === 4
    && afterRestart[2]!.rows.length === 20
    && afterRestart[3]!.rows.length === 3
    && afterRestart[2]!.metadata.endedAt !== null
    && afterRestart[3]!.metadata.endedAt === null);
  show.setSecondSeat("none");
  const afterSeatChange = show.correctionRecorder.runs;
  check("Second-Seat change ends the active run without clearing history",
    afterSeatChange.length === 4
    && afterSeatChange[3]!.metadata.endedAt !== null
    && afterSeatChange[3]!.metadata.endReason === "second-seat-changed"
    && show.correctionRecorder.count === 58);

  // PIC Player + Second Seat Player: one keyboard stream, no double application.
  const noDouble = (secondSeat: string): Float64Array => {
    const s = FlightSchoolShow.withFreshPolicy();
    s.setSeating("player", secondSeat);
    s.flyLesson("level_cruise");
    playerInput.clear();
    playerInput.setKey("ArrowRight", true);
    for (let tick = 0; tick < 25; tick++) s.step();
    playerInput.clear();
    return Float64Array.from(s.aircraftEntry.aircraft.handCommands);
  };
  const single = noDouble("none");
  const doubled = noDouble("player");
  check("PIC Player + Second Seat Player does not double-apply the keyboard",
    single.every((value, index) => value === doubled[index]));

  const html = readFileSync(new URL("../../index.html", import.meta.url).pathname, "utf8");
  const mainSource = readFileSync(new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const workerSource = readFileSync(new URL("../../src/app/physics-worker.ts", import.meta.url).pathname, "utf8");
  check("toolbar and fullscreen expose one CSV correction download button",
    html.includes('id="downloadCorrections"')
    && html.includes('id="fullscreenDownloadCorrections"')
    && !html.includes('id="downloadCsv"')
    && !html.includes('id="downloadJson"')
    && html.includes('<option value="player">Player</option>')
    && !html.includes("passenger")
    && mainSource.includes("downloadCorrections")
    && workerSource.includes("buildCorrectionExport")
    && workerSource.includes("correctionsCsv")
    && mainSource.includes("text/csv")
    && !mainSource.includes("correctionsJson")
    && mainSource.includes("state.students")
    && mainSource.includes("state.brain")
    && mainSource.includes("URL.createObjectURL")
    && mainSource.includes("URL.revokeObjectURL"));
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
  check("scenario order is lessons → Drone Attack → Free Flight missions",
    options[0]!.value === "takeoff"
    && options[1]!.value === "level_cruise"
    && options[2]!.value === WAVES_SCENARIO
    && options[2]!.label === "Scenario 1: Drone Attack"
    && options[3]!.value === FREE_FLIGHT_SCENARIO
    && options[3]!.label === "Scenario 2: Free Flight: Runway"
    && options[4]!.value === FREE_FLIGHT_1500_SCENARIO
    && options[4]!.label === "Scenario 3: Free Flight: 1500ft");
  const html = readFileSync(new URL("../../index.html", import.meta.url).pathname, "utf8");
  check("scenario defaults map every scenario to its mood and flare",
    SCENARIO_TIME_OF_DAY.takeoff === "dawn"
    && SCENARIO_TIME_OF_DAY.level_cruise === "night"
    && SCENARIO_TIME_OF_DAY.climb_to_5000 === "noon"
    && SCENARIO_TIME_OF_DAY.descend_to_1000 === "sunset"
    && SCENARIO_TIME_OF_DAY.turn_left_180 === "sunset"
    && SCENARIO_TIME_OF_DAY.turn_right_180 === "sunrise"
    && SCENARIO_TIME_OF_DAY.head_to === "night"
    && SCENARIO_TIME_OF_DAY.steep_turn_left_180 === "sunset"
    && SCENARIO_TIME_OF_DAY.steep_turn_right_180 === "sunrise"
    && SCENARIO_TIME_OF_DAY.steep_climbing_turn_left_180 === "noon"
    && SCENARIO_TIME_OF_DAY.steep_climbing_turn_right_180 === "night"
    && SCENARIO_TIME_OF_DAY.steep_descending_turn_left_180 === "dusk"
    && SCENARIO_TIME_OF_DAY.steep_descending_turn_right_180 === "dawn"
    && SCENARIO_TIME_OF_DAY.stall_recovery === "noon"
    && SCENARIO_TIME_OF_DAY.spin_recovery_left === "sunrise"
    && SCENARIO_TIME_OF_DAY.spin_recovery_right === "sunset"
    && SCENARIO_TIME_OF_DAY.comprehensive === "noon"
    && SCENARIO_TIME_OF_DAY[WAVES_SCENARIO] === "dusk"
    && SCENARIO_TIME_OF_DAY[FREE_FLIGHT_SCENARIO] === "dawn"
    && SCENARIO_TIME_OF_DAY[FREE_FLIGHT_1500_SCENARIO] === "noon"
    && MOOD_DEFAULT_FLARE.sunset === "michaelbay"
    && MOOD_DEFAULT_FLARE.sunrise === "michaelbay"
    && MOOD_DEFAULT_FLARE.dusk === "panavision"
    && MOOD_DEFAULT_FLARE.dawn === "panavision"
    && MOOD_DEFAULT_FLARE.noon === "panavision"
    && scenarioDefaultsFor("takeoff").tod === "dawn"
    && scenarioDefaultsFor("takeoff").flare === "panavision"
    && scenarioDefaultsFor("takeoff").pic === DEFAULT_PIC
    && scenarioDefaultsFor("takeoff").secondSeat === DEFAULT_SECOND_SEAT
    && scenarioDefaultsFor(FREE_FLIGHT_SCENARIO).pic === "player"
    && scenarioDefaultsFor(FREE_FLIGHT_SCENARIO).secondSeat === "none"
    && scenarioDefaultsFor(FREE_FLIGHT_1500_SCENARIO).pic === "player"
    && scenarioDefaultsFor(FREE_FLIGHT_1500_SCENARIO).secondSeat === "none"
    && scenarioDefaultsFor(FREE_FLIGHT_1500_SCENARIO).tod === "noon"
    && scenarioDefaultsFor(FREE_FLIGHT_1500_SCENARIO).flare === "michaelbay");
  check("climb and descend lessons use 1000->1500 and 1500->1000 altitudes",
    options.length >= 2
    && scenarioOptions(["climb_to_5000", "descend_to_1000"])[0]!.label
      .includes("1000 ft to 1500 ft")
    && scenarioOptions(["climb_to_5000", "descend_to_1000"])[1]!.label
      .includes("1500 ft to 1000 ft"));
  check("index.html defaults PIC to AI and Second Seat to Instructor",
    html.includes('id="pic"') && html.includes('id="secondSeat"')
    && html.includes('Second Seat')
    && /<option value="ai" selected>AI<\/option>/.test(html)
    && /<option value="instructor" selected>Instructor<\/option>/.test(html));
  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("the page opens on Free Flight: 1500ft",
    mainSource.includes('const DEFAULT_SCENARIO = FREE_FLIGHT_1500_SCENARIO;'));
  const freeDefaults = scenarioDefaultsFor(FREE_FLIGHT_SCENARIO);
  const lessonDefaults = scenarioDefaultsFor("takeoff");
  const untouched = resolveSeatingDefaults(freeDefaults,
    { pic: "student:2", secondSeat: "ai" }, false, false);
  const picChanged = resolveSeatingDefaults(lessonDefaults,
    { pic: "student:2", secondSeat: "ai" }, true, false);
  const secondChanged = resolveSeatingDefaults(lessonDefaults,
    { pic: "student:2", secondSeat: "ai" }, false, true);
  check("seating defaults apply only to seats the user did not change",
    untouched.pic === "player" && untouched.secondSeat === "none"
    && picChanged.pic === "student:2"
    && picChanged.secondSeat === DEFAULT_SECOND_SEAT
    && secondChanged.pic === DEFAULT_PIC
    && secondChanged.secondSeat === "ai"
    && mainSource.includes("picUserChosen")
    && mainSource.includes("secondSeatUserChosen")
    && mainSource.includes("resolveSeatingDefaults(defaults"));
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

section("mid-air outcomes: no scripted stall death; OOB non-dead; sunk preserved");
{
  const landscape = new LandscapeCollision();
  const world = new World({ halfExtent: 9000, collision: landscape });
  const headings = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
  const starts: Array<[number, number]> = [
    [-6000, -3000], [0, 0], [3000, -4000], [6000, 3000],
  ];
  let clean = true;
  for (let i = 0; i < headings.length; i++) {
    const heading = headings[i]!;
    const [x, y] = starts[i]!;
    const ground = landscape.heightAt(x, y);
    const body = new RigidBody(
      new Vec3(x, y, ground + 400),
      new Vec3(Math.cos(heading) * 40, Math.sin(heading) * 40, 0));
    const servos = new SurfacesState();
    servos.command(Float64Array.of(0, 0, 0, 0.8), 0.01);
    for (let tick = 0; tick < 200; tick++) {
      const agl = body.position.z
        - landscape.heightAt(body.position.x, body.position.y);
      body.step(servos, 0.01, undefined, undefined, agl, undefined,
        (px, py) => landscape.heightAt(px, py), landscape);
      if (body.lastContactDiag.length > 0 || body.damage > 0
          || body.crashed || body.sunk) {
        clean = false;
      }
    }
    if (classifyOutcome(body, world, 2.0) !== null) {
      clean = false;
    }
  }
  check("level flight across the landscape at altitude has zero damage/contacts/crashes",
    clean);

  const slow = new RigidBody(new Vec3(0, 0, 3000), new Vec3(1.0, 0, 0));
  let slowOutcome: string | null = null;
  for (let tick = 0; tick < 200; tick++) {
    slowOutcome = classifyOutcome(slow, world, tick * 0.01);
  }
  check("slow mid-air aircraft is not killed by a scripted stall timer",
    slowOutcome === null && !slow.crashed && !slow.sunk
    && !("STALLED" in EpisodeOutcome));

  const seed = {
    state: "35399562948360463058890781895381311971",
    inc: "87136372517582989555478159403783844777",
  };
  const waves = new WavesShow(seed, modelWithMarker(10),
    [1, 2, 3, 4].map((n) => modelWithMarker(n)));
  type Drone = {
    flight: {
      episodeOutcome: string | null;
      willPhase: boolean;
      cursor: { index: number };
      aircraft: { body: RigidBody };
    };
    entry: {
      dead: boolean;
      sunk?: boolean;
      outOfBounds?: boolean;
      flying: boolean;
    };
  };
  const drones = (waves as unknown as { drones: Drone[] }).drones;
  const willDrone = drones[0]!;
  willDrone.flight.willPhase = true;
  willDrone.flight.aircraft.body.position = new Vec3(0, 0, 4000);
  willDrone.flight.aircraft.body.velocity = new Vec3(1, 0, 0);
  for (let tick = 0; tick < 200; tick++) waves.step();
  check("slow mid-air Drone Attack drone stays alive (no scripted stall death)",
    willDrone.flight.episodeOutcome === null
    && willDrone.entry.dead === false
    && willDrone.entry.flying === true);
  willDrone.flight.aircraft.body.position = new Vec3(9500, 0, 4000);
  willDrone.flight.aircraft.body.velocity = new Vec3(20, 0, 0);
  waves.step();
  check("out-of-bounds Drone Attack end is bounded and non-dead",
    willDrone.flight.episodeOutcome === EpisodeOutcome.OUT_OF_BOUNDS
    && willDrone.entry.dead === false
    && willDrone.entry.flying === false
    && willDrone.entry.sunk === false
    && willDrone.entry.outOfBounds === true);

  const sunkDrone = drones[1]!;
  sunkDrone.flight.cursor.index = 3;
  sunkDrone.flight.aircraft.body.position = new Vec3(0, 0, 3000);
  sunkDrone.flight.aircraft.body.velocity = new Vec3(30, 0, 0);
  sunkDrone.flight.aircraft.body.sunk = true;
  waves.step();
  check("chain-phase sunk outcome stays SUNK (blue), not CRASHED",
    sunkDrone.flight.episodeOutcome === EpisodeOutcome.SUNK
    && sunkDrone.entry.dead === true
    && sunkDrone.entry.sunk === true);
}

section("T26 lesson waypoints, goals and per-waypoint timeout");
{
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
    undefined, { instructorData: null });
  check("level-flight hold is 3 s (300 ticks, 15 decision samples)",
    LEVEL_FLIGHT_TOLERANCES.holdTicks === 300
    && LEVEL_HOLD_SAMPLES === 15
    && LEVEL_HOLD_SAMPLES * DECISION_EVERY
      === LEVEL_FLIGHT_TOLERANCES.holdTicks
    && DEFAULT_WAYPOINT_TIMEOUT_S === 10.0);

  const labelsOf = (name: string): string[] =>
    school.lessons.get(name)!.phases.map((phase) => phase.label);
  const takeoff = school.lessons.get("takeoff")!;
  check("takeoff waypoints are roll, rotate, climb, level off",
    labelsOf("takeoff").join("|") === "roll|rotate|climb|level off"
    && takeoff.phases.every((phase) => phase.goals.length > 0)
    && takeoff.phases[2]!.goals.some((goal) =>
      goal.label.includes("15°") && goal.label.includes("1000 ft"))
    && takeoff.phases[3]!.goals.some((goal) =>
      goal.label.includes("1000 ft") && goal.label.includes("3 s"))
    && !takeoff.phases.some((phase) => phase.goals.some((goal) =>
      goal.label.includes("recovery pitch"))));

  for (const name of ["turn_left_180", "turn_right_180",
    "climbing_turn_left_180", "climbing_turn_right_180",
    "descending_turn_left_180", "descending_turn_right_180",
    "steep_turn_left_180", "steep_turn_right_180",
    "steep_climbing_turn_left_180", "steep_climbing_turn_right_180",
    "steep_descending_turn_left_180", "steep_descending_turn_right_180"]) {
    const lesson = school.lessons.get(name)!;
    check(`${name} has bank -> keep turn -> level off (3 waypoints)`,
      lesson.phases.length === 3
      && labelsOf(name).join("|") === "bank|keep turn|level off"
      && lesson.phases.every((phase) => phase.goals.length > 0)
      && lesson.phases.every((phase) => Number.isFinite(phase.timeoutS)
        && phase.timeoutS > 0)
      && lesson.phases[1]!.timeoutS > DEFAULT_WAYPOINT_TIMEOUT_S
      && lesson.phases[2]!.goals.some((goal) =>
        goal.label.includes("3 s")));
  }

  check("head_to has turn, capture and level-off waypoints",
    labelsOf("head_to").join("|")
      === "bank/turn toward target heading|capture target heading|level off");
  check("stall recovery has stall entry, wait/break, push, climb, level off",
    labelsOf("stall_recovery").join("|")
      === "stall entry|wait/break|push|climb|level off");
  check("spin recovery has all explicit waypoints",
    labelsOf("spin_recovery_left").join("|")
      === "stall entry|wait|drop wing|spin|opposite rudder|dive|push|climb|level off"
    && labelsOf("spin_recovery_right").join("|")
      === "stall entry|wait|drop wing|spin|opposite rudder|dive|push|climb|level off");

  let everyPhaseGraded = true;
  let noMislabeledGoals = true;
  let everyLessonFinalThreeSecond = true;
  for (const [name, lesson] of school.lessons) {
    for (const phase of lesson.phases) {
      if (phase.goals.length === 0) everyPhaseGraded = false;
      for (const goal of phase.goals) {
        if (goal.label.includes("recovery pitch")
            || goal.label.includes("wings level after recovery")) {
          noMislabeledGoals = false;
        }
      }
    }
    const last = lesson.phases[lesson.phases.length - 1]!;
    const finalLevel = last.label === "level off" || last.label === "cruise"
      || last.name === "settle";
    if (finalLevel && !last.goals.some((goal) =>
      goal.label.includes("3 s"))) {
      everyLessonFinalThreeSecond = false;
    }
    if (name === "comprehensive") {
      if (lesson.phases.length !== 39) everyPhaseGraded = false;
    }
  }
  check("every lesson waypoint has explicit goals and accurate labels",
    everyPhaseGraded && noMislabeledGoals);
  check("every final level-off/cruise waypoint requires 3 s level flight",
    everyLessonFinalThreeSecond);

  const levelOff = new LevelOffElement(SYLLABUS.climbToM, "1000 ft");
  const cruise = new CruiseElement();
  const rollOut = new RollOutElement();
  const settle = new SettleElement();
  const atTicks = (ticks: number): PhaseReadings =>
    ({ levelTicks: ticks, turned: Math.PI, bank: 0.0, rateQ: 0.0,
       vsMps: 0.0, airspeed: SYLLABUS.cruiseSpeedMps, altitudeM: 300,
       pitch: 0.0 } as unknown as PhaseReadings);
  check("level off, cruise, roll-out and settle complete only after 300 level ticks",
    !levelOff.done(atTicks(299)) && levelOff.done(atTicks(300))
    && !cruise.done(atTicks(299)) && cruise.done(atTicks(300))
    && !rollOut.done(atTicks(299)) && rollOut.done(atTicks(300))
    && !settle.done(atTicks(299)) && settle.done(atTicks(300)));

  const trace = new GoalTrace();
  const sample = (bank: number): PhaseReadings => ({
    airspeed: SYLLABUS.cruiseSpeedMps,
    altitudeM: 300,
    terrainM: 0,
    aglM: 300,
    y: 0,
    lateralVelocity: 0,
    bank,
    pitch: 0,
    rateP: 0,
    rateQ: 0,
    rateR: 0,
    deckPitchRate: 0,
    vsMps: 0,
    turned: 0,
    heading: 0,
    headingRate: 0,
    ticks: 0,
    alpha: 0,
    levelTicks: 0,
    phaseStartAltitudeM: 300,
    turnCoordinator: 0,
    onGround: false,
    waypointTicks: 0,
    gust: {
      lateral: 0, vertical: 0, longitudinal: 0,
      wingRoll: 0, wingAlphaRoll: 0,
    },
  } as unknown as PhaseReadings);
  for (let i = 0; i < 14; i++) trace.record(0, sample(0));
  trace.record(0, sample(0.5));
  for (let i = 0; i < 15; i++) trace.record(0, sample(0));
  const sustained = GoalChecks.sustained("level 3 s", (s) => Math.abs(s.bank) < 0.01);
  check("sustained goal requires 15 consecutive level samples",
    sustained.judge(trace, 0) === 1.0
    && (() => {
      const short = new GoalTrace();
      for (let i = 0; i < 14; i++) short.record(0, sample(0));
      return sustained.judge(short, 0) < 1.0
        && sustained.judge(short, 0) === 14 / 15;
    })());

  class ProbeWaypoint extends FlightElement {
    readonly name: ElementName = "roll";
    readonly stamp = true;
    constructor(private readonly waypointName: string,
                private readonly limitS: number,
                private readonly needTicks: number) {
      super({ bankTarget: 0.0, rudder: 0.0, throttle: 0.0 });
    }
    override get label(): string {
      return this.waypointName;
    }
    override get timeoutS(): number {
      return this.limitS;
    }
    done(r: PhaseReadings): boolean {
      return r.ticks >= this.needTicks;
    }
  }

  const resetLesson = new Lesson("probe_reset", 4, [0, 0, 0], [
    new ProbeWaypoint("first", 0.25, 20),
    new ProbeWaypoint("second", 0.25, 20),
  ], { startKind: "cruise1000" });
  const resetFlight = new DemoFlight(school, resetLesson, new ServoPolicy());
  while (resetFlight.step()) { /* fly */ }
  check("waypoint timeout resets at every waypoint transition",
    resetFlight.finished && !resetFlight.failed
    && resetFlight.cursor.finished);

  const stuckLesson = new Lesson("probe_timeout", 4, [0, 0, 0], [
    new ProbeWaypoint("stuck waypoint", 0.10, 9999),
  ], { startKind: "cruise1000" });
  const stuckFlight = new DemoFlight(school, stuckLesson, new ServoPolicy());
  while (stuckFlight.step()) { /* fly */ }
  check("unachieved waypoint fails with waypoint-timeout and its label",
    stuckFlight.failed && stuckFlight.failureReason === "waypoint-timeout"
    && stuckFlight.failedWaypoint === "stuck waypoint");

  school.lessons.set("probe_timeout", stuckLesson);
  const exam = new ExamFlight(school, stuckLesson, new ServoPolicy(),
    new NumpyPcg64(RNG0_STATE, RNG0_INC));
  while (exam.step()) { /* fly */ }
  check("timed-out repeat scores 0 and never counts as a pass",
    exam.failed && exam.failureReason === "waypoint-timeout"
    && exam.goalScore === 0);

  const timeoutSession = new (await import("../src/learning/school.js"))
    .SchoolSession(school, new ServoPolicy(), {
      lessons: ["probe_timeout"], maxAttempts: 1,
    });
  timeoutSession.runToCompletion();
  check("SchoolSession surfaces waypoint timeout failure",
    timeoutSession.failureReports.get("probe_timeout")?.includes(
      "waypoint-timeout") === true
    && timeoutSession.failed.includes("probe_timeout"));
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
  check("Free Flight starts on the runway at rest with PIC AI",
    show.moment.lessonName === "free_flight"
    && show.moment.controlsMode === "ai"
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
  check("runway full stop ends safely on wheel contact",
    stopped && flight.freeFlightLanded === true
    && flight.freeFlightFailed === false
    && show.aircraftEntry.dead === false
    && show.moment.narration.includes("landed and stopped")
    && show.aircraftEntry.aircraft.body.velocity.length() < 0.01);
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


section("Free Flight: 1500ft mission");
{
  const show = FlightSchoolShow.withFreshPolicy();
  show.enterFreeFlight("1500");
  const flightOf = (): SoloFlight =>
    (show as unknown as { flight: SoloFlight }).flight;
  let flight = flightOf();
  let body = flight.aircraft.body;
  check("Free Flight: 1500ft starts airborne at 1500 ft in cruise trim",
    show.moment.lessonName === "free_flight_1500"
    && show.moment.narration.includes("1500ft")
    && flight.freeFlightState === "air-time"
    && flight.freeFlightCheckpointReached === true
    && Math.abs(body.position.z - SYLLABUS.climb1500M) < 1e-6
    && Math.abs(body.velocity.x - SYLLABUS.cruiseSpeedMps) < 1e-6);
  const clearBody = (x: number, y: number, z: number,
                     vx: number, vy: number): void => {
    body.position = new Vec3(x, y, z);
    body.velocity = new Vec3(vx, vy, 0);
  };
  clearBody(100, 0, SYLLABUS.runwayM, 0, 0);
  let landed = false;
  for (let tick = 0; tick < 80; tick++) {
    clearBody(100, 0, SYLLABUS.runwayM, 0, 0);
    show.step();
    if (show.moment.finished) {
      landed = true;
      break;
    }
  }
  check("Free Flight: 1500ft lands to a full stop and restarts airborne",
    landed && flight.freeFlightLanded === true
    && flight.freeFlightFailed === false);
  show.restartFreeFlight();
  flight = flightOf();
  body = flight.aircraft.body;
  check("restart keeps the 1500ft mission kind",
    flight.freeFlightState === "air-time"
    && flight.freeFlightCheckpointReached === true
    && Math.abs(body.position.z - SYLLABUS.climb1500M) < 1e-6);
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
  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("full-screen toggle keeps CSS fallback when native fullscreen fails",
    mainSource.includes("nativeFullscreenActive")
    && mainSource.includes("requestNativeFullscreen")
    && mainSource.includes("webkitRequestFullscreen")
    && mainSource.includes("mozRequestFullScreen")
    && mainSource.includes("mozfullscreenchange")
    && mainSource.includes("webkitCurrentFullScreenElement")
    && mainSource.includes("webkitCancelFullScreen")
    && mainSource.includes("syncNativeFullscreen")
    && mainSource.includes("document.addEventListener(\"webkitfullscreenchange\"")
    && mainSource.indexOf("requestNativeFullscreen();\n  setFullscreenMode(true);") > 0);
}

section("T37 zen mode, fullscreen hidden panels and cockpit title removal");
{
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const cockpitSource = readFileSync(
    new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");

  check("zen button sits immediately left of full screen",
    /<button id="zen"[^>]*>zen<\/button>\s*<button id="fullscreen"/.test(html)
    && html.indexOf('id="zen"') < html.indexOf('id="fullscreen"'));
  check("cockpit title markup and references are removed",
    !html.includes("cockpit-head") && !html.includes("cockpit-title")
    && !mainSource.includes("cockpitTitle")
    && !mainSource.includes("cockpit-title")
    && !mainSource.includes("const title =")
    && !cockpitSource.includes("titleEl.textContent")
    && !cockpitSource.includes("titleEl.style.color"));
  check("zen hides panels, grips and cockpit text while keeping toolbar/cockpit",
    css.includes("#app.zen,")
    && css.includes("#app.zen #stage")
    && css.includes("#app.zen #leftPanel")
    && css.includes("#app.zen #results")
    && css.includes("#app.zen #cockpit-foot")
    && css.includes("#app.zen #narration")
    && css.includes("#app.zen #status")
    && css.includes("#app.zen #bar .bar-row:not(:first-child)")
    && css.includes("#zen[aria-pressed=\"true\"]")
    && /#app\.zen[\s\S]*?grid-template-areas:\s*"toolbar"\s*"sidebar"/.test(css));
  check("zen preserves panel state and treats zen like fullscreen for sizing",
    mainSource.includes("zenMode")
    && mainSource.includes("setZenMode")
    && mainSource.includes("els.zen?.addEventListener")
    && mainSource.includes("aria-pressed")
    && mainSource.includes("fullscreenMode || zenMode")
    && mainSource.includes("scheduleSidebarLayout")
    && mainSource.includes('event.key === "Escape" && zenMode')
    && mainSource.includes("setZenMode(false)"));
  check("fullscreen grid rules beat every hidden-panel combination",
    css.includes("#app.fullscreen.map-hidden,")
    && css.includes("#app.fullscreen.plots-hidden,")
    && css.includes("#app.fullscreen.map-hidden.plots-hidden")
    && /#app\.fullscreen,\s*#app\.fullscreen\.map-hidden,[\s\S]*?grid-template-areas:\s*"sidebar"/.test(css)
    && css.includes("#app.fullscreen #leftPanel[hidden]")
    && css.includes("#app.fullscreen.plots-hidden #leftPanel"));
  check("fullscreen relayouts on toggles, native changes and resize",
    mainSource.includes("function scheduleSidebarLayout")
    && mainSource.includes("requestAnimationFrame(() => {")
    && mainSource.includes("ResizeObserver")
    && mainSource.includes("window.addEventListener(\"resize\"")
    && /function syncNativeFullscreen[\s\S]*?scheduleSidebarLayout\(\)/.test(mainSource));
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


section("instructor procedures, idle RPM, stall and spin physics (T13)");
{
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED), undefined, {
    instructorData: null,
  });
  const conditionOf = (lessonName: string, name: string) =>
    windScenarioForCondition(conditionsForLesson(lessonName)
      .find((condition) => condition.name === name)!);

  // Gust feedforward signs/strength: a lateral wind toward +Y (left)
  // asks for left rudder (negative), an updraft asks nose-down, and
  // asymmetric wing lift asks for counter-roll aileron.
  const gustComp = gustCompensationOf({
    lateral: 8.0, vertical: 4.0, longitudinal: 0.0,
    wingRoll: 0.5, wingAlphaRoll: 0.02,
  });
  check("gust compensation counters lateral, vertical and wing-roll disturbances",
    gustComp.rudder < -0.1 && gustComp.elevator < -0.05
    && gustComp.aileron < -0.01
    && Math.abs(gustCompOfLateral(-8.0) - (-gustCompOfLateral(8.0))) < 1e-9);
  function gustCompOfLateral(lateral: number): number {
    return gustCompensationOf({
      lateral, vertical: 0, longitudinal: 0,
      wingRoll: 0, wingAlphaRoll: 0,
    }).rudder;
  }

  const schoolSource = readFileSync(
    new URL("../../src/learning/school.ts", import.meta.url).pathname, "utf8");
  const gearSource = readFileSync(
    new URL("../../src/physics/gear.ts", import.meta.url).pathname, "utf8");
  const aeroSource = readFileSync(
    new URL("../../src/physics/aero.ts", import.meta.url).pathname, "utf8");
  check("no attitude teleport or ad-hoc gear/aero hacks remain",
    !schoolSource.includes("holdGroundDeck")
    && !schoolSource.includes("body.attitude =")
    && !schoolSource.includes("body.position =")
    && !gearSource.includes("0.45 * totalNormal")
    && !aeroSource.includes("spinRateScale")
    && !aeroSource.includes("gustAlphaScale")
    && !aeroSource.includes("addRollYawMoment")
    && !aeroSource.includes("highAlphaLiftBoost")
    && !aeroSource.includes("wingLiftCurvature")
    && !aeroSource.includes("thrustMax = 3000"));
  const playerPilotSource = readFileSync(
    new URL("../../src/learning/player-pilot.ts", import.meta.url).pathname,
    "utf8");
  const simulatorSource = readFileSync(
    new URL("../../src/brain/adapters/simulator-adapter.ts",
      import.meta.url).pathname, "utf8");
  check("no scripted Free Flight/ground/sink overrides remain",
    !schoolSource.includes("body.position.z <= terrain + 2.0")
    && !schoolSource.includes("body.damage >= 0.5")
    && !schoolSource.includes("this.aircraft.body.velocity = new Vec3(0.0, 0.0, 0.0)")
    && !playerPilotSource.includes("groundM + 2.0")
    && simulatorSource.includes("INITIAL-CONDITION"));

  // Takeoff: centered roll/rotation, 60-65 mph rotation, gust/crosswind safe.
  for (const conditionName of ["calm", "crosswind-left", "crosswind-right"]) {
    const lesson = school.lessons.get("takeoff")!;
    lesson.windScenario = conditionName === "calm"
      ? CALM_WIND_SCENARIO : conditionOf("takeoff", conditionName);
    const twin = new InstructorTwin(lesson);
    let tick = 0;
    let maxRollY = 0;
    let maxRotateY = 0;
    let liftY = 0;
    let rotateAsi = 0;
    let seenRotate = false;
    while (tick < 20000 && twin.flying) {
      twin.observe();
      twin.step(school);
      const readings = twin.cursor.readings(twin.aircraft.body);
      const phase = twin.cursor.current.name;
      if (phase === "roll") maxRollY = Math.max(maxRollY, Math.abs(readings.y));
      if (phase === "rotate") {
        if (!seenRotate) {
          seenRotate = true;
          rotateAsi = readings.airspeed * 2.23694;
        }
        maxRotateY = Math.max(maxRotateY, Math.abs(readings.y));
        if (liftY === 0 && readings.altitudeM > SYLLABUS.runwayM + 0.1) {
          liftY = Math.abs(readings.y);
        }
      }
      tick += 1;
    }
    check(`instructor takeoff stays centered and rotates 60-65 mph (${conditionName})`,
      !twin.flying && maxRollY < RUNWAY.half && maxRotateY < RUNWAY.half
      && liftY < RUNWAY.half
      && rotateAsi >= 60 && rotateAsi <= 65);
  }

  // Steep climbing turns: 60 deg bank, full opposite rudder, positive VSI.
  for (const gusty of [false, true]) {
    for (const name of ["steep_climbing_turn_left_180",
      "steep_climbing_turn_right_180"]) {
      const lesson = school.lessons.get(name)!;
      lesson.windScenario = gusty
        ? conditionOf("steep_turn_left_180", "gusty-steep")
        : CALM_WIND_SCENARIO;
      const twin = new InstructorTwin(lesson);
      let tick = 0;
      let samples = 0;
      let sumVs = 0;
      let maxBank = 0;
      let maxRud = 0;
      let minPitch = Infinity;
      while (tick < 20000 && twin.flying) {
        twin.observe();
        twin.step(school);
        const readings = twin.cursor.readings(twin.aircraft.body);
        if (twin.cursor.current.name === "climbing turn") {
          samples += 1;
          sumVs += readings.vsMps;
          maxBank = Math.max(maxBank, Math.abs(readings.bank));
          maxRud = Math.max(maxRud, Math.abs(twin.aircraft.rudder));
          minPitch = Math.min(minPitch, readings.pitch);
        }
        tick += 1;
      }
      check(`steep climbing turn holds 60 deg bank, full opposite rudder and positive VSI (${name}${gusty ? ", gusty" : ""})`,
        !twin.flying && samples > 100 && sumVs / samples > 0.2
        && maxBank >= 0.85 * SYLLABUS.bankSteep
        && maxBank <= 1.15 * SYLLABUS.bankSteep
        && maxRud >= 0.9 * SURFACE_LIMITS[2][1]
        && minPitch > 0.05);
    }
  }

  // Stall procedure: C172 clean-wing stall (~61 mph / 53 KCAS), neutral
  // nose drop, neutral to 80 mph, gentle pull to 0 deg, then full throttle.
  {
    const lesson = school.lessons.get("stall_recovery")!;
    lesson.windScenario = CALM_WIND_SCENARIO;
    const twin = new InstructorTwin(lesson);
    let tick = 0;
    let minAsi = Infinity;
    let lastPhase = "";
    const transitions: string[] = [];
    let waitMaxBank = 0;
    let breakMaxControl = 0;
    let breakMinAsi = Infinity;
    let breakMaxAsi = 0;
    let pushMaxThrottle = 0;
    let pushEndPitch = 0;
    let climbMaxThrottle = 0;
    while (tick < 20000 && twin.flying) {
      twin.observe();
      twin.step(school);
      const readings = twin.cursor.readings(twin.aircraft.body);
      const phase = twin.cursor.current.name;
      const asi = readings.airspeed * 2.23694;
      if (phase !== lastPhase) {
        transitions.push(phase);
        if (lastPhase === "push") pushEndPitch = readings.pitch;
        lastPhase = phase;
      }
      minAsi = Math.min(minAsi, asi);
      if (phase === "break") {
        waitMaxBank = Math.max(waitMaxBank, Math.abs(readings.bank));
        breakMinAsi = Math.min(breakMinAsi, asi);
        breakMaxAsi = Math.max(breakMaxAsi, asi);
        // Allow the control surfaces to finish slewing neutral from the
        // stall entry before checking the hands-off break.
        if (twin.cursor.ticks > 20) {
          breakMaxControl = Math.max(breakMaxControl,
            Math.abs(twin.aircraft.aileron), Math.abs(twin.aircraft.elevator),
            Math.abs(twin.aircraft.rudder));
        }
      }
      if (phase === "push") pushMaxThrottle = Math.max(pushMaxThrottle,
        twin.aircraft.throttle);
      if (phase === "climb") climbMaxThrottle = Math.max(climbMaxThrottle,
        twin.aircraft.throttle);
      tick += 1;
    }
    check("stall demonstration reaches the C172 clean stall with neutral nose drop",
      !twin.flying && minAsi >= 57 && minAsi <= 62
      && waitMaxBank < 0.3 && breakMaxControl < 0.02);
    check("stall neutral dive builds to 80 mph then gentle pull to 0 deg and full throttle",
      breakMinAsi <= 62 && breakMaxAsi >= 79
      && pushMaxThrottle < 0.05 && Math.abs(pushEndPitch) <= 0.05
      && climbMaxThrottle > 0.95
      && transitions.join(">") === "stall entry>break>push>climb>level off");
  }

  // Spin recovery left/right: run-5 update — deep entry, held full
  // opposite rudder without sign flip, idle through dive/pullout, firm
  // pullout to level, full throttle after level, complete 3000 ft.
  for (const [name, spinSign] of [
    ["spin_recovery_left", -1], ["spin_recovery_right", 1],
  ] as const) {
    const lesson = school.lessons.get(name)!;
    lesson.windScenario = CALM_WIND_SCENARIO;
    const twin = new InstructorTwin(lesson);
    const rudderLimit = SURFACE_LIMITS[2][1];
    let tick = 0;
    let lastPhase = "";
    const transitions: string[] = [];
    let minSpinAsi = Infinity;
    let maxSpinBank = 0;
    let maxSpinRateR = 0;
    let maxEntryElevator = 0;
    let maxEntryAileron = 0;
    let antiSignOk = true;
    let antiMagnitudeOk = true;
    let antiYokeOk = true;
    let antiActualFlip = false;
    let antiTicks = 0;
    let idleThroughRecovery = true;
    let climbThrottleAfterLevel = false;
    let climbMaxThrottle = 0;
    let pushEndPitch = 0;
    while (tick < 60000 && twin.flying) {
      twin.observe();
      const raw = twin.rawTargets!;
      const phaseBefore = twin.cursor.current.name;
      twin.step(school);
      const readings = twin.cursor.readings(twin.aircraft.body);
      const phase = phaseBefore;
      if (phase !== lastPhase) {
        transitions.push(phase);
        if (lastPhase === "push") pushEndPitch = readings.pitch;
        lastPhase = phase;
      }
      const asiMph = readings.airspeed * 2.23694;
      if (phase === "stall entry" || phase === "wait"
          || phase === "drop wing" || phase === "spin") {
        minSpinAsi = Math.min(minSpinAsi, asiMph);
      }
      if (phase === "wait" || phase === "drop wing" || phase === "spin") {
        maxEntryElevator = Math.max(maxEntryElevator, Math.abs(raw[1]!));
        maxEntryAileron = Math.max(maxEntryAileron, Math.abs(raw[0]!));
      }
      if (phase === "spin") {
        maxSpinBank = Math.max(maxSpinBank, Math.abs(readings.bank));
        maxSpinRateR = Math.max(maxSpinRateR, Math.abs(readings.rateR));
      }
      if (phase === "opposite rudder") {
        const expected = -spinSign * rudderLimit;
        if (Math.sign(raw[2]!) !== Math.sign(expected)) antiSignOk = false;
        if (Math.abs(raw[2]!) < 0.95 * rudderLimit) antiMagnitudeOk = false;
        if (Math.abs(raw[0]!) > 1e-9 || Math.abs(raw[1]!) > 1e-9) {
          antiYokeOk = false;
        }
        antiTicks += 1;
        const actual = twin.aircraft.rudder;
        // Allow the actuator's bounded slew to cross neutral after the
        // phase change before checking that the held rudder stays opposite.
        if (antiTicks > 10
            && (spinSign < 0 ? actual < -1e-6 : actual > 1e-6)) {
          antiActualFlip = true;
        }
      }
      if (phase === "opposite rudder" || phase === "dive"
          || phase === "push") {
        if (twin.aircraft.throttle > 0.02) idleThroughRecovery = false;
      }
      if (phase === "climb") {
        climbMaxThrottle = Math.max(climbMaxThrottle,
          twin.aircraft.throttle);
        if (twin.aircraft.throttle > 0.5
            && Math.abs(readings.pitch) <= 0.15
            && Math.abs(readings.bank) <= 0.4) {
          climbThrottleAfterLevel = true;
        }
      }
      tick += 1;
    }
    const finalReadings = twin.cursor.readings(twin.aircraft.body);
    check(`spin recovery ${name}: deep entry and spin established`,
      minSpinAsi >= 45 && minSpinAsi <= 52
      && maxSpinBank > 0.8 && maxSpinRateR > 0.5
      && maxEntryElevator >= 0.2 && maxEntryAileron >= 0.1);
    check(`spin recovery ${name}: full opposite rudder held, no sign flip, neutral yoke`,
      antiSignOk && antiMagnitudeOk && antiYokeOk && !antiActualFlip);
    check(`spin recovery ${name}: idle until level, throttle after level, 3000 ft`,
      idleThroughRecovery && Math.abs(pushEndPitch) <= 0.08
      && climbMaxThrottle > 0.95 && climbThrottleAfterLevel
      && !twin.flying && transitions.includes("opposite rudder")
      && transitions.includes("dive") && transitions.includes("push")
      && transitions.includes("climb") && transitions.includes("level off")
      && Math.abs(finalReadings.altitudeM - SYLLABUS.stallAltM) <= 25.0
      && Math.abs(finalReadings.bank) <= 0.1);
  }

  // Engine shutdown/restart on runway + guards.
  {
    const groundM = school.world.terrainHeight(0, 0);
    const makeSighting = (body: RigidBody) => ({
      dt: 0.01, tick: 0, body, groundM,
    }) as unknown as PilotSighting;
    const input = new PlayerInput();
    const pilot = new PlayerPilot(input);
    const settle = (body: RigidBody): void => {
      const servos = new SurfacesState();
      servos.command(Float64Array.of(0, 0, 0, 0), 0.01);
      const ground = school.world.terrainHeight(
        body.position.x, body.position.y);
      body.step(servos, 0.01, undefined, undefined,
        body.position.z - ground, undefined,
        (x, y) => school.world.terrainHeight(x, y));
    };
    const body = new RigidBody(new Vec3(0, 0, SYLLABUS.runwayM), new Vec3(0, 0, 0));
    settle(body);
    const sighting = makeSighting(body);
    pilot.step(sighting, Float64Array.of(0, 0, 0, 0));
    input.setKey("KeyA", true);
    pilot.step(sighting, Float64Array.of(0, 0, 0, 0));
    input.setKey("KeyA", false);
    const shutDown = body.engineOn === false;
    input.setKey("KeyQ", true);
    pilot.step(sighting, Float64Array.of(0, 0, 0, 0));
    input.setKey("KeyQ", false);
    const restarted = body.engineOn === true;
    const moving = new RigidBody(new Vec3(0, 0, SYLLABUS.runwayM), new Vec3(4, 0, 0));
    settle(moving);
    input.setKey("KeyA", true);
    pilot.step(makeSighting(moving), Float64Array.of(0, 0, 0, 0));
    input.setKey("KeyA", false);
    const airborne = new RigidBody(new Vec3(0, 0, SYLLABUS.runwayM + 50), new Vec3(0, 0, 0));
    settle(airborne);
    input.setKey("KeyA", true);
    pilot.step(makeSighting(airborne), Float64Array.of(0, 0, 0, 0));
    input.setKey("KeyA", false);
    const offRunway = new RigidBody(new Vec3(0, 50, SYLLABUS.runwayM), new Vec3(0, 0, 0));
    settle(offRunway);
    input.setKey("KeyA", true);
    pilot.step(makeSighting(offRunway), Float64Array.of(0, 0, 0, 0));
    input.clear();
    check("A at idle + stopped on runway shuts engine off; Q restarts it",
      shutDown && restarted && moving.engineOn && airborne.engineOn
      && offRunway.engineOn);
  }

  // Physics: gust-only no spin, full aileron spins, persists, anti-rudder stops.
  const spinRun = (options: {
    aileron: number; elevator: number; rudder: number;
    gustSeed?: number | null; ticks: number;
    switchAt?: number; switchControls?: readonly [number, number, number, number];
  }): { maxBank: number; maxRateR: number; lateRateR: number; endRateR: number } => {
    const speed = 24;
    const alpha = 0.36;
    const gust = options.gustSeed === undefined || options.gustSeed === null
      ? null : new GustField(options.gustSeed);
    const body = new RigidBody(
      new Vec3(0, 0, 300),
      new Vec3(speed * Math.cos(alpha), 0, -speed * Math.sin(alpha)),
      0, 0, 0.1, null, gust);
    const servos = new SurfacesState();
    let maxBank = 0;
    let maxRateR = 0;
    let lateRateSum = 0;
    let lateSamples = 0;
    for (let tick = 0; tick < options.ticks; tick++) {
      const switched = options.switchAt !== undefined && tick >= options.switchAt;
      const controls = switched && options.switchControls !== undefined
        ? options.switchControls
        : [options.aileron, options.elevator, options.rudder, 0] as const;
      servos.command(Float64Array.from(controls), 0.01);
      body.step(servos, 0.01);
      maxBank = Math.max(maxBank, Math.abs(body.bank));
      maxRateR = Math.max(maxRateR, Math.abs(body.rateR));
      if (tick >= Math.floor(options.ticks * 0.75)) {
        lateRateSum += Math.abs(body.rateR);
        lateSamples += 1;
      }
    }
    return {
      maxBank, maxRateR,
      lateRateR: lateSamples === 0 ? 0 : lateRateSum / lateSamples,
      endRateR: body.rateR,
    };
  };
  const gustNeutral = spinRun({
    aileron: 0, elevator: 0, rudder: 0, gustSeed: 7, ticks: 1200,
  });
  const aileronSpin = spinRun({
    aileron: 0.35, elevator: 0.15, rudder: 0, gustSeed: null, ticks: 900,
  });
  const stopped = spinRun({
    aileron: 0.35, elevator: 0.15, rudder: 0, gustSeed: null,
    ticks: 1200, switchAt: 300, switchControls: [0, 0, 0.31, 0],
  });
  check("gust-only stalled neutral flight does not spin",
    gustNeutral.maxBank < 0.2 && gustNeutral.maxRateR < 0.2);
  check("full aileron at stall enters and maintains a spin",
    aileronSpin.maxBank > 0.8 && aileronSpin.maxRateR > 0.5
    && aileronSpin.lateRateR > 0.5
    && Math.abs(aileronSpin.endRateR) > 0.5);
  check("opposite rudder stops the developed spin",
    Math.abs(stopped.endRateR) < 0.25);
}

section("eye-polar lens flares and curved side panes (T15/T16)");
{
  const sun = { x: 220, y: 140 };
  const center = { x: 400, y: 300 };
  const hStreak = screenStreak(sun, 180, 4, "horizontal");
  const vStreak = screenStreak(sun, 90, 3, "vertical");
  check("flare streaks stay screen-axis aligned at the projected sun",
    hStreak.start.y === sun.y && hStreak.end.y === sun.y
    && hStreak.start.x < sun.x && hStreak.end.x > sun.x
    && vStreak.start.x === sun.x && vStreak.end.x === sun.x
    && vStreak.start.y < sun.y && vStreak.end.y > sun.y);
  const ghosts = screenGhosts(sun, center, 600);
  const collinear = ghosts.every((ghost) =>
    Math.abs((ghost.x - sun.x) * (center.y - sun.y)
      - (ghost.y - sun.y) * (center.x - sun.x)) < 1e-6);
  check("MichaelNerd ghost chain marches along the screen sun-centre line",
    ghosts.length === 10 && collinear
    && ghosts.some((ghost) => ghost.side === 1 && ghost.index === 5)
    && ghosts.some((ghost) => ghost.side === -1 && ghost.index === 5)
    && ghosts.every((ghost) => ghost.radius >= 4));
  const ghostSide = ghosts.filter((ghost) => ghost.side === 1)
    .sort((a, b) => a.index - b.index);
  const ring600 = FLARE_ANGULAR.michaelbay.ringRadius * (600 / 0.375);
  check("ghost sizes follow small-medium-big-medium-small, big = 36% of ring, hollow",
    ghostSide.length === 5
    && ghostSide[0]!.radius < ghostSide[1]!.radius
    && ghostSide[1]!.radius < ghostSide[2]!.radius
    && ghostSide[3]!.radius < ghostSide[2]!.radius
    && ghostSide[4]!.radius < ghostSide[3]!.radius
    && Math.abs(ghostSide[0]!.radius - ghostSide[4]!.radius) < 1e-9
    && Math.abs(ghostSide[1]!.radius - ghostSide[3]!.radius) < 1e-9
    && Math.abs(ghostSide[2]!.radius
      - BIG_GHOST_RING_FRACTION * ring600) < 1e-9
    && GHOST_SIZE_PATTERN.length === 5
    && ghostSide[2]!.hollow && !ghostSide[0]!.hollow
    && !ghostSide[1]!.hollow && !ghostSide[3]!.hollow
    && !ghostSide[4]!.hollow);

  const pana = lensFlareGeometry("panavision", sun.x, sun.y, 800, 600, 0.1);
  const panaBright = lensFlareGeometry("panavision", sun.x, sun.y, 800, 600, 9.0);
  const bay = lensFlareGeometry("michaelbay", sun.x, sun.y, 800, 600, 0.1);
  const bayBright = lensFlareGeometry("michaelbay", sun.x, sun.y, 800, 600, 9.0);
  check("flare geometry sizes are fixed, independent of brightness/exposure",
    pana !== null && panaBright !== null && bay !== null && bayBright !== null
    && pana.horizontal.start.y === sun.y
    && pana.vertical.start.x === sun.x
    && pana.horizontal.end.x - pana.horizontal.start.x
      === panaBright.horizontal.end.x - panaBright.horizontal.start.x
    && pana.haloRadius === panaBright.haloRadius
    && bay.ringRadius === bayBright.ringRadius
    && bay.coreRadius === bayBright.coreRadius
    && bay.ghosts.every((ghost, index) =>
      ghost.radius === bayBright.ghosts[index]!.radius)
    && lensFlareGeometry("none", sun.x, sun.y, 800, 600, 0.8) === null);
  const strengthLow = lensFlareStrength(0.9, 0.05, 0.8, 0.3, 10);
  const strengthHigh = lensFlareStrength(0.9, 0.05, 0.8, 0.6, 10);
  check("brightness/exposure scales flare intensity only",
    strengthHigh === strengthLow * 2
    && FLARE_ANGULAR.michaelbay.ringRadius
      === flareAngularGeometry("michaelbay")!.ringRadius
    && flareAngularGeometry("none") === null);

  check("flare shows only when centre ray is unoccluded; strength scales with ray count",
    flareVisibilityScale(false, 0) === 0
    && flareVisibilityScale(false, 1) === 0
    && flareVisibilityScale(false, 2) === 0
    && flareVisibilityScale(false, 4) === 0
    && Math.abs(flareVisibilityScale(true, 0) - 1.0) < 1e-12
    && Math.abs(flareVisibilityScale(true, 1) - 1.375) < 1e-12
    && Math.abs(flareVisibilityScale(true, 2) - 1.75) < 1e-12
    && Math.abs(flareVisibilityScale(true, 3) - 2.125) < 1e-12
    && Math.abs(flareVisibilityScale(true, 4) - 2.5) < 1e-12
    && Math.abs(flareRayStrength(true, 0) - 0.2) < 1e-12
    && Math.abs(flareRayStrength(true, 2) - 0.6) < 1e-12
    && Math.abs(flareRayStrength(true, 4) - 1.0) < 1e-12
    && flareRayStrength(false, 4) === 0);
  const baseDim = 0.4;
  check("dynamic HDR brightness: 0 rays +2 dB, 1 ray 0 dB, 5 rays max dim",
    Math.abs(flareRayExposureGain(0, baseDim) - 10 ** (2 / 20)) < 1e-12
    && flareRayExposureGain(1, baseDim) === 1.0
    && Math.abs(flareRayExposureGain(5, baseDim) - baseDim) < 1e-12
    && flareRayExposureGain(2, baseDim) < 1.0
    && flareRayExposureGain(2, baseDim) > flareRayExposureGain(3, baseDim)
    && flareRayExposureGain(3, baseDim) > flareRayExposureGain(4, baseDim)
    && flareRayExposureGain(4, baseDim) > flareRayExposureGain(5, baseDim));
  const exposureEma = new ExposureEma(2.0);
  const firstExposure = exposureEma.update(0.4, 0.016);
  const earlyExposure = exposureEma.update(1.0, 0.1);
  const laterExposure = exposureEma.update(1.0, 0.1);
  check("HDR exposure change uses a long EMA",
    firstExposure === 0.4 && earlyExposure > 0.4
    && earlyExposure < 0.5 && laterExposure > earlyExposure
    && laterExposure < 1.0);
  const sunUp = [0, 0, 1] as const;
  const clearSample = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    () => false);
  const partialSample = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    (_o, dir) => Math.abs(dir[0]) < 1e-6 && Math.abs(dir[1]) < 1e-6);
  const blockedSample = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    () => true);
  const centreOnlySample = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    (_o, dir) => dir[0] !== 0 || dir[1] !== 0);
  const centrePlusOneEdge = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    (_o, dir) => !((dir[0] === 0 && dir[1] === 0)
      || (dir[0] > 0.01 && dir[1] > 0.01)));
  check("sun ray sampler casts centre + 4 edge rays and returns visibility",
    clearSample.centerHit && clearSample.edgeHits === 4
    && clearSample.scale === 2.5
    && !partialSample.centerHit && partialSample.edgeHits === 4
    && partialSample.scale === 0
    && !blockedSample.centerHit && blockedSample.edgeHits === 0
    && blockedSample.scale === 0
    && centreOnlySample.centerHit && centreOnlySample.edgeHits === 0
    && Math.abs(centreOnlySample.scale - 1.0) < 1e-12
    && Math.abs(centrePlusOneEdge.scale - 1.375) < 1e-12);
  const centreOnlyBlocked = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    (_o, dir) => dir[0] === 0 && dir[1] === 0);
  const leftEdgesOnly = sampleSunVisibility([0, 0, 500], sunUp, 0.05,
    (_o, dir) => dir[0] === 0 && dir[1] === 0 || dir[0] > 0);
  check("flare anchor is the sun centre when visible, else mean visible edge ray",
    clearSample.center[0] === 0 && clearSample.center[1] === 0
    && clearSample.center[2] === 1
    && centreOnlyBlocked.centerHit === false
    && Math.hypot(centreOnlyBlocked.center[0], centreOnlyBlocked.center[1],
      centreOnlyBlocked.center[2]) > 0.999
    && leftEdgesOnly.edgeHits === 2
    && leftEdgesOnly.center[0] < -0.01 && leftEdgesOnly.center[1] > 0.005
    && blockedSample.center[2] === 1);
  const ema = new FlareVisibilityEma(0.2);
  const first = ema.update({ centerHit: true, edgeHits: 4, scale: 0.5,
    center: [1, 0, 0] }, 0.016);
  const mid = ema.update({ centerHit: false, edgeHits: 4, scale: 2.5,
    center: [0, 1, 0] }, 0.2);
  const later = ema.update({ centerHit: false, edgeHits: 4, scale: 2.5,
    center: [0, 1, 0] }, 0.2);
  const alpha = 1 - Math.exp(-1);
  check("flare visibility size, anchor and glare scale ease with EMA",
    Math.abs(first.scale - 0.5) < 1e-12
    && Math.abs(mid.scale - (0.5 + 2.0 * alpha)) < 1e-9
    && later.scale > mid.scale && later.scale < 2.5
    && mid.center[0] > 0 && mid.center[1] > 0
    && later.center[1] > mid.center[1]
    && Math.abs(Math.hypot(later.center[0], later.center[1],
      later.center[2]) - 1) < 1e-9);
  const bigFlare = lensFlareGeometry("michaelbay", sun.x, sun.y,
    800, 600, 0.8, 2.5);
  check("flare visibility scale grows geometry without touching intensity",
    bigFlare !== null && bay !== null
    && Math.abs(bigFlare.ringRadius - 2.5 * bay.ringRadius) < 1e-9
    && Math.abs(bigFlare.coreRadius - 2.5 * bay.coreRadius) < 1e-9);

  // 3D -> camera-space centre, then 2D flat whole-panel render target.
  const panelFocal = 600;
  const panelH = 480;
  const panelCY = 210;
  const panelW = 900;
  const flatCentre = projectDirectionToPanel([1, 0, 0], {
    projection: "flat", viewWidth: panelW, viewHeight: panelH,
    centerY: panelCY, focal: panelFocal,
    leftWidth: 0, centreWidth: panelW, rightWidth: 0,
  });
  const flatEdge = projectDirectionToPanel(frontRay(panelW, 80, panelW,
    panelH, panelFocal, panelCY), {
    projection: "flat", viewWidth: panelW, viewHeight: panelH,
    centerY: panelCY, focal: panelFocal,
    leftWidth: 0, centreWidth: panelW, rightWidth: 0,
  });
  check("panel projection maps 3D direction to flat whole-view X,Y",
    flatCentre !== null && Math.abs(flatCentre[0] - panelW * 0.5) < 1e-9
    && Math.abs(flatCentre[1] - panelCY) < 1e-9
    && flatEdge !== null && Math.abs(flatEdge[0] - panelW) < 1e-9
    && Math.abs(flatEdge[1] - 80) < 1e-9);
  const curvedLayout = {
    projection: "partly-curved" as const, viewWidth: 900, viewHeight: 480,
    centerY: panelCY, focal: panelFocal,
    leftWidth: 300, centreWidth: 300, rightWidth: 300,
  };
  const curvedSeamDir = frontRay(300, 120, 300, panelH, panelFocal, panelCY);
  const curvedSeam = projectDirectionToPanel(curvedSeamDir, curvedLayout);
  check("panel projection joins curved side seams at whole-panel X,Y",
    curvedSeam !== null && Math.abs(curvedSeam[0] - 600) < 1e-7
    && Math.abs(curvedSeam[1] - 120) < 1e-7);
  const threeLayout = { ...curvedLayout, projection: "three-view" as const };
  const threeSeam = projectDirectionToPanel(curvedSeamDir, threeLayout);
  check("panel projection maps three-view side seam at whole-panel X",
    threeSeam !== null && Math.abs(threeSeam[0] - 600) < 1e-7);
  const mask = new Float32Array(25);
  for (let y = 0; y < 5; y++) for (let x = 0; x < 5; x++) {
    mask[y * 5 + x] = x >= 3 ? 1 : 0;
  }
  const visibleCentre = flareVisibleCentreOffset(mask, 5);
  const allVisible = new Float32Array(25).fill(1);
  const noneVisible = new Float32Array(25);
  check("flare centres on the centroid of the visible central glow area",
    visibleCentre !== null && visibleCentre.x > 0.5
    && Math.abs(visibleCentre.y) < 1e-9
    && flareVisibleCentreOffset(allVisible, 5) !== null
    && Math.abs(flareVisibleCentreOffset(allVisible, 5)!.x) < 1e-9
    && Math.abs(flareVisibleCentreOffset(allVisible, 5)!.y) < 1e-9
    && flareVisibleCentreOffset(noneVisible, 5) === null);
  const smallCheck = lensFlareGeometry("michaelbay", 320, 180, 900, 480,
    1.0, 1.0, 600, 240);
  const panaSmall = lensFlareGeometry("panavision", 320, 180, 900, 480,
    1.0, 1.0, 600, 240);
  const smallLength = (s: { start: { x: number; y: number };
    end: { x: number; y: number } }): number =>
    Math.hypot(s.end.x - s.start.x, s.end.y - s.start.y);
  check("7 small radial streaks emanate from centre at 50% of outer ring, blue/gold/purple",
    smallCheck !== null && panaSmall !== null
    && smallCheck.smallStreaks.length === SMALL_STREAK_COUNT
    && panaSmall.smallStreaks.length === SMALL_STREAK_COUNT
    && smallCheck.smallStreaks.every((s) => Math.abs(smallLength(s)
      - SMALL_STREAK_RING_FRACTION * smallCheck.ringRadius) < 1e-9)
    && smallCheck.smallStreaks.every((s) =>
      Math.abs(s.start.x - 320) < 1e-9 && Math.abs(s.start.y - 180) < 1e-9)
    && SMALL_STREAK_COLOURS.length === 3
    && smallCheck.smallStreaks[0]!.colour === SMALL_STREAK_COLOURS[0]
    && smallCheck.smallStreaks[1]!.colour === SMALL_STREAK_COLOURS[1]
    && smallCheck.smallStreaks[2]!.colour === SMALL_STREAK_COLOURS[2]
    && smallCheck.smallStreaks[3]!.colour === SMALL_STREAK_COLOURS[0]
    && smallCheck.smallStreaks.every((s, i) =>
      Math.abs(smallLength(s) - smallLength(panaSmall.smallStreaks[i]!)) < 1e-9)
    && smallCheck.smallStreaks.every((s) =>
      Math.abs(s.glowRadius
        - SMALL_STREAK_GLOW_MULTIPLIER * smallCheck.coreRadius) < 1e-9)
    && panaSmall.smallStreaks.every((s) =>
      Math.abs(s.glowRadius
        - SMALL_STREAK_GLOW_MULTIPLIER * panaSmall.haloRadius) < 1e-9));
  const rolledCheck = lensFlareGeometry("michaelbay", 320, 180, 900, 480,
    1.0, 1.0, 600, 240, Math.PI / 2);
  const baseFirst = smallCheck!.smallStreaks[0]!;
  const rolledFirst = rolledCheck!.smallStreaks[0]!;
  const angleOf = (s: { start: { x: number; y: number };
    end: { x: number; y: number } }): number =>
    Math.atan2(s.end.y - s.start.y, s.end.x - s.start.x);
  check("small star streaks rotate with opposite aircraft roll",
    Math.abs(Math.atan2(Math.sin(angleOf(rolledFirst) - angleOf(baseFirst)
      - Math.PI / 2), Math.cos(angleOf(rolledFirst) - angleOf(baseFirst)
      - Math.PI / 2))) < 1e-9);
  const flat2D = lensFlareGeometry("michaelbay", 320, 180, 900, 480,
    1.0, 1.0, 600, 240);
  const pana2D = lensFlareGeometry("panavision", 320, 180, 900, 480,
    1.0, 1.0, 600, 240);
  check("2D flare geometry uses focal scale with circular ring and straight streaks",
    flat2D !== null && pana2D !== null
    && Math.abs(flat2D.ringRadius
      - FLARE_ANGULAR.michaelbay.ringRadius * 600) < 1e-9
    && flat2D.ringThickness > 0
    && flat2D.horizontal.start.y === 180
    && flat2D.horizontal.end.y === 180
    && flat2D.vertical.start.x === 320 && flat2D.vertical.end.x === 320
    && pana2D.horizontal.start.y === 180
    && pana2D.horizontal.end.y === 180
    && pana2D.vertical.start.x === 320 && pana2D.vertical.end.x === 320
    && FLARE_ASPECT === 4 / 3
    && Math.abs(FLARE_VERTICAL_SQUASH - 3 / 4) < 1e-12
    && FLARE_SIZE_SCALE === 1.2
    && Math.abs(FLARE_ANGULAR.michaelbay.ringRadius
      - 0.105 * FLARE_SIZE_SCALE) < 1e-12
    && Math.abs(FLARE_ANGULAR.michaelbay.horizontalHalf
      - 0.367 * FLARE_SIZE_SCALE) < 1e-12
    && Math.abs(FLARE_ANGULAR.michaelbay.coreRadius - 0.01875) < 1e-12
    && Math.abs(FLARE_ANGULAR.panavision.haloRadius - 0.0375) < 1e-12);
  const nerdTint = flareTintFor("panavision", [1, 1, 1]);
  const bayTint = flareTintFor("michaelbay", [1, 1, 1]);
  check("NERDVision flare shifts blue and MichaelNerd shifts purple",
    FLARE_COLOURS.panavision[2] > FLARE_COLOURS.panavision[0]
    && FLARE_COLOURS.panavision[2] > FLARE_COLOURS.panavision[1]
    && FLARE_COLOURS.michaelbay[2] > FLARE_COLOURS.michaelbay[1]
    && FLARE_COLOURS.michaelbay[0] > FLARE_COLOURS.michaelbay[1]
    && nerdTint[2] > nerdTint[0] && bayTint[0] > bayTint[1]);

  // One continuous eye-polar field across flat front and curved side panes.
  const width = 300;
  const height = 240;
  const focal = 450;
  const frontWidth = width;
  const y = 96;
  const frontEdgeRight = frontRay(frontWidth, y, frontWidth, height, focal);
  const frontEdgeLeft = frontRay(0, y, frontWidth, height, focal);
  const sideSeamRight = paneRay("right", 0, y, width, height, focal, frontWidth);
  const sideSeamLeft = paneRay("left", width, y, width, height, focal, frontWidth);
  const dirError = (a: readonly number[], b: readonly number[]): number =>
    Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
  check("curved side panes meet the flat front seam ray exactly",
    dirError(frontEdgeRight, sideSeamRight) < 1e-12
    && dirError(frontEdgeLeft, sideSeamLeft) < 1e-12);
  const eyeLineY = 60;
  const shiftedFront = paneRay("front", width * 0.5, eyeLineY,
    width, height, focal, width, eyeLineY);
  const shiftedSeamFront = frontRay(frontWidth, y, frontWidth, height, focal,
    eyeLineY);
  const shiftedSeamSide = paneRay("right", 0, y, width, height, focal,
    frontWidth, eyeLineY);
  check("pilot eye line shifts to the central viewport centre",
    Math.abs(shiftedFront[1]) < 1e-12 && Math.abs(shiftedFront[2]) < 1e-12
    && dirError(shiftedSeamFront, shiftedSeamSide) < 1e-12);
  const params = curvedSideParams(width, focal, frontWidth);
  const outer = paneRay("right", width, y, width, height, focal, frontWidth);
  check("curved side mapping is continuous with no seam/zoom jump",
    Math.abs(params.edgeAzimuth - Math.atan((frontWidth / 2) / focal)) < 1e-12
    && Math.abs(params.spanAzimuth
      - 2 * Math.atan((width / 2) / focal)) < 1e-12
    && outer[0]! > 0 && Math.abs(Math.hypot(...outer) - 1) < 1e-12);
  const eye = {
    forward: [1, 0, 0] as const,
    right: [0, 1, 0] as const,
    up: [0, 0, 1] as const,
  };
  const sunWorld = eyeToWorld(eye, [0.98, 0.12, 0.15]);
  const seamPixel = projectWorldToPane("right", eye,
    eyeToWorld(eye, sideSeamRight), [0, 0, 0], width, height, focal, frontWidth);
  check("front projection matches the previous pinhole law",
    (() => {
      const p = projectEyeDirectionToPane("front",
        frontRay(210, 80, width, height, focal), width, height, focal, frontWidth);
      return p !== null && Math.abs(p[0] - 210) < 1e-9
        && Math.abs(p[1] - 80) < 1e-9;
    })()
    && seamPixel !== null && Math.abs(seamPixel[0]) < 1e-7
    && Math.abs(seamPixel[1] - y) < 1e-7
    && worldToEye(eye, sunWorld)[0]! > 0.9);
  const flareFront = eyePolarFlare(frontEdgeRight,
    worldToEye(eye, sunWorld), "michaelbay", 1.0, [1, 0.8, 0.6]);
  const flareSide = eyePolarFlare(sideSeamRight,
    worldToEye(eye, sunWorld), "michaelbay", 1.0, [1, 0.8, 0.6]);
  const flareRepeat = eyePolarFlare(frontEdgeRight,
    worldToEye(eye, sunWorld), "michaelbay", 1.0, [1, 0.8, 0.6]);
  check("eye-polar flare is continuous across panes and never viewport-rotated",
    Math.hypot(flareFront[0] - flareSide[0],
      flareFront[1] - flareSide[1], flareFront[2] - flareSide[2]) < 1e-12
    && Math.hypot(flareFront[0] - flareRepeat[0],
      flareFront[1] - flareRepeat[1], flareFront[2] - flareRepeat[2]) < 1e-12);

  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const cockpitSource = readFileSync(
    new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");
  const gpuSource = readFileSync(
    new URL("../../imperfect-graphics/src/renderer/gpu-world-renderer.ts",
      import.meta.url).pathname, "utf8");
  check("Projection FOV ranges/defaults match Flat 67-120/90 and 3-view 90-180/120",
    PROJECTION_FOV.flat.min === 67 && PROJECTION_FOV.flat.max === 120
    && PROJECTION_FOV.flat.default === 90
    && PROJECTION_FOV["three-view"].min === 90
    && PROJECTION_FOV["three-view"].max === 180
    && PROJECTION_FOV["three-view"].default === 120
    && PROJECTION_FOV["partly-curved"].min === 90
    && PROJECTION_FOV["partly-curved"].max === 180
    && PROJECTION_FOV["partly-curved"].default === 120
    && clampProjectionFov("flat", 200) === 120
    && clampProjectionFov("three-view", 10) === 90);
  const flatFocal = focalForFov("flat", 90, 1600);
  const flatFov = 2 * Math.atan((1600 / 2) / flatFocal) * 180 / Math.PI;
  const pane = 1600 / 3;
  const threeFocal = focalForFov("three-view", 120, 1600, pane);
  const threeFov = 6 * Math.atan((pane / 2) / threeFocal) * 180 / Math.PI;
  const curvedFocal = focalForFov("partly-curved",
    120, 1600, pane);
  check("FOV focal maps to the requested whole-view horizontal FOV",
    Math.abs(flatFov - 90) < 1e-9
    && Math.abs(threeFov - 120) < 1e-9
    && Math.abs(6 * Math.atan((pane / 2) / curvedFocal) * 180 / Math.PI
      - 120) < 1e-9);
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  check("Projection dropdown offers Flat, Three-View and Partly Curved",
    html.includes('id="projection"')
    && html.includes('id="fullscreenProjection"')
    && html.includes('<option value="flat">Flat</option>')
    && html.includes('<option value="three-view">Three-View</option>')
    && html.includes('<option value="partly-curved" selected>Partly Curved</option>')
    && html.includes('id="fov"')
    && html.includes('id="fovOut"')
    && html.includes('type="range" id="fov" min="90" max="180" step="1" value="120"')
    && mainSource.includes("RENDER_STATE.projection")
    && mainSource.includes('RENDER_STATE.projection !== "flat"')
    && mainSource.includes("syncFovSlider")
    && mainSource.includes("focalForFov")
    && cockpitSource.includes("yawedCameraOf")
    && cockpitSource.includes("projection === \"three-view\"")
    && mainSource.includes("stripH")
    && mainSource.includes("centerY")
    && mainSource.includes("HEADING_INDICATION_BOTTOM")
    && cockpitSource.includes("cy = cam.cy")
    && gpuSource.includes("frame.viewCenter"));
  check("initial boot skips pre-training and Train button opens it on demand",
    html.includes('id="train"')
    && html.includes('id="fullscreenTrain"')
    && html.includes('<div id="boot" class="hidden">')
    && mainSource.includes("openTrainingScreen")
    && mainSource.includes("els.train?.addEventListener")
    && mainSource.includes("els.boot.classList.remove(\"hidden\")")
    && mainSource.includes("// Straight to the in-flight screen: pre-training is on demand via Train."));
  check("GPU per-pixel flare stays disabled; 2D whole-panel flare active",
    mainSource.includes("GPU_FLARE_MODE = 0")
    && !mainSource.includes("setEyeFlare(")
    && !gpuSource.includes("fn polarFlare")
    && !gpuSource.includes("fn eyePolarFlare")
    && !gpuSource.includes("hdr += eyePolarFlare")
    && cockpitSource.includes("drawPanelLensFlare")
    && cockpitSource.includes("projectDirectionToPanel")
    && cockpitSource.includes("lensFlareGeometry(")
    && cockpitSource.includes("FLARE_VERTICAL_SQUASH")
    && cockpitSource.includes("ctx.scale(1.0, FLARE_VERTICAL_SQUASH)")
    && cockpitSource.includes("flareTintFor(RENDER_STATE.flare")
    && cockpitSource.includes("drawFlareHollowDisc")
    && cockpitSource.includes("geometry.smallStreaks")
    && cockpitSource.includes("glowWidth")
    && cockpitSource.includes('ctx.globalCompositeOperation = "lighter"')
    && cockpitSource.includes("ctx.filter = `blur(")
    && cockpitSource.includes("H * 0.5, view.bank / 3.0")
    && !cockpitSource.includes("-view.bank")
    && cockpitSource.includes("drawStenciledFlareDisc")
    && cockpitSource.includes("terrainStencilOf")
    && !cockpitSource.includes("flareVisibleCentreOffset")
    && cockpitSource.includes("flareCentre")
    && cockpitSource.includes("streakCenter")
    && cockpitSource.includes("if (!visibility.centerHit)")
    && cockpitSource.includes("flareRayStrength")
    && cockpitSource.includes("dynamicExposureFactor")
    && cockpitSource.includes("unoccludedRayCount")
    && cockpitSource.includes("ExposureEma(2.0)")
    && cockpitSource.includes("worldToEye(eye, sunDir)")
    && cockpitSource.includes("ground.intersectRay(cam.px")
    && cockpitSource.includes("Feather/bleed the stencil edges")
    && cockpitSource.includes("ghost.x, ghost.y")
    && cockpitSource.includes("FLARE_VERTICAL_SQUASH")
    && mainSource.includes("drawPanelLensFlare(els.flareCanvas")
    && html.includes('id="flareCanvas"')
    && cockpitSource.includes("sideCameraOf")
    && cockpitSource.includes("yawedCameraOf")
    && !cockpitSource.includes("setFlareAlign"));
}

section("solid buildings and 3D control tower (T12)");
{
  const boxes = CONTROL_TOWER_BOXES;
  const base = boxes.find((box) => box.id === "base");
  const shaft = boxes.find((box) => box.id === "shaft");
  const cab = boxes.find((box) => box.id === "cab");
  check("control tower is a three-box assembly with wide terminal base and glass cab",
    boxes.length === 3 && base !== undefined && shaft !== undefined
    && cab !== undefined
    && base.storeys === 2 && base.height === 8
    && base.width === 42 && base.depth === 17
    && shaft.height === 23 && shaft.width === 5.5 && shaft.depth === 5.5
    && cab.width === 12.5 && cab.depth === 12.5 && cab.height === 4.2
    && cab.width > shaft.width && cab.depth > shaft.depth
    && shaft.baseZ === base.baseZ + base.height
    && cab.baseZ === shaft.baseZ + shaft.height);
  const cam = {
    px: 100, py: 0, pz: 10, fx: 1, fy: 0, fz: 0,
    ux: 0, uy: 0, uz: 1, rx: 0, ry: -1, rz: 0,
    f: 300, cx: 400, cy: 300, W: 800, H: 600,
  };
  const faces = buildControlTowerFaces(cam);
  const countPart = (id: string): number =>
    faces.filter((face) => face.part === id).length;
  check("tower mesh has terminal/shaft/cab/antenna faces, glass and far-to-near sorting",
    faces.length > 30
    && countPart("base") > 10
    && countPart("shaft") >= 4
    && countPart("cab") > 10
    && countPart("antenna") > 0
    && faces.filter((face) => face.kind === "glass").length > 8
    && faces.every((face, index) =>
      index === 0 || faces[index - 1]!.depth >= face.depth)
    && faces.every((face) => face.pts.length === 4));
  const html = readFileSync(new URL("../../index.html", import.meta.url).pathname, "utf8");
  const css = readFileSync(new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  const cockpit = readFileSync(new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");
  const main = readFileSync(new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("GPU solid scenery is depth-tested; CPU fallback stays normal-blend",
    ["objectsCanvas", "objectsCanvasL", "objectsCanvasR"]
      .every((id) => html.includes(`id="${id}"`))
    && /#objectsCanvas, #objectsCanvasL, #objectsCanvasR \{[^}]*mix-blend-mode: normal;/s.test(css)
    && cockpit.includes('ctx.globalCompositeOperation = "source-over"')
    && cockpit.includes("if (!gpuWorld) {\n    drawSolidObjects(ctx, cam, true);")
    && cockpit.includes("const glowTarget = gpuWorld ? (lightCtx ?? ctx) : ctx;")
    && cockpit.includes("drawCloudLayer(glowTarget, cam)")
    && !cockpit.includes("drawSolidObjects(objectCtx ?? ink")
    && !cockpit.includes("drawSolidObjects(solidTarget")
    && cockpit.includes("drawCloudLayer(ink, cam)")
    && ["objectsCanvas", "objectsCanvasL", "objectsCanvasR"]
      .every((name) => main.includes(`els.${name}`)));
}

section("T23 controls focus, trim, PIC/Second Seat invariants");
{
  check("only text-entry targets block player keys",
    blocksPlayerKeys("INPUT", "text", false)
    && blocksPlayerKeys("INPUT", "", false)
    && blocksPlayerKeys("TEXTAREA", "", false)
    && blocksPlayerKeys("DIV", "", true)
    && !blocksPlayerKeys("SELECT", "", false)
    && !blocksPlayerKeys("INPUT", "range", false)
    && !blocksPlayerKeys("INPUT", "checkbox", false)
    && !blocksPlayerKeys("BUTTON", "", false));
  check("isEditableTarget ignores dropdowns and non-text inputs",
    !isEditableTarget({ tagName: "SELECT", type: "select-one",
      isContentEditable: false } as unknown as EventTarget)
    && isEditableTarget({ tagName: "INPUT", type: "text",
      isContentEditable: false } as unknown as EventTarget));
  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("dropdown changes blur and player keys route past selects",
    mainSource.includes("HTMLSelectElement")
    && mainSource.includes(".blur()")
    && mainSource.includes("isEditableTarget(event.target)")
    && !mainSource.includes('target.tagName === "SELECT"')
    && mainSource.includes("playerInput.setKey(event.code, true)")
    && mainSource.includes("playerInput.setKey(event.code, false)")
    && mainSource.includes("playerInput.clear()"));

  // Free Flight 1500ft with PIC Player and no keys must hold trim.
  const freeTrim = FlightSchoolShow.withFreshPolicy();
  freeTrim.setSeating("player", "none");
  freeTrim.enterFreeFlight("1500");
  playerInput.clear();
  for (let tick = 0; tick < 10; tick++) freeTrim.step();
  const freeCommands = freeTrim.aircraftEntry.aircraft.handCommands;
  check("Free Flight 1500 PIC Player holds trimmed cruise with no keys",
    freeTrim.moment.controlsMode === "player"
    && Math.abs(freeCommands[0]!) < 1e-6
    && Math.abs(freeCommands[1]! - TRIM_COMMAND[1]!) < 1e-6
    && Math.abs(freeCommands[2]!) < 1e-6
    && Math.abs(freeCommands[3]! - TRIM_COMMAND[3]!) < 1e-6);

  // Free Flight PIC x Second Seat invariant.
  const picValues = ["player", "instructor", "ai", "student:1"];
  const secondValues = ["none", "instructor", "player", "ai", "student:1"];
  let freeInvariant = true;
  for (const pic of picValues) {
    for (const second of secondValues) {
      const show = FlightSchoolShow.withFreshPolicy();
      show.setSeating(pic, second);
      show.enterFreeFlight("1500");
      const flight = (show as unknown as { flight: SoloFlight }).flight;
      const resolved = resolveSeating(pic, second);
      if (flight.controlsMode !== resolved.mode
          || flight.secondSeatIsPlayer !== (second === "player")) {
        freeInvariant = false;
      }
    }
  }
  check("Free Flight PIC alone determines mode; Second Seat only selects overlay",
    freeInvariant);

  const freeOverlay = FlightSchoolShow.withFreshPolicy();
  freeOverlay.setSeating("ai", "player");
  freeOverlay.enterFreeFlight("1500");
  playerInput.clear();
  playerInput.setKey("ArrowRight", true);
  for (let tick = 0; tick < 30; tick++) freeOverlay.step();
  playerInput.clear();
  const overlayFlight =
    (freeOverlay as unknown as { flight: SoloFlight }).flight;
  const overlayBase = overlayFlight.basePicControls;
  const overlayCorrection = overlayFlight.playerCorrection;
  const overlayFinal = freeOverlay.aircraftEntry.aircraft.handCommands;
  check("Free Flight PIC AI + Second Seat Player overlays without moving PIC base",
    overlayFlight.controlsMode === "ai"
    && overlayFlight.secondSeatIsPlayer
    && Math.abs(overlayCorrection[0]!) > 0.05
    && Math.abs(overlayFinal[0]! - overlayBase[0]!
      - overlayCorrection[0]!) < 1e-6);

  // Brain resets use base PIC controls, never overlay-contaminated commands.
  let resetInitial: number[] = [];
  const fakeBrain = {
    reset(initial?: ArrayLike<number>): void {
      resetInitial = Array.from(initial ?? []);
    },
    predict: () => ({ controls: new Float64Array(4) }),
    choices: null,
  } as unknown as PatternBrain;
  overlayFlight.setSecondSeat("model", fakeBrain);
  const baseBeforeReset = Array.from(overlayFlight.basePicControls);
  check("Second Seat brain reset uses base PIC controls",
    resetInitial.length === 4
    && resetInitial.every((value, index) =>
      Math.abs(value - (baseBeforeReset[index] ?? 0)) < 1e-9));
  resetInitial = [];
  overlayFlight.setPicBrain(fakeBrain);
  check("PIC brain reset uses base PIC controls",
    resetInitial.length === 4
    && resetInitial.every((value, index) =>
      Math.abs(value - (baseBeforeReset[index] ?? 0)) < 1e-9));

  // Drone Attack: per-drone sticky seating and PIC x Second Seat invariant.
  const seed = {
    state: "35399562948360463058890781895381311971",
    inc: "87136372517582989555478159403783844777",
  };
  const baseline = modelWithMarker(10);
  const students = [1, 2, 3, 4].map((n) => modelWithMarker(n));
  type DroneView = {
    pair: number;
    flight: MissionFlight;
    entry: SceneAircraft;
  };
  const waves = new WavesShow(seed, baseline, students);
  const drones = (waves as unknown as { drones: DroneView[] }).drones;
  let waveInvariant = true;
  for (const pic of picValues) {
    for (const second of secondValues) {
      waves.setSeating(pic, second);
      const resolved = resolveSeating(pic, second);
      const flight = drones[0]!.flight;
      if (flight.controlsMode !== resolved.mode
          || flight.secondSeatKindValue !== resolved.secondSeatKind
          || flight.secondSeatIsPlayer !== (second === "player")
          || waves.selectedSeating?.pic !== pic
          || waves.selectedSeating?.secondSeat !== second) {
        waveInvariant = false;
      }
    }
  }
  check("Drone Attack PIC x Second Seat matches seating mapping",
    waveInvariant);
  waves.scene.select(drones[1]!.entry);
  waves.setSeating("player", "none");
  waves.scene.select(drones[0]!.entry);
  check("Drone Attack seating is sticky per selected drone",
    waves.selectedSeating?.pic === "student:1"
    && waves.selectedSeating?.secondSeat === "student:1"
    && drones[1]!.flight.controlsMode === "player"
    && drones[1]!.flight.secondSeatIsPlayer === false);

  const waveOverlay = new WavesShow(seed, baseline, students);
  const waveDrones = (waveOverlay as unknown as {
    drones: DroneView[];
  }).drones;
  waveOverlay.setSeating("ai", "player");
  playerInput.clear();
  playerInput.setKey("ArrowRight", true);
  playerInput.setKey("KeyF", true);
  playerInput.setKey("KeyV", true);
  for (let tick = 0; tick < 30; tick++) waveOverlay.step();
  playerInput.clear();
  const waveFlight = waveDrones[0]!.flight;
  check("Drone Attack PIC AI + Second Seat Player overlays controls and auxiliary",
    waveFlight.controlsMode === "ai"
    && waveFlight.secondSeatIsPlayer
    && Math.abs(waveFlight.playerCorrection[0]!) > 0.05
    && waveDrones[0]!.entry.hand.playerDirections?.[0] === 1
    && waveDrones[0]!.entry.aircraft.flapSelector === 1
    && waveDrones[0]!.entry.aircraft.brakeRight > 0.25);

  const waveAiOnly = new WavesShow(seed, baseline, students);
  const aiOnlyDrone = (waveAiOnly as unknown as {
    drones: DroneView[];
  }).drones[0]!;
  waveAiOnly.setSeating("ai", "instructor");
  playerInput.clear();
  playerInput.setKey("ArrowRight", true);
  for (let tick = 0; tick < 30; tick++) waveAiOnly.step();
  playerInput.clear();
  check("Drone Attack Second Seat non-Player leaves PIC alone in control",
    aiOnlyDrone.flight.controlsMode === "ai"
    && !aiOnlyDrone.flight.secondSeatIsPlayer
    && aiOnlyDrone.flight.playerCorrection.every((value) => value === 0)
    && aiOnlyDrone.entry.hand.playerDirections === undefined);

  const waveNoDouble = (secondSeat: string): Float64Array => {
    const w = new WavesShow(seed, baseline, students);
    w.setSeating("player", secondSeat);
    playerInput.clear();
    playerInput.setKey("ArrowRight", true);
    for (let tick = 0; tick < 25; tick++) w.step();
    playerInput.clear();
    const drone = (w as unknown as { drones: DroneView[] }).drones[0]!;
    return Float64Array.from(drone.flight.aircraft.handCommands);
  };
  const waveSingle = waveNoDouble("none");
  const waveDoubled = waveNoDouble("player");
  check("Drone Attack PIC Player + Second Seat Player does not double-apply",
    waveSingle.every((value, index) => value === waveDoubled[index]));
}

finish("nexus-medium.test");
