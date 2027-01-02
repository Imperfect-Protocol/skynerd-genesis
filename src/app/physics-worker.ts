/**
 * T35 Physics Thread: dedicated Web Worker owning live physics + AI at a
 * fixed 100 Hz. Publishes fixed-layout snapshots into the SharedArrayBuffer
 * ring and control-trace frames into the separate SAB ring. Never blocks on
 * the render thread.
 */
import { FlightSchoolShow } from "./school-show.js";
import { WavesShow } from "./waves-show.js";
import { FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import { playerInput } from "../learning/player-pilot.js";
import {
  advancePhysics, MAX_PHYSICS_STEPS_PER_FRAME, simulationWallSeconds,
} from "./frame-pacing.js";
import {
  SharedSnapshotRing, commonNowMs,
} from "./shared-ring.js";
import {
  SharedControlTraceRing,
} from "./shared-control-trace.js";
import {
  SNAPSHOT_PAYLOAD_BYTES, emptyAircraft, emptySnapshot,
  writeSnapshot, type RenderSnapshot, type SnapshotAircraftData,
  type SnapshotStatusStrings,
} from "./physics-snapshot.js";
import type { InstructorDataFile } from "../learning/instructor-data.js";
import type { UnifiedNetworkSnapshot } from "../brain/learning/unified-network.js";
import {
  FREE_FLIGHT_1500_SCENARIO, FREE_FLIGHT_SCENARIO, WAVES_SCENARIO,
} from "./scenario-options.js";
import {
  buildCorrectionExport, correctionFilename, correctionsCsv,
} from "./correction-recorder.js";
import { AstraMonitor, type AstraSnapshot } from "./astra-monitor.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import type { TensorStateView } from "../learning/servo-tensor.js";

const PHYSICS_DT = 0.01;
const SNAPSHOT_LAG_PUBLISH_MS = 0; // publish every fixed physics tick

export interface PhysicsInitMessage {
  readonly type: "init";
  readonly snapshotSab: SharedArrayBuffer;
  readonly traceSab: SharedArrayBuffer;
  readonly seed: { readonly state: string; readonly inc: string } | null;
  readonly brain: UnifiedNetworkSnapshot;
  readonly students: readonly UnifiedNetworkSnapshot[];
  readonly aiEnabled: boolean;
  readonly instructorData: InstructorDataFile | null;
}

export type PhysicsCommand =
  | { type: "scenario"; id: string }
  | { type: "seating"; target: "school" | "waves";
      pic: string; secondSeat: string }
  | { type: "select"; label: string }
  | { type: "restart" }
  | { type: "next" }
  | { type: "play"; playing: boolean }
  | { type: "pump" }
  | { type: "speed"; value: number }
  | { type: "input"; code: string; down: boolean }
  | { type: "clearInput" }
  | { type: "headlights"; label?: string }
  | { type: "corrections"; requestId: number }
  | { type: "stop" };

export type PhysicsWorkerOut =
  | { type: "ready"; lessonNames: readonly string[] }
  | { type: "status"; status: SnapshotStatusStrings }
  | { type: "astra"; snapshot: AstraSnapshot;
      stateView: TensorStateView | null; scenario: string; label: string }
  | { type: "corrections"; requestId: number; filename: string; csv: string }
  | { type: "error"; message: string };

const ctx = self as unknown as {
  postMessage(message: PhysicsWorkerOut): void;
  onmessage: ((event: MessageEvent) => void) | null;
};

let ring: SharedSnapshotRing | null = null;
let traceRing: SharedControlTraceRing | null = null;
let school: FlightSchoolShow | null = null;
let waves: WavesShow | null = null;
let activeScenario = FREE_FLIGHT_1500_SCENARIO;
let seed: { state: string; inc: string } | null = null;
let brain: UnifiedNetworkSnapshot | null = null;
let students: readonly UnifiedNetworkSnapshot[] = [];
let aiEnabled = true;
let playing = true;
let speed = 1.0;
let accumulator = 0.0;
let lastTimeMs = commonNowMs();
let tick = 0;
let lastStatusKey = "";
let lastTraceTick = -1;
let trailEpoch = 0;
let timer: ReturnType<typeof setInterval> | null = null;
let astraMonitor: AstraMonitor | null = null;
let astraSubjectAircraft: object | null = null;
let astraModel: UnifiedNetworkSnapshot | null = null;
let lastAstraDecision = -1;
/** Monotonic count of physics catch-up cap overruns (and guarded-loop
 *  pump failures); carried in the snapshot ring for the Errors plot. */
let physicsErrorCount = 0;
/** Duration of the last physics pump, milliseconds (Performance plot). */
let physicsPumpMs = 0;

function pumpNowMs(): number {
  return globalThis.performance?.now?.() ?? Date.now();
}

function labelsOf(): string[] {
  if (activeScenario === WAVES_SCENARIO && waves !== null) {
    return waves.scene.aircraft.map((entry) => entry.label);
  }
  return school === null ? [] : school.scene.aircraft.map((e) => e.label);
}

function statusOf(): SnapshotStatusStrings {
  const labels = labelsOf();
  const moment = school?.moment;
  const schoolWiki = school?.wiki ?? {
    title: "", goal: "", elements: [], goals: [],
  };
  const wavesWiki = waves?.wiki ?? {
    title: "", goal: "", elements: [], goals: [],
  };
  const selectedSeating = waves?.selectedSeating ?? null;
  return {
    labels,
    school: {
      narration: moment?.narration ?? "",
      lessonName: moment?.lessonName ?? "",
      goalName: moment?.goalName ?? "",
      elementName: moment?.elementName ?? "",
      picLabel: moment?.picLabel ?? "",
      secondSeatLabel: moment?.secondSeatLabel ?? "",
      studentLabel: moment?.studentLabel ?? "",
      picValue: school?.picValue ?? "",
      secondSeatValue: school?.secondSeatValue ?? "",
      failureReason: moment?.failureReason ?? null,
      failedWaypoint: moment?.failedWaypoint ?? null,
      currentScenario: school?.currentScenario() ?? activeScenario,
      wiki: schoolWiki,
    },
    waves: {
      singularityGoal: waves?.singularityGoal ?? "",
      selectedSeating,
      wiki: wavesWiki,
    },
  };
}

function aircraftDataOf(entry: {
  label: string;
  aircraft: import("../physics/aircraft.js").Aircraft;
  hand: import("../physics/aircraft.js").HandDecisions;
  flying: boolean;
  dead: boolean;
  sunk?: boolean;
  outOfBounds?: boolean;
}, labelIndex: number): SnapshotAircraftData {
  const aircraft = entry.aircraft;
  const body = aircraft.body;
  const [fwd, left, up] = body.bodyAxes;
  const data = emptyAircraft();
  data.labelIndex = labelIndex;
  data.flying = entry.flying ? 1 : 0;
  data.dead = entry.dead ? 1 : 0;
  data.sunk = entry.sunk === true ? 1 : 0;
  data.outOfBounds = entry.outOfBounds === true ? 1 : 0;
  data.x = body.position.x; data.y = body.position.y; data.z = body.position.z;
  data.fwdX = fwd.x; data.fwdY = fwd.y; data.fwdZ = fwd.z;
  data.leftX = left.x; data.leftY = left.y; data.leftZ = left.z;
  data.upX = up.x; data.upY = up.y; data.upZ = up.z;
  data.velX = body.velocity.x; data.velY = body.velocity.y;
  data.velZ = body.velocity.z;
  data.pitch = aircraft.pitch;
  data.bank = aircraft.bank;
  data.asi = aircraft.asi;
  data.vs = aircraft.vsi;
  data.throttle = aircraft.throttle;
  data.engineOn = aircraft.engineOn ? 1 : 0;
  data.headlightsOn = aircraft.headlightsOn ? 1 : 0;
  data.aileron = aircraft.aileron;
  data.elevator = aircraft.elevator;
  data.rudder = aircraft.rudder;
  data.flapSelector = aircraft.flapSelector;
  data.flapPositionDegrees = aircraft.flapPositionDegrees;
  data.brakeLeft = aircraft.brakeLeft;
  data.brakeRight = aircraft.brakeRight;
  data.altitude = aircraft.altitude;
  data.heading = aircraft.heading;
  const hand = entry.hand;
  const choices = hand.choices;
  if (choices !== null && choices !== undefined) {
    data.hasChoices = 1;
    data.choice0 = choices[0] ?? 0;
    data.choice1 = choices[1] ?? 0;
    data.choice2 = choices[2] ?? 0;
    data.choice3 = choices[3] ?? 0;
  }
  data.handFresh = hand.fresh ? 1 : 0;
  const dirs = hand.playerDirections;
  if (dirs !== null && dirs !== undefined) {
    data.hasDirections = 1;
    data.dir0 = dirs[0] ?? 0;
    data.dir1 = dirs[1] ?? 0;
    data.dir2 = dirs[2] ?? 0;
    data.dir3 = dirs[3] ?? 0;
  }
  data.trim = hand.trim ?? 0;
  return data;
}

function snapshotOf(): RenderSnapshot {
  const out = emptySnapshot();
  out.isWaves = activeScenario === WAVES_SCENARIO ? 1 : 0;
  out.trailEpoch = trailEpoch;
  const scene = activeScenario === WAVES_SCENARIO && waves !== null
    ? waves.scene : school?.scene ?? null;
  const entries = scene?.aircraft ?? [];
  const labels = labelsOf();
  const labelIndex = new Map(labels.map((label, i) => [label, i]));
  out.count = entries.length;
  out.selected = Math.max(0,
    entries.findIndex((entry) => entry === scene?.current));
  out.aircraft = entries.map((entry) =>
    aircraftDataOf(entry, labelIndex.get(entry.label) ?? 0));
  if (school !== null) {
    const moment = school.moment;
    out.stage = moment.stage === "hold" ? 1 : 0;
    out.lessonIndex = moment.lessonIndex;
    out.lessonCount = moment.lessonCount;
    out.attempt = moment.attempt;
    out.seconds = moment.seconds;
    out.finished = moment.finished ? 1 : 0;
    out.score = moment.score ?? -1;
    out.scoreByInstructor = moment.scoreByInstructor ? 1 : 0;
    out.flying = moment.flying ? 1 : 0;
    out.controlsMode = moment.controlsMode === "player" ? 0
      : moment.controlsMode === "instructor" ? 1
        : moment.controlsMode === "ai" ? 2 : 3;
    out.instructorAtControls = moment.instructorAtControls ? 1 : 0;
    out.sunk = moment.sunk ? 1 : 0;
    out.lessonScore = school.scores.get(moment.lessonName) ?? -1;
    out.correctionCount = school.correctionRecorder.count;
  }
  if (school !== null) {
    const twin = school.twinAircraft;
    out.phaseIndex = school.phaseIndex;
    if (twin !== null) {
      out.hasTwin = 1;
      out.twinAsi = twin.asi;
      out.twinAltitude = twin.altitude;
      out.twinVsi = twin.vsi;
      out.twinHeading = twin.heading;
      out.twinPitch = twin.pitch;
      out.twinBank = twin.bank;
    }
  }
  if (waves !== null) {
    out.pairCount = waves.pairCount;
    out.aliveCount = waves.aliveCount;
    out.births = waves.births;
    out.obituaries = waves.obituaries;
    out.flockSize = waves.flockSize;
    out.simSeconds = waves.simSeconds;
    out.singularityRounds = waves.singularityRounds;
    out.wavesInstructorAtControls =
      waves.selectedInstructorAtControls ? 1 : 0;
  }
  out.physicsErrorCount = physicsErrorCount;
  out.physicsPumpMs = physicsPumpMs;
  return out;
}

/** Clear trace/trail state for a new lesson or attempt. */
function resetTraceState(): void {
  traceRing?.reset();
  lastTraceTick = -1;
  trailEpoch += 1;
}

/** RESTART: clear every ring buffer's values and reset sequence indices. */
function resetRings(): void {
  ring?.reset();
  traceRing?.reset();
  lastTraceTick = -1;
  trailEpoch += 1;
  astraMonitor = null;
  astraSubjectAircraft = null;
  astraModel = null;
  lastAstraDecision = -1;
}

function publishStatus(force = false): void {
  const status = statusOf();
  const key = JSON.stringify(status);
  if (!force && key === lastStatusKey) {
    return;
  }
  lastStatusKey = key;
  ctx.postMessage({ type: "status", status });
}

function publishTrace(): void {
  if (traceRing === null) {
    return;
  }
  const trace = activeScenario === WAVES_SCENARIO
    ? waves?.controlTrace ?? null : school?.controlTrace ?? null;
  const frames = trace?.frames ?? [];
  const frame = frames[frames.length - 1];
  if (frame === undefined || frame.tick === lastTraceTick) {
    return;
  }
  if (lastTraceTick >= 0 && frame.tick !== lastTraceTick + 1) {
    // New attempt / selected drone: clear the shared history before the
    // first frame of the new trace.
    traceRing.reset();
    trailEpoch += 1;
  }
  lastTraceTick = frame.tick;
  traceRing.publish({
    tick: frame.tick,
    pic: frame.pic,
    student: frame.student,
    surfaceAoA: frame.surfaceAoA,
    outputs: frame.outputs,
  });
}

function publishAstra(force = false): void {
  const subject = activeScenario === WAVES_SCENARIO
    ? waves?.selectedMonitorSubject ?? null
    : school?.monitorSubject ?? null;
  const model = activeScenario === WAVES_SCENARIO
    ? waves?.selectedModelSnapshot ?? null
    : school?.activeModelSnapshot ?? null;
  if (subject === null) {
    return;
  }
  let changed = false;
  if (astraMonitor === null || astraSubjectAircraft !== subject.aircraft) {
    astraMonitor = new AstraMonitor(DEFAULT_PROFILE, undefined, null, model);
    astraSubjectAircraft = subject.aircraft;
    astraModel = model;
    lastAstraDecision = -1;
    changed = true;
  } else if (model !== astraModel) {
    astraModel = model;
    astraMonitor.setSnapshot(model);
    changed = true;
  }
  const snapshot = astraMonitor.update(subject.aircraft, subject.tick,
    subject.missionName, subject.phaseIndex);
  if (snapshot !== null
      && (force || changed || snapshot.decisionCount !== lastAstraDecision)) {
    lastAstraDecision = snapshot.decisionCount;
    const stateView = activeScenario === WAVES_SCENARIO
      ? waves?.selectedStateView ?? null
      : school?.aircraftStateView ?? null;
    const label = activeScenario === WAVES_SCENARIO
      ? waves?.scene.current?.label ?? "" : "Aircraft";
    ctx.postMessage({
      type: "astra", snapshot, stateView,
      scenario: activeScenario, label,
    });
  }
}

function publishSnapshot(nowMs: number): void {
  if (ring === null) {
    return;
  }
  publishTrace();
  const data = snapshotOf();
  ring.publishPayload(tick, nowMs, (payload) => {
    writeSnapshot(payload.f64, data);
  });
  publishStatus();
  publishAstra();
}

function stepOnce(nowMs: number): void {
  tick += 1;
  if (activeScenario === WAVES_SCENARIO && waves !== null) {
    waves.step();
  } else if (school !== null) {
    school.step();
  }
  publishSnapshot(nowMs);
}

let pumpFailed = false;

function pump(): void {
  const pumpStart = pumpNowMs();
  try {
    const now = commonNowMs();
    const wall = simulationWallSeconds(now, lastTimeMs);
    lastTimeMs = now;
    if (!playing) {
      return;
    }
    const advance = advancePhysics(wall, speed, accumulator, PHYSICS_DT,
     MAX_PHYSICS_STEPS_PER_FRAME);
    accumulator = advance.accumulator;
    if (advance.overrun) {
      physicsErrorCount += 1;
    }
    for (let i = 0; i < advance.steps; i++) {
      stepOnce(commonNowMs());
    }
  } catch (error) {
    console.log("Pump failed", error);
    if (!pumpFailed) {
      pumpFailed = true;
      physicsErrorCount += 1;
      ctx.postMessage({
        type: "error",
        message: `Physics Thread pump failed: ${
          error instanceof Error ? error.stack ?? error.message : String(error)}`,
      });
    }
  } finally {
    physicsPumpMs = Math.max(0, pumpNowMs() - pumpStart);
  }
}

function applyScenario(id: string): void {
  activeScenario = id;
  if (id === WAVES_SCENARIO) {
    if (waves === null && seed !== null && brain !== null) {
      waves = new WavesShow(seed, brain, students);
    }
  } else if (school !== null) {
    if (id === FREE_FLIGHT_SCENARIO) {
      school.enterFreeFlight("runway");
    } else if (id === FREE_FLIGHT_1500_SCENARIO) {
      school.enterFreeFlight("1500");
    } else {
      school.switchToManeuver(id);
    }
  }
  resetTraceState();
  publishStatus(true);
  publishSnapshot(commonNowMs());
}

function restartSimulation(): void {
  if (activeScenario === WAVES_SCENARIO) {
    if (seed !== null && brain !== null) {
      waves = new WavesShow(seed, brain, students);
    }
  } else if (school !== null) {
    if (activeScenario === FREE_FLIGHT_SCENARIO) {
      school.restartFreeFlight();
    } else if (activeScenario === FREE_FLIGHT_1500_SCENARIO) {
      school.restartFreeFlight();
    } else {
      school.switchToManeuver(activeScenario);
    }
  }
  resetRings();
  publishStatus(true);
  publishSnapshot(commonNowMs());
}

function handleCommand(command: PhysicsCommand): void {
  switch (command.type) {
    case "scenario":
      applyScenario(command.id);
      break;
    case "seating":
      playerInput.clear();
      if (command.target === "waves") {
        waves?.setSeating(command.pic, command.secondSeat);
      } else {
        school?.setSeating(command.pic, command.secondSeat);
      }
      publishSnapshot(commonNowMs());
      publishAstra(true);
      break;
    case "select":
      if (activeScenario === WAVES_SCENARIO) {
        waves?.scene.selectLabel(command.label);
      } else {
        school?.scene.selectLabel(command.label);
      }
      publishSnapshot(commonNowMs());
      publishAstra(true);
      break;
    case "restart":
      restartSimulation();
      break;
    case "next":
      school?.skipToNextManeuver();
      resetTraceState();
      publishStatus(true);
      publishSnapshot(commonNowMs());
      break;
    case "play":
      playing = command.playing;
      lastTimeMs = commonNowMs();
      break;
    case "pump":
      pump();
      break;
    case "speed":
      speed = Number.isFinite(command.value) ? Math.max(0, command.value) : 1;
      break;
    case "input":
      playerInput.setKey(command.code, command.down);
      break;
    case "clearInput":
      playerInput.clear();
      break;
    case "headlights": {
      const scene = activeScenario === WAVES_SCENARIO
        ? waves?.scene ?? null : school?.scene ?? null;
      const entry = command.label !== undefined
        ? scene?.aircraft.find((e) => e.label === command.label) ?? null
        : scene?.current ?? null;
      entry?.aircraft.toggleHeadlights();
      publishSnapshot(commonNowMs());
      break;
    }
    case "corrections": {
      if (school === null || brain === null) {
        ctx.postMessage({
          type: "corrections", requestId: command.requestId,
          filename: "corrections.csv", csv: "",
        });
        break;
      }
      const exported = buildCorrectionExport(school.correctionRecorder, {
        students: students.map((snapshot, index) => ({
          id: index + 1, snapshot,
        })),
        ai: brain,
        pretraining: {
          checkpoint: "weights/unified-tensor-network.csv",
          trainingSeed: brain.trainingSeed ?? null,
          students: students.length,
        },
      });
      ctx.postMessage({
        type: "corrections",
        requestId: command.requestId,
        filename: correctionFilename(exported.exportedAt),
        csv: correctionsCsv(exported),
      });
      break;
    }
    case "stop":
      if (timer !== null) {
        clearInterval(timer);
        timer = null;
      }
      break;
  }
}

function init(message: PhysicsInitMessage): void {
  ring = new SharedSnapshotRing(message.snapshotSab);
  traceRing = new SharedControlTraceRing(message.traceSab);
  seed = message.seed;
  brain = message.brain;
  students = message.students;
  aiEnabled = message.aiEnabled;
  const curriculum = new FlightSchool(
    new FlightInstruments(TRIM_SPEED), undefined, {
      synchronousDryRun: false,
      instructorData: message.instructorData,
    });
  school = new FlightSchoolShow(curriculum, message.brain, aiEnabled,
    null, students);
  lastTimeMs = commonNowMs();
  lastStatusKey = "";
  publishStatus(true);
  publishSnapshot(commonNowMs());
  ctx.postMessage({ type: "ready", lessonNames: [...curriculum.lessons.keys()] });
  if (timer !== null) {
    clearInterval(timer);
  }
  timer = setInterval(pump, 10);
}

ctx.onmessage = (event: MessageEvent) => {
  try {
    const data = event.data as PhysicsInitMessage | PhysicsCommand;
    if (data.type === "init") {
      init(data);
    } else {
      handleCommand(data);
    }
  } catch (error) {
    ctx.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
