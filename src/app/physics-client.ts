/**
 * Render-thread side of T35: owns the SAB rings and Physics Worker handle,
 * consumes the newest eligible snapshot (lag window), and exposes snapshot-
 * backed school/waves facades so the UI never touches live simulation objects.
 */
import { Scene, type SceneAircraft, type SceneSample } from "./scene.js";
import {
  SharedSnapshotRing, RING_DEFAULT_CAPACITY, RING_DEFAULT_LAG_MS,
  commonNowMs,
} from "./shared-ring.js";
import {
  SharedControlTraceRing, SharedControlTraceView,
} from "./shared-control-trace.js";
import {
  SNAPSHOT_PAYLOAD_BYTES, readSnapshot, type RenderSnapshot,
  type SnapshotAircraftData, type SnapshotStatusStrings,
} from "./physics-snapshot.js";
import type { PhysicsCommand, PhysicsInitMessage, PhysicsWorkerOut }
  from "./physics-worker.js";
import type { AstraSnapshot } from "./astra-monitor.js";
import type { ControlMode } from "../learning/guardian.js";
import type { FlightSchoolShow, SchoolMoment, ShowStage }
  from "./school-show.js";
import type { WavesShow } from "./waves-show.js";
import type { UnifiedNetworkSnapshot } from "../brain/learning/unified-network.js";
import type { InstructorDataFile } from "../learning/instructor-data.js";
import type { Aircraft, HandDecisions } from "../physics/aircraft.js";
import {
  hudDelta, meanReadoutOf, readoutOf, type HudDelta,
} from "./hud-delta.js";
import type { TensorStateView } from "../learning/servo-tensor.js";
import { resolveSeating } from "./seating.js";
import { DRONE_ATTACK_MISSION } from "../learning/mission.js";

const TRAIL_CAP = 1200;
const LINK_RANGE = 180.0;

class SnapshotVec {
  constructor(public x: number, public y: number, public z: number) {}
}

class SnapshotBody {
  readonly position: SnapshotVec;
  readonly velocity: SnapshotVec;
  constructor(readonly data: SnapshotAircraftData) {
    this.position = new SnapshotVec(data.x, data.y, data.z);
    this.velocity = new SnapshotVec(data.velX, data.velY, data.velZ);
  }
  get bodyAxes(): readonly [SnapshotVec, SnapshotVec, SnapshotVec] {
    const d = this.data;
    return [
      new SnapshotVec(d.fwdX, d.fwdY, d.fwdZ),
      new SnapshotVec(d.leftX, d.leftY, d.leftZ),
      new SnapshotVec(d.upX, d.upY, d.upZ),
    ];
  }
}

class SnapshotAircraft {
  readonly body: SnapshotBody;
  constructor(private readonly data: SnapshotAircraftData,
              private readonly onToggleHeadlights: () => void) {
    this.body = new SnapshotBody(data);
  }
  get pitch(): number { return this.data.pitch; }
  get bank(): number { return this.data.bank; }
  get asi(): number { return this.data.asi; }
  get vsi(): number { return this.data.vs; }
  get throttle(): number { return this.data.throttle; }
  get engineOn(): boolean { return this.data.engineOn >= 0.5; }
  get headlightsOn(): boolean { return this.data.headlightsOn >= 0.5; }
  get aileron(): number { return this.data.aileron; }
  get elevator(): number { return this.data.elevator; }
  get rudder(): number { return this.data.rudder; }
  get flapSelector(): number { return this.data.flapSelector; }
  get flapPositionDegrees(): number { return this.data.flapPositionDegrees; }
  get brakeLeft(): number { return this.data.brakeLeft; }
  get brakeRight(): number { return this.data.brakeRight; }
  get altitude(): number { return this.data.altitude; }
  get heading(): number { return this.data.heading; }
  get forward(): readonly [number, number] {
    return [this.data.fwdX, this.data.fwdY];
  }
  toggleHeadlights(): void {
    this.onToggleHeadlights();
  }
}

function handOf(data: SnapshotAircraftData): HandDecisions {
  const choices = data.hasChoices >= 0.5
    ? [data.choice0, data.choice1, data.choice2, data.choice3]
    : null;
  const directions = data.hasDirections >= 0.5
    ? [data.dir0, data.dir1, data.dir2, data.dir3]
    : null;
  return {
    choices,
    fresh: data.handFresh >= 0.5,
    playerDirections: directions,
    trim: data.trim,
  } as HandDecisions;
}

function emptyAircraftData(): SnapshotAircraftData {
  return {
    labelIndex: 0, flying: 0, dead: 0, sunk: 0, outOfBounds: 0,
    x: 0, y: 0, z: 0, fwdX: 1, fwdY: 0, fwdZ: 0,
    leftX: 0, leftY: 1, leftZ: 0, upX: 0, upY: 0, upZ: 1,
    velX: 0, velY: 0, velZ: 0, pitch: 0, bank: 0, asi: 0, vs: 0,
    throttle: 0, engineOn: 0, headlightsOn: 0, aileron: 0, elevator: 0,
    rudder: 0, flapSelector: 0, flapPositionDegrees: 0,
    brakeLeft: 0, brakeRight: 0, trim: 0, altitude: 0, heading: 0,
    hasChoices: 0, choice0: 0, choice1: 0, choice2: 0, choice3: 0,
    handFresh: 0, hasDirections: 0, dir0: 0, dir1: 0, dir2: 0, dir3: 0,
  };
}

interface SnapshotEntryState {
  readonly entries: Map<string, SceneAircraft>;
  readonly trails: Map<string, SceneSample[]>;
  readonly trailTick: Map<string, number>;
}

abstract class RemoteSceneShow {
  readonly scene = new Scene();
  readonly controlTrace: SharedControlTraceView;
  protected snapshot: RenderSnapshot | null = null;
  protected status: SnapshotStatusStrings | null = null;
  private readonly trails = new Map<string, SceneSample[]>();
  private readonly trailTick = new Map<string, number>();
  private trailEpoch = -1;
  private fallback: SceneAircraft | null = null;

  constructor(protected readonly client: PhysicsClient,
              traceSab: SharedArrayBuffer) {
    this.controlTrace = new SharedControlTraceView(traceSab);
  }

  get currentStatus(): SnapshotStatusStrings | null {
    return this.status;
  }

  applyStatus(status: SnapshotStatusStrings): void {
    this.status = status;
    if (this.snapshot !== null) {
      this.updateScene(this.snapshot, status.labels);
    }
  }

  applySnapshot(snapshot: RenderSnapshot,
                status: SnapshotStatusStrings | null): void {
    this.snapshot = snapshot;
    if (status !== null) {
      this.status = status;
    }
    if (snapshot.trailEpoch !== this.trailEpoch) {
      this.trailEpoch = snapshot.trailEpoch;
      this.trails.clear();
      this.trailTick.clear();
    }
    const labels = this.status?.labels ?? [];
    this.updateScene(snapshot, labels);
  }

  private entryOf(data: SnapshotAircraftData, label: string,
                  snapshot: RenderSnapshot): SceneAircraft {
    const aircraft = new SnapshotAircraft(data,
      () => this.client.sendCommand({ type: "headlights", label }));
    let trail = this.trails.get(label);
    if (trail === undefined) {
      trail = [];
      this.trails.set(label, trail);
    }
    const lastTick = this.trailTick.get(label);
    if (lastTick !== snapshot.tick) {
      this.trailTick.set(label, snapshot.tick);
      trail.push({ x: data.x, y: data.y, z: data.z });
      if (trail.length > TRAIL_CAP) {
        trail.shift();
      }
    }
    return {
      label,
      aircraft: aircraft as unknown as Aircraft,
      hand: handOf(data),
      trail,
      flying: data.flying >= 0.5,
      dead: data.dead >= 0.5,
      sunk: data.sunk >= 0.5,
      outOfBounds: data.outOfBounds >= 0.5,
    };
  }

  private updateScene(snapshot: RenderSnapshot,
                      labels: readonly string[]): void {
    const previousLabel = this.scene.current?.label ?? null;
    this.scene.clear();
    for (let i = 0; i < snapshot.aircraft.length; i++) {
      const data = snapshot.aircraft[i]!;
      const label = labels[data.labelIndex] ?? `Aircraft ${i + 1}`;
      this.scene.add(this.entryOf(data, label, snapshot));
    }
    const wanted = previousLabel
      ?? labels[snapshot.selected] ?? labels[0] ?? null;
    if (wanted !== null) {
      this.scene.selectLabel(wanted);
    }
  }

  protected fallbackEntry(): SceneAircraft {
    if (this.fallback === null) {
      const data = emptyAircraftData();
      const aircraft = new SnapshotAircraft(data, () => {});
      this.fallback = {
        label: "Aircraft",
        aircraft: aircraft as unknown as Aircraft,
        hand: handOf(data),
        trail: [],
        flying: false,
        dead: false,
        sunk: false,
        outOfBounds: false,
      };
    }
    return this.fallback;
  }
}

export class RemoteSchoolShow extends RemoteSceneShow {
  readonly scores = new Map<string, number>();
  readonly correctionRecorder: { count: number } = { count: 0 };
  private snapshotValue: RenderSnapshot | null = null;

  constructor(client: PhysicsClient, traceSab: SharedArrayBuffer) {
    super(client, traceSab);
  }

  override applySnapshot(snapshot: RenderSnapshot,
                         status: SnapshotStatusStrings | null): void {
    this.snapshotValue = snapshot;
    this.correctionRecorder.count = snapshot.correctionCount;
    super.applySnapshot(snapshot, status);
    const lesson = this.moment.lessonName;
    if (snapshot.lessonScore >= 0 && lesson !== "") {
      this.scores.set(lesson, snapshot.lessonScore);
    }
  }

  get moment(): SchoolMoment {
    const s = this.snapshotValue;
    const st = this.status?.school;
    const controlsMode: ControlMode = s === null ? "ai"
      : s.controlsMode === 0 ? "player"
        : s.controlsMode === 1 ? "instructor" : "ai";
    return {
      stage: (s?.stage === 1 ? "hold" : "flight") as ShowStage,
      narration: st?.narration ?? "",
      lessonName: st?.lessonName ?? "",
      lessonIndex: s?.lessonIndex ?? 0,
      lessonCount: s?.lessonCount ?? 0,
      attempt: s?.attempt ?? 0,
      seconds: s?.seconds ?? 0,
      goalName: st?.goalName ?? "",
      elementName: st?.elementName ?? "",
      finished: (s?.finished ?? 0) >= 0.5,
      score: s === null || s.score < 0 ? null : s.score,
      scoreByInstructor: (s?.scoreByInstructor ?? 0) >= 0.5,
      flying: (s?.flying ?? 0) >= 0.5,
      controlsMode,
      picLabel: st?.picLabel ?? "",
      secondSeatLabel: st?.secondSeatLabel ?? "",
      studentLabel: st?.studentLabel ?? "",
      instructorAtControls: (s?.instructorAtControls ?? 0) >= 0.5,
      sunk: (s?.sunk ?? 0) >= 0.5,
      failureReason: st?.failureReason ?? null,
      failedWaypoint: st?.failedWaypoint ?? null,
    };
  }

  get wiki(): {
    title: string; goal: string; elements: readonly string[];
    goals: readonly string[];
  } {
    return this.status?.school.wiki ?? {
      title: "", goal: "", elements: [], goals: [],
    };
  }

  get picValue(): string { return this.status?.school.picValue ?? ""; }
  get secondSeatValue(): string {
    return this.status?.school.secondSeatValue ?? "";
  }
  get studentValue(): string { return this.secondSeatValue; }
  get currentScenarioName(): string {
    return this.status?.school.currentScenario ?? "";
  }
  currentScenario(): string { return this.currentScenarioName; }
  get aircraftEntry(): SceneAircraft {
    return this.scene.current ?? this.scene.aircraft[0] ?? this.fallbackEntry();
  }
  get flyingEntry(): SceneAircraft { return this.aircraftEntry; }
  get aircraftStateView(): TensorStateView | null {
    return this.client.astraStateView;
  }
  get monitorSubject(): {
    aircraft: Aircraft; tick: number;
    missionName: string; phaseIndex: number;
  } | null {
    if (this.snapshotValue === null || !this.moment.flying) {
      return null;
    }
    return {
      aircraft: this.aircraftEntry.aircraft,
      tick: this.snapshotValue.tick,
      missionName: this.moment.lessonName,
      phaseIndex: this.snapshotValue.phaseIndex,
    };
  }
  get activeModelSnapshot(): UnifiedNetworkSnapshot {
    return this.client.modelForSeating(this.picValue, this.secondSeatValue);
  }
  get picVsStudentDelta(): HudDelta | null {
    const s = this.snapshotValue;
    if (s === null || s.hasTwin < 0.5 || !this.moment.flying) {
      return null;
    }
    return hudDelta(readoutOf(this.aircraftEntry.aircraft), {
      asi: s.twinAsi,
      altitude: s.twinAltitude,
      vsi: s.twinVsi,
      heading: s.twinHeading,
      pitch: s.twinPitch,
      bank: s.twinBank,
    });
  }
  get instructorDelta(): HudDelta | null {
    return this.picVsStudentDelta;
  }
  get controlsValue(): string { return this.picValue; }
  get picModelSnapshot(): UnifiedNetworkSnapshot | null {
    if (this.moment.controlsMode !== "ai") {
      return null;
    }
    return this.client.modelForSeating(this.picValue, this.secondSeatValue);
  }

  setSeating(pic: string, secondSeat: string): void {
    this.client.sendCommand({ type: "seating", target: "school",
      pic, secondSeat });
  }
  setPic(value: string): void {
    this.client.sendCommand({ type: "seating", target: "school",
      pic: value, secondSeat: this.secondSeatValue || "none" });
  }
  setSecondSeat(value: string): void {
    this.client.sendCommand({ type: "seating", target: "school",
      pic: this.picValue || "ai", secondSeat: value });
  }
  setStudentChoice(value: string): void { this.setSecondSeat(value); }
  setControlsMode(mode: ControlMode): void {
    this.setPic(mode === "player" ? "player"
      : mode === "instructor" ? "instructor" : "ai");
  }
  flyLesson(name: string): void {
    this.client.sendCommand({ type: "scenario", id: name });
  }
  switchToManeuver(name: string): void { this.flyLesson(name); }
  enterFreeFlight(kind: "runway" | "1500" = "runway"): void {
    this.client.sendCommand({
      type: "scenario",
      id: kind === "1500" ? "free-flight-1500" : "free-flight",
    });
  }
  restartFreeFlight(): void {
    this.client.sendCommand({ type: "restart" });
  }
  skipToNextManeuver(): void {
    this.client.sendCommand({ type: "next" });
  }
  reportRows(_golden: readonly {
    lesson: string; attempts: number; score: number;
    goals: readonly { label: string; fraction: number }[];
  }[]): Array<{
    lesson: string; attempts: number; score: number | null;
    grade: string | null; goals: string;
    goldenScore: number | null; exact: boolean | null;
  }> {
    return [];
  }
}

export class RemoteWavesShow extends RemoteSceneShow {
  get pairCount(): number { return this.snapshot?.pairCount ?? 0; }
  get aliveCount(): number { return this.snapshot?.aliveCount ?? 0; }
  get births(): number { return this.snapshot?.births ?? 0; }
  get obituaries(): number { return this.snapshot?.obituaries ?? 0; }
  get flockSize(): number { return this.snapshot?.flockSize ?? 0; }
  get simSeconds(): number { return this.snapshot?.simSeconds ?? 0; }
  get singularityGoal(): string {
    return this.status?.waves.singularityGoal ?? "";
  }
  get singularityRounds(): number {
    return this.snapshot?.singularityRounds ?? 0;
  }
  get wiki(): {
    title: string; goal: string; elements: readonly string[];
    goals: readonly string[];
  } {
    return this.status?.waves.wiki ?? {
      title: "", goal: "", elements: [], goals: [],
    };
  }
  get selectedSeating(): { pic: string; secondSeat: string } | null {
    return this.status?.waves.selectedSeating ?? null;
  }
  get selectedStateView(): TensorStateView | null {
    return this.client.astraStateView;
  }
  get selectedMonitorSubject(): {
    aircraft: Aircraft; tick: number;
    missionName: string; phaseIndex: number;
  } | null {
    const current = this.scene.current;
    if (current === null || this.snapshot === null) {
      return null;
    }
    return {
      aircraft: current.aircraft,
      tick: this.snapshot.tick,
      missionName: DRONE_ATTACK_MISSION,
      phaseIndex: 0,
    };
  }
  get selectedModelSnapshot(): UnifiedNetworkSnapshot | null {
    const seating = this.selectedSeating;
    if (seating === null) {
      return null;
    }
    return this.client.modelForSeating(seating.pic, seating.secondSeat);
  }
  get carpetDelta(): HudDelta | null {
    const current = this.scene.current;
    if (current === null) {
      return null;
    }
    const live = this.scene.aircraft.filter((entry) =>
      entry.flying && !entry.dead && !entry.sunk);
    if (live.length < 2 || !live.includes(current)) {
      return null;
    }
    const mean = meanReadoutOf(live.map((entry) => entry.aircraft));
    if (mean === null) {
      return null;
    }
    return hudDelta(readoutOf(current.aircraft), mean);
  }
  get selectedControlsMode(): ControlMode | null {
    const seating = this.selectedSeating;
    return seating === null ? null
      : resolveSeating(seating.pic, seating.secondSeat).mode;
  }
  get selectedInstructorAtControls(): boolean {
    return (this.snapshot?.wavesInstructorAtControls ?? 0) >= 0.5;
  }
  get defaultControlsMode(): ControlMode { return "player"; }
  get modelSnapshots(): readonly UnifiedNetworkSnapshot[] {
    return this.client.modelSnapshots;
  }

  setSeating(pic: string, secondSeat: string): void {
    this.client.sendCommand({ type: "seating", target: "waves",
      pic, secondSeat });
  }
  setControlsMode(mode: ControlMode): void {
    const pic = mode === "player" ? "player"
      : mode === "instructor" ? "instructor" : "ai";
    this.setSeating(pic, this.selectedSeating?.secondSeat ?? "none");
  }
  links(): Array<{ a: SceneAircraft; b: SceneAircraft }> {
    const entries = this.scene.aircraft;
    const links: Array<{ a: SceneAircraft; b: SceneAircraft }> = [];
    for (let i = 0; i < entries.length; i++) {
      for (let j = i + 1; j < entries.length; j++) {
        const a = entries[i]!;
        const b = entries[j]!;
        const pa = a.aircraft.body.position;
        const pb = b.aircraft.body.position;
        if (Math.hypot(pa.x - pb.x, pa.y - pb.y, pa.z - pb.z) <= LINK_RANGE) {
          links.push({ a, b });
        }
      }
    }
    return links;
  }
}

export interface PhysicsClientOptions {
  readonly seed: { readonly state: string; readonly inc: string } | null;
  readonly brain: UnifiedNetworkSnapshot;
  readonly students: readonly UnifiedNetworkSnapshot[];
  readonly aiEnabled: boolean;
  readonly instructorData: InstructorDataFile | null;
}

export class PhysicsClient {
  readonly snapshotRing: SharedSnapshotRing;
  readonly traceRing: SharedControlTraceRing;
  readonly school: RemoteSchoolShow;
  readonly waves: RemoteWavesShow;
  readonly sab: SharedArrayBuffer;
  readonly traceSab: SharedArrayBuffer;
  private readonly worker: Worker;
  private readonly outputBytes: Uint8Array;
  private readonly outputF64: Float64Array;
  private readonly correctionRequests = new Map<number,
    (result: { filename: string; csv: string }) => void>();
  private nextRequestId = 1;
  private lastSnapshot: RenderSnapshot | null = null;
  lessonNames: readonly string[] = [];
  astraSnapshot: AstraSnapshot | null = null;
  astraStateView: TensorStateView | null = null;
  lastError: string | null = null;
  pumpSent = 0;
  statusMessages = 0;
  astraMessages = 0;
  readonly brain: UnifiedNetworkSnapshot;
  readonly students: readonly UnifiedNetworkSnapshot[];

  private constructor(options: PhysicsClientOptions,
                       onReady: (client: PhysicsClient) => void,
                       onError: (error: Error) => void) {
    this.brain = options.brain;
    this.students = options.students;
    const reportError = (error: Error): void => {
      this.lastError = error.message;
      onError(error);
      console.error(error.message);
      try {
        let el = document.getElementById("physics-error");
        if (el === null) {
          el = document.createElement("pre");
          el.id = "physics-error";
          el.style.cssText = "position:fixed;left:8px;bottom:8px;z-index:9999;"
            + "max-width:60vw;padding:6px 8px;color:#ffb4b4;"
            + "background:rgba(20,0,0,.85);font:11px monospace;white-space:pre-wrap";
          document.body.appendChild(el);
        }
        el.textContent = error.message;
      } catch { /* non-DOM */ }
    };
    (window as unknown as { __skynerdDebug?: () => unknown }).__skynerdDebug =
      () => ({
        error: this.lastError,
        ready: this.lessonNames.length > 0,
        snapshotWriteSeq: this.snapshotRing.writeSeq,
        snapshotReadSeq: this.snapshotRing.readSeq,
        traceWriteSeq: this.traceRing.writeSeq,
        lastSnapshotTick: this.lastSnapshot?.tick ?? null,
        lastSnapshotTime: this.lastSnapshot?.timeMs ?? null,
        now: commonNowMs(),
        pumpSent: this.pumpSent,
        statusMessages: this.statusMessages,
        astraMessages: this.astraMessages,
      });
    this.snapshotRing = SharedSnapshotRing.create(RING_DEFAULT_CAPACITY,
      SNAPSHOT_PAYLOAD_BYTES);
    this.traceRing = SharedControlTraceRing.create(600);
    this.sab = this.snapshotRing.sab;
    this.traceSab = this.traceRing.sab;
    this.outputBytes = new Uint8Array(SNAPSHOT_PAYLOAD_BYTES);
    this.outputF64 = new Float64Array(this.outputBytes.buffer);
    this.school = new RemoteSchoolShow(this, this.traceSab);
    this.waves = new RemoteWavesShow(this, this.traceSab);
    this.worker = new Worker(new URL("./physics-worker.js", import.meta.url),
      { type: "module" });
    this.worker.onerror = (event: ErrorEvent) => {
      reportError(new Error(
        `Physics Thread failed: ${event.message || "worker error"}`));
    };
    this.worker.onmessageerror = () => {
      reportError(new Error(
        "Physics Thread message could not be deserialized"));
    };
    this.worker.onmessage = (event: MessageEvent) => {
      const message = event.data as PhysicsWorkerOut;
      if (message.type === "ready") {
        this.lessonNames = message.lessonNames;
        onReady(this);
      } else if (message.type === "status") {
        this.statusMessages += 1;
        this.school.applyStatus(message.status);
        this.waves.applyStatus(message.status);
        if (this.lastSnapshot !== null) {
          this.school.applySnapshot(this.lastSnapshot, message.status);
          this.waves.applySnapshot(this.lastSnapshot, message.status);
        }
      } else if (message.type === "astra") {
        this.astraMessages += 1;
        this.astraSnapshot = message.snapshot;
        this.astraStateView = message.stateView;
      } else if (message.type === "corrections") {
        const resolve = this.correctionRequests.get(message.requestId);
        this.correctionRequests.delete(message.requestId);
        resolve?.({ filename: message.filename, csv: message.csv });
      } else if (message.type === "error") {
        reportError(new Error(message.message));
      }
    };
    const init: PhysicsInitMessage = {
      type: "init",
      snapshotSab: this.sab,
      traceSab: this.traceSab,
      seed: options.seed,
      brain: options.brain,
      students: options.students,
      aiEnabled: options.aiEnabled,
      instructorData: options.instructorData,
    };
    this.worker.postMessage(init);
  }

  static create(options: PhysicsClientOptions): Promise<PhysicsClient> {
    return new Promise((resolve, reject) => {
      let settled = false;
      const client = new PhysicsClient(options, (ready) => {
        if (!settled) {
          settled = true;
          resolve(ready);
        }
      }, (error) => {
        if (!settled) {
          settled = true;
          reject(error);
        }
      });
      void client;
    });
  }

  sendCommand(command: PhysicsCommand): void {
    if (command.type === "scenario" || command.type === "restart"
        || command.type === "next" || command.type === "seating"
        || command.type === "select") {
      this.astraSnapshot = null;
      this.astraStateView = null;
    }
    this.worker.postMessage(command);
  }

  get modelSnapshots(): readonly UnifiedNetworkSnapshot[] {
    return [this.brain, ...this.students];
  }

  modelForSeating(pic: string, secondSeat: string): UnifiedNetworkSnapshot {
    const resolved = resolveSeating(pic, secondSeat);
    if (resolved.mode === "ai" && resolved.brainIndex > 0) {
      return this.students[resolved.brainIndex - 1] ?? this.brain;
    }
    const second = resolved.secondSeatBrainIndex;
    if (second !== null && second > 0) {
      return this.students[second - 1] ?? this.brain;
    }
    return this.brain;
  }

  sendInput(code: string, down: boolean): void {
    this.sendCommand({ type: "input", code, down });
  }

  clearInput(): void {
    this.sendCommand({ type: "clearInput" });
  }

  /** Latest monotonic physics error count carried by the snapshot ring. */
  get physicsErrorCount(): number {
    return this.lastSnapshot?.physicsErrorCount ?? 0;
  }

  /** Duration of the last physics pump, milliseconds. */
  get physicsPumpMs(): number {
    return this.lastSnapshot?.physicsPumpMs ?? 0;
  }

  /** Render-thread snapshot read: newest eligible within the lag window. */
  consumeSnapshot(nowMs: number = commonNowMs(),
                  lagMs: number = RING_DEFAULT_LAG_MS): boolean {
    // Wake the worker even if a host throttles/suspends worker timers
    // (Safari can pause Worker setInterval with devtools/open/idle).
    this.worker.postMessage({ type: "pump" });
    this.pumpSent += 1;
    const result = this.snapshotRing.readNewestEligible(nowMs, lagMs,
      this.outputBytes);
    if (!result.found) {
      return false;
    }
    const snapshot = readSnapshot(this.outputF64, result.tick, result.timeMs);
    this.lastSnapshot = snapshot;
    this.school.applySnapshot(snapshot, this.school.currentStatus);
    this.waves.applySnapshot(snapshot, this.waves.currentStatus);
    return true;
  }

  requestCorrections(): Promise<{ filename: string; csv: string }> {
    const requestId = this.nextRequestId++;
    return new Promise((resolve) => {
      this.correctionRequests.set(requestId, resolve);
      this.sendCommand({ type: "corrections", requestId });
    });
  }

  terminate(): void {
    this.sendCommand({ type: "stop" });
    this.worker.terminate();
  }
}
