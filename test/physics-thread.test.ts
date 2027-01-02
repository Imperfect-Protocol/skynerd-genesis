/**
 * T35 — Physics Thread SAB ring, snapshot layout, control-trace ring and
 * render-thread wiring.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  SharedSnapshotRing, RING_DEFAULT_CAPACITY, RING_DEFAULT_LAG_MS,
} from "../src/app/shared-ring.js";
import {
  SharedControlTraceRing, SharedControlTraceView,
} from "../src/app/shared-control-trace.js";
import {
  SNAPSHOT_PAYLOAD_BYTES, SNAPSHOT_FLOATS, emptySnapshot, readSnapshot,
  writeSnapshot,
} from "../src/app/physics-snapshot.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { FlightSchool } from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";
import { getUnifiedNetwork, setUnifiedNetwork }
  from "../src/app/weights-store.js";
import { AstraMonitor } from "../src/app/astra-monitor.js";
import type { EmergencyLatch }
  from "../src/brain/learning/emergency-latch.js";
import type { SensorFrame } from "../src/brain/adapters/sensor-frame.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

section("T35 SharedArrayBuffer snapshot ring");
{
  const ring = SharedSnapshotRing.create(4, 16);
  const out = new Uint8Array(16);
  const f64 = new Float64Array(out.buffer);
  const publish = (tick: number, timeMs: number, value: number): number =>
    ring.publishPayload(tick, timeMs, (payload) => {
      payload.f64[0] = value;
    });
  publish(1, 100, 10);
  publish(2, 105, 20);
  publish(3, 110, 30);
  const first = ring.readNewestEligible(125, RING_DEFAULT_LAG_MS, out);
  check("ring drops slots newer than cutoff and returns newest eligible",
    first.found && first.seq === 2 && first.tick === 2
    && f64[0] === 20 && ring.readSeq === 3);
  const second = ring.readNewestEligible(126, 16, out);
  check("ring consumes next eligible slot on later render",
    second.found && second.seq === 3 && f64[0] === 30 && ring.readSeq === 4);
  const newest = ring.readNewestEligible(140, 16, out);
  check("ring leaves newer slots for later and drops stale updates",
    !newest.found && f64[0] === 30 && ring.readSeq === 4);
  const none = ring.readNewestEligible(150, 16, out);
  check("consumer reuses last snapshot when no new eligible update exists",
    !none.found && f64[0] === 30);

  // Full-ring overwrite: capacity 4, seq 5 overwrites slot 1.
  for (let seq = 4; seq <= 6; seq++) {
    publish(seq, 100 + seq * 10, seq * 10);
  }
  const wrapped = ring.readNewestEligible(1000, 16, out);
  check("full ring overwrites oldest slot and never blocks producer",
    wrapped.found && wrapped.seq === 6 && f64[0] === 60);

  // Torn-read guard: overwrite slot payload without publishing; old seq
  // is invalidated so consumer skips it.
  const small = SharedSnapshotRing.create(1, 16);
  const smallOut = new Uint8Array(16);
  small.publishPayload(1, 100, (p) => { p.f64[0] = 7; });
  small.beginWrite(2, 200); // invalidates seq 1, writes partial payload
  const torn = small.readNewestEligible(1000, 16, smallOut);
  check("torn/overwritten slot is skipped by sequence validation",
    !torn.found && smallOut[0] === 0);
  small.publish(0, 2);
  const recovered = small.readNewestEligible(1000, 16, smallOut);
  check("new valid slot is read after a torn overwrite",
    recovered.found && recovered.seq === 2);
  small.reset();
  const afterReset = small.readNewestEligible(1000, 16, smallOut);
  const resetI32 = new Int32Array(small.sab);
  check("snapshot ring reset clears slots and resets index sequences",
    small.writeSeq === 0 && small.readSeq === 1 && !afterReset.found
    && resetI32[16] === 0
    && new Uint8Array(small.sab).slice(64).every((byte) => byte === 0));
  small.publishPayload(1, 200, (p) => { p.f64[0] = 99; });
  resetI32[1] = 4; // stale readSeq from before a concurrent reset
  const raced = small.readNewestEligible(1000, 16, smallOut);
  check("consumer clamps a stale readSeq after a concurrent reset",
    raced.found && raced.seq === 1
    && new Float64Array(smallOut.buffer)[0] === 99
    && small.readSeq === 2);
}

section("T35 fixed snapshot layout");
{
  const data = emptySnapshot();
  data.count = 1;
  data.selected = 0;
  data.lessonIndex = 3;
  data.attempt = 2;
  data.seconds = 12.5;
  data.score = 4.25;
  data.pairCount = 7;
  data.hasTwin = 1;
  data.twinAsi = 22;
  data.twinAltitude = 400;
  data.twinVsi = -1.5;
  data.twinHeading = 0.5;
  data.twinPitch = 0.05;
  data.twinBank = 0.1;
  data.wavesInstructorAtControls = 1;
  data.phaseIndex = 4;
  data.trailEpoch = 9;
  const ac = {
    labelIndex: 1, flying: 1, dead: 0, sunk: 0, outOfBounds: 0,
    x: 1, y: 2, z: 3, fwdX: 1, fwdY: 0, fwdZ: 0,
    leftX: 0, leftY: 1, leftZ: 0, upX: 0, upY: 0, upZ: 1,
    velX: 4, velY: 5, velZ: 6, pitch: 0.1, bank: -0.2, asi: 30, vs: 1,
    throttle: 0.8, engineOn: 1, headlightsOn: 1, aileron: 0.01,
    elevator: -0.02, rudder: 0.03, flapSelector: 1,
    flapPositionDegrees: 10, brakeLeft: 0, brakeRight: 0,
    trim: 0.04, altitude: 300, heading: 1.5,
    hasChoices: 1, choice0: 1, choice1: 2, choice2: 3, choice3: 4,
    handFresh: 1, hasDirections: 1, dir0: 1, dir1: -1,
    dir2: 0, dir3: 1,
  };
  data.aircraft = [ac];
  const f64 = new Float64Array(SNAPSHOT_FLOATS);
  writeSnapshot(f64, data);
  const read = readSnapshot(f64, 42, 999);
  const r = read.aircraft[0]!;
  check("snapshot round-trips fixed typed fields without objects",
    SNAPSHOT_PAYLOAD_BYTES === SNAPSHOT_FLOATS * 8
    && read.tick === 42 && read.timeMs === 999
    && read.lessonIndex === 3 && read.attempt === 2
    && read.seconds === 12.5 && read.score === 4.25
    && read.pairCount === 7
    && read.hasTwin === 1 && read.twinAsi === 22
    && read.twinAltitude === 400 && read.twinVsi === -1.5
    && read.twinHeading === 0.5 && read.twinPitch === 0.05
    && read.twinBank === 0.1 && read.wavesInstructorAtControls === 1
    && read.phaseIndex === 4 && read.trailEpoch === 9
    && r.labelIndex === 1 && r.x === 1 && r.y === 2 && r.z === 3
    && r.velZ === 6 && r.flapPositionDegrees === 10
    && r.hasChoices === 1 && r.choice3 === 4 && r.dir1 === -1);
}

section("T35 separate SAB control-trace ring");
{
  const ring = SharedControlTraceRing.create(3);
  const frame = (tick: number, value: number) => ({
    tick,
    pic: [value, 0, 0, 0.8],
    student: tick % 2 === 0 ? null : [0.1, 0.2, 0.3, 0.7],
    surfaceAoA: { left_wing: value * 0.1, right_wing: -value * 0.1 },
    outputs: {
      InertialTensor: [
        { label: "ASI", value: value, classFraction: 0.25 },
        { label: "VSI", value: 0.1 },
      ],
      ExecutiveTensor: [{ label: "X", value: 0.5 }],
    },
  });
  ring.publish(frame(1, 0.1));
  ring.publish(frame(2, 0.2));
  ring.publish(frame(3, 0.3));
  ring.publish(frame(4, 0.4));
  const frames = ring.readFrames();
  check("control-trace ring wraps at capacity and preserves chronological frames",
    frames.length === 3
    && frames[0]!.tick === 2 && frames[2]!.tick === 4
    && frames[2]!.pic[0] === 0.4
    && Math.abs(frames[2]!.surfaceAoA.left_wing! - 0.04) < 1e-9
    && frames[0]!.student === null && frames[1]!.student !== null
    && Math.abs(frames[2]!.outputs.InertialTensor![0]!.value - 0.4) < 1e-9
    && frames[2]!.outputs.InertialTensor![0]!.classFraction === 0.25
    && frames[2]!.outputs.InertialTensor![1]!.classFraction === undefined
    && Math.abs(frames[2]!.outputs.ExecutiveTensor![0]!.value - 0.5) < 1e-9);
  const view = new SharedControlTraceView(ring.sab);
  const beforeReset = view.frames[0]!.outputs.ExecutiveTensor![0]!.value;
  ring.reset();
  const traceResetBytes = new Uint8Array(ring.sab);
  check("control-trace ring clears slots and resets sequence on new attempt",
    ring.writeSeq === 0 && ring.readFrames().length === 0
    && traceResetBytes.slice(64).every((byte) => byte === 0)
    && beforeReset === 0.5);
  ring.publish(frame(1, 0.9));
  check("trace view invalidates cache when reset rewinds the same writeSeq",
    view.frames.length === 1
    && Math.abs(view.frames[0]!.pic[0]! - 0.9) < 1e-9);
}

section("T35 worker tensor plots have model weights");
{
  const baseline = getUnifiedNetwork();
  if (baseline === null) {
    throw new Error("test: unified network weights not loaded");
  }
  setUnifiedNetwork(null);
  try {
    const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
      undefined, { instructorData: null, synchronousDryRun: false });
    const show = new FlightSchoolShow(school, baseline, true, null, []);
    show.flyLesson("takeoff");
    for (let tick = 0; tick < 120; tick++) {
      show.step();
    }
    const last = show.controlTrace.frames.at(-1);
    const outputs = last?.outputs ?? {};
    const anyPositive = (id: string): boolean =>
      (outputs[id] ?? []).some((sample) => sample.value > 0);
    const finite = (id: string): boolean =>
      (outputs[id] ?? []).length > 0
      && (outputs[id] ?? []).every((sample) =>
        Number.isFinite(sample.value));
    check("tensor plots stay populated without the global weights store",
      anyPositive("InteroceptiveTensor")
      && anyPositive("ManoeuvreTensor")
      && anyPositive("SkillsTensor")
      && finite("IntuitionTensor")
      && (outputs.ManoeuvreTensor ?? []).some((sample) =>
        sample.label === "SELECT" && sample.value > 0)
      && (outputs.ExecutiveTensor ?? []).some((sample) =>
        Math.abs(sample.value - 0.5) > 1e-6));
  } finally {
    setUnifiedNetwork(baseline);
  }
}

section("T35 restart resets urgency chart state");
{
  const monitor = new AstraMonitor();
  const latch = (monitor as unknown as {
    chartEmergencyLatch: EmergencyLatch;
  }).chartEmergencyLatch;
  latch.update(1.0, { dt: 0.01, tick: 0,
    get: () => undefined } as unknown as SensorFrame);
  check("chart urgency latch can be latched by emergency", latch.active);
  monitor.resetChartState();
  check("resetChartState clears the urgency latch for restart",
    !latch.active);
}

section("T35 Physics Thread wiring");
{
  const main = source("../../src/app/main.ts");
  const worker = source("../../src/app/physics-worker.ts");
  const client = source("../../src/app/physics-client.ts");
  check("render loop consumes snapshots and never steps physics/AI directly",
    main.includes("state.physics?.consumeSnapshot()")
    && main.includes("PhysicsClient.create")
    && !main.includes("state.school?.step()")
    && !main.includes("state.waves?.step()")
    && !main.includes("advancePhysics")
    && !main.includes("simulationWallSeconds")
    && main.includes("assertSharedMemoryAvailable()")
    && main.includes("crossOriginIsolated"));
  check("worker runs fixed 100 Hz physics with 100-step cap",
    worker.includes("const PHYSICS_DT = 0.01")
    && worker.includes("advancePhysics(wall, speed, accumulator, PHYSICS_DT")
    && worker.includes("MAX_PHYSICS_STEPS_PER_FRAME")
    && worker.includes("simulationWallSeconds(now, lastTimeMs)")
    && worker.includes("setInterval(pump, 10)")
    && worker.includes('case "pump":')
    && worker.includes("Physics Thread pump failed")
    && client.includes('type: "pump"')
    && worker.includes("SharedSnapshotRing")
    && worker.includes("SharedControlTraceRing"));
  check("client uses the SAB lag-window consumer and worker protocol",
    client.includes("readNewestEligible(nowMs, lagMs")
    && client.includes("RING_DEFAULT_LAG_MS")
    && client.includes('new Worker(new URL("./physics-worker.js"')
    && client.includes("sendCommand")
    && client.includes("requestCorrections"));
  check("physics ring pop never blocks and reuses the last snapshot",
    !client.includes("Atomics.wait(") && !client.includes("waitAsync(")
    && !source("../../src/app/shared-ring.ts").includes("Atomics.wait(")
    && !source("../../src/app/shared-ring.ts").includes("waitAsync(")
    && client.includes("this.lastSnapshot = snapshot")
    && client.includes("if (!result.found)")
    && client.includes("return false;")
    && main.includes("state.physics?.consumeSnapshot()")
    && RING_DEFAULT_CAPACITY >= 256
    && client.includes("SharedSnapshotRing.create(RING_DEFAULT_CAPACITY")
    && !worker.includes("Atomics.wait(")
    && !worker.includes("waitAsync("));
  const chart = source("../../src/app/control-chart.ts");
  check("chart always keeps tensor plot faces laid out when trace is empty",
    chart.includes("TENSOR_SERIES_LABELS")
    && chart.includes("const showTensors = latest === undefined")
    && chart.includes("UNIFIED_TENSOR_IDS.map((id) => ({"));
  check("render-side facades expose snapshot-backed plots/AI state",
    client.includes("get aircraftStateView(): TensorStateView | null")
    && client.includes("get monitorSubject():")
    && client.includes("get activeModelSnapshot(): UnifiedNetworkSnapshot")
    && client.includes("get picVsStudentDelta(): HudDelta | null")
    && client.includes("get carpetDelta(): HudDelta | null")
    && client.includes("get selectedStateView(): TensorStateView | null")
    && client.includes("modelForSeating")
    && client.includes("this.trails.clear()")
    && client.includes("snapshot.trailEpoch !== this.trailEpoch")
    && worker.includes("out.trailEpoch = trailEpoch")
    && worker.includes("trailEpoch += 1")
    && worker.includes("function resetRings()")
    && worker.includes("function resetTraceState()")
    && worker.includes("ring?.reset()")
    && worker.includes("traceRing?.reset()")
    && worker.includes("astraMonitor = null")
    && worker.includes("resetRings();")
    && source("../../src/app/school-show.ts").includes("this.tensorMonitor.resetChartState()")
    && source("../../src/app/waves-show.ts").includes("this.tensorMonitor.resetChartState()")
    && source("../../src/app/astra-monitor.ts").includes("resetChartState(): void")
    && worker.includes("outputs: frame.outputs")
    && worker.includes('type: "astra"')
    && worker.includes("stateView")
    && worker.includes("traceRing.reset()"));
}

finish("physics-thread.test");
