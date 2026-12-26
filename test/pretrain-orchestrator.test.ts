/**
 * Pre-training: atomic whole lessons, per-lesson sample/iteration
 * consistency, per-lesson accuracy, diagram-aligned tensor rows,
 * generation-barrier GA, persistent identities, and independent
 * deep-copied baseline brains.
 */
import { check, section, finish } from "./harness.js";
import {
  PretrainOrchestrator, PRETRAIN_STUDENTS, PRETRAIN_ELITES,
  PRETRAIN_LESSON_SAMPLES, type PretrainProgress,
} from "../src/app/pretrain-orchestrator.js";
import { StudentSession } from "../src/app/pretrain-session.js";
import {
  pretrainBootRows, pretrainTensorRowSpecs,
} from "../src/app/pretrain-boot-rows.js";
import { ASTRA_CUBE_SPOTS, humanizeLabel } from "../src/app/boot-brain.js";
import {
  cloneUnifiedSnapshot, type UnifiedNetworkSnapshot,
} from "../src/brain/learning/unified-network.js";
import { getUnifiedNetwork } from "../src/app/weights-store.js";
import {
  FlightSchool, FlightElement, Lesson, DESIRE_LEVEL,
  type ElementName,
} from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";

const loadedModel = getUnifiedNetwork();
if (loadedModel === null) {
  throw new Error("test: unified network weights not loaded");
}
const BASE_MODEL = cloneUnifiedSnapshot(loadedModel);

function markerSnapshot(value: number): UnifiedNetworkSnapshot {
  const base = cloneUnifiedSnapshot(BASE_MODEL);
  return {
    ...base,
    interoceptiveBiases: base.interoceptiveBiases.map((entry, index) =>
      index === 0 ? value : entry),
  };
}

function markerOf(snapshot: UnifiedNetworkSnapshot): number {
  return snapshot.interoceptiveBiases[0] ?? -1;
}

class OneTickElement extends FlightElement {
  readonly name: ElementName = "cruise";
  readonly stamp = true;
  constructor() {
    super({ vsTarget: 0.0, bankTarget: 0.0, levelHold: true,
            speedTarget: 80 / 2.23694, rudder: 0.0, throttle: 0.8 });
  }
  done(): boolean {
    return true;
  }
}

/** A stand-in worker: records what the host sends, lets the test
 *  deliver the worker's answers. No real threads (Node tests). */
class FakeWorker {
  sent: Array<Record<string, any>> = [];
  onmessage: ((event: MessageEvent) => void) | null = null;
  snapshots = new Map<number, UnifiedNetworkSnapshot>();
  postMessage(data: Record<string, any>): void {
    this.sent.push(data);
    if (data.type === "requestSnapshots") {
      this.receive({
        type: "snapshots",
        snapshots: [...this.snapshots.entries()].map(([id, snapshot]) => ({
          id, snapshot,
        })),
      });
    }
  }
  receive(data: unknown): void {
    this.onmessage?.({ data } as MessageEvent);
  }
  terminate(): void { /* nothing */ }
  initStudents(): Array<{ id: number; snapshot: UnifiedNetworkSnapshot }> {
    const init = this.sent.find((m) => m.type === "init");
    return init?.students ?? [];
  }
  classMessages(): Array<Record<string, any>> {
    return this.sent.filter((m) => m.type === "class");
  }
  setStudentMessages(): Array<Record<string, any>> {
    return this.sent.filter((m) => m.type === "setStudents");
  }
}

function checkSampleInvariants(progress: PretrainProgress,
                               label: string): void {
  check(`${label}: lesson sample invariants hold`,
    progress.lessons.every((lesson) =>
      lesson.samples === progress.lessonSamples
      && lesson.sample >= 0 && lesson.sample <= lesson.samples
      && !(lesson.completed > 0 && lesson.sample === 0)));
}

section("pre-training: atomic lesson unit");
{
  check("the default fixed lesson sample count is 60,000",
    PRETRAIN_LESSON_SAMPLES === 60_000);
  check("the brain pool is N = 4 students with 2 elites (N + 1 = 5 models)",
    PRETRAIN_STUDENTS === 4 && PRETRAIN_ELITES === 2
    && PRETRAIN_ELITES < PRETRAIN_STUDENTS);
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  school.lessons.set("tiny", new Lesson(
    "tiny", DESIRE_LEVEL, [0, 0, 0], [new OneTickElement()],
    { startKind: "runway", goalId: 99 }));
  const session = new StudentSession(school, ["tiny"], 25, {
    id: 1, snapshot: markerSnapshot(5), rngState: 42n, rngInc: 99n,
  });
  session.startClass();
  let epoch = 0;
  let guard = 0;
  let advancedEarly = false;
  while (session.lessonIndex < 1 && guard < 100) {
    const active = session.advanceTick(epoch++);
    if (!active) {
      break;
    }
    guard += 1;
    if (guard < 25 && session.lessonIndex !== 0) {
      advancedEarly = true;
    }
  }
  const samples = session.lessons.get("tiny");
  check("early ShadowFlight end restarts the SAME lesson (never advances early)",
    session.flightsStarted > 1 && !advancedEarly && guard === 25);
  check("the lesson completes only after exactly N samples",
    session.lessonIndex === 1 && session.lessonSamples === 0
    && samples?.total === 25 && samples?.completed === 1);
  const lessonProgress = session.lessonsSnapshot().find((l) =>
    l.name === "tiny");
  check("the session exposes its own normalized lesson accuracy",
    lessonProgress !== undefined && lessonProgress.accuracy !== null
    && lessonProgress.accuracy >= 0 && lessonProgress.accuracy <= 1);

  const session2 = new StudentSession(school, ["tiny"], 10, {
    id: 2, snapshot: markerSnapshot(5), rngState: 7n, rngInc: 11n,
  });
  session2.startClass();
  session2.advanceTick(0);
  session2.advanceTick(1);
  const before = {
    index: session2.lessonIndex,
    lessonSamples: session2.lessonSamples,
    classSamples: session2.classSamples,
    rng: session2.rng,
  };
  session2.restoreWeights(markerSnapshot(99));
  check("setStudents swaps weights only (identity, dice, lesson progress stay)",
    markerOf(session2.snapshot()) === 99
    && session2.lessonIndex === before.index
    && session2.lessonSamples === before.lessonSamples
    && session2.classSamples === before.classSamples
    && session2.rng === before.rng);
}

section("orchestrator: whole-lesson accounting + generation barrier");
{
  const lessons = ["level_cruise", "takeoff"];
  const workers = [0, 1, 2, 3].map(() => new FakeWorker());
  const baseline = markerSnapshot(42);
  const trainer = new PretrainOrchestrator({
    lessons, lessonSamples: 100, seed: 12345678901234567n,
    baseline, workerFactory: (index) => workers[index] as unknown as Worker,
  });
  trainer.start();

  const initIds = workers.map((worker) =>
    worker.initStudents().map((s) => s.id));
  const allIds = initIds.flat().sort((a, b) => a - b);
  check("four workers split the whole pool of students",
    initIds.length === 4 && allIds.length === PRETRAIN_STUDENTS
    && allIds.every((id, index) => id === index + 1));
  const firstInit = workers[0]!.initStudents()[0]!.snapshot;
  const modelSnapshots = [
    baseline,
    ...workers.flatMap((worker) => worker.initStudents()
      .map((s) => s.snapshot)),
  ];
  check("there are N + 1 = 5 independent brain models (AI + Student 1..4)",
    modelSnapshots.length === PRETRAIN_STUDENTS + 1
    && modelSnapshots.every((snapshot) => markerOf(snapshot) === 42));
  (firstInit.interoceptiveBiases as number[])[0] = 999;
  check("mutating one student's starting snapshot does not leak",
    markerOf(baseline) === 42
    && markerOf(workers[1]!.initStudents()[0]!.snapshot) === 42);
  for (const worker of workers) {
    for (const student of worker.initStudents()) {
      worker.snapshots.set(student.id, markerSnapshot(student.id));
    }
  }
  const firstClass = workers.map((worker) => worker.classMessages()[0]);
  check("the class dispatches to every worker with no random budget",
    firstClass.every((message) => message !== undefined
      && message.type === "class" && !("budget" in message)));

  const report = (worker: FakeWorker, lesson: string | null,
                  lessonSamples: number, completed: Record<string, number>,
                  totals: Record<string, number>,
                  accuracy: Record<string, number> = {}): void => {
    worker.receive({
      type: "progress",
      lessonCount: lessons.length,
      students: worker.initStudents().map((student) => ({
        id: student.id,
        lesson,
        lessonSamples,
        classSamples: 100,
        lessons: lessons.map((name) => ({
          name,
          total: totals[name] ?? 0,
          completed: completed[name] ?? 0,
          accuracy: accuracy[name] ?? null,
        })),
      })),
      gpu: { backend: "cpu", jobsEnqueued: 0, jobsCompleted: 0,
        flushes: 0, samples: 0 },
    });
  };

  for (const worker of workers) {
    report(worker, "level_cruise", 40, {}, {});
  }
  let progress = trainer.snapshot();
  const mid = progress.lessons.find((l) => l.name === "level_cruise");
  check("lesson samples run 0/N..N/N and never exceed N",
    mid !== undefined && mid.sample === 40 && mid.samples === 100
    && mid.completed === 0 && progress.iterations === 0);
  checkSampleInvariants(progress, "mid first lesson");

  // All 10 students complete lesson 1 (10 completions, not 1).
  for (const worker of workers) {
    report(worker, "takeoff", 0, { level_cruise: 1 },
      { level_cruise: 100 }, { level_cruise: 0.5 });
  }
  progress = trainer.snapshot();
  const first = progress.lessons.find((l) => l.name === "level_cruise");
  const second = progress.lessons.find((l) => l.name === "takeoff");
  check("all N students finishing one lesson report N completions",
    first !== undefined && first.completed === PRETRAIN_STUDENTS
    && progress.iterations === PRETRAIN_STUDENTS
    && first.sample === 100 && first.samples === 100);
  check("completed lessons hold N/N and future lessons show 0/N",
    first !== undefined && second !== undefined
    && first.sample === 100 && second.sample === 0);
  check("per-lesson accuracy is the mean of that lesson's grades",
    first !== undefined && first.accuracy !== null
    && Math.abs(first.accuracy - 0.5) < 1e-9
    && second !== undefined && second.accuracy === null);
  check("the generation fill tracks completed student-lessons",
    Math.abs(progress.fraction - 0.5) < 1e-9);
  checkSampleInvariants(progress, "after first lesson");

  // All 10 students complete lesson 2: full 10*K completions.
  for (const worker of workers) {
    report(worker, null, 0, { level_cruise: 1, takeoff: 1 },
      { level_cruise: 100, takeoff: 100 },
      { level_cruise: 0.5, takeoff: 0.75 });
  }
  progress = trainer.snapshot();
  check("one full generation reports N*K completions",
    progress.iterations === PRETRAIN_STUDENTS * lessons.length
    && Math.abs(progress.fraction - 1.0) < 1e-9);
  check("different lessons show their own distinct accuracies",
    progress.lessons.find((l) => l.name === "level_cruise")?.accuracy
      === 0.5
    && progress.lessons.find((l) => l.name === "takeoff")?.accuracy
      === 0.75);
  checkSampleInvariants(progress, "after full generation");

  // No GA before every worker has finished the whole curriculum.
  const classDone = (worker: FakeWorker): void => {
    worker.receive({
      type: "classDone",
      lessonCount: lessons.length,
      results: worker.initStudents().map((student) => ({
        id: student.id,
        fitness: student.id,
        best: [["level_cruise", 3], ["takeoff", 4.5]],
        classSamples: 200,
        lessons: [
          { name: "level_cruise", total: 100, completed: 1, accuracy: 0.5 },
          { name: "takeoff", total: 100, completed: 1, accuracy: 0.75 },
        ],
      })),
    });
  };
  for (let i = 0; i < workers.length - 1; i++) {
    classDone(workers[i]!);
  }
  check("zero setStudents before the last worker finishes the generation",
    workers.every((worker) => worker.setStudentMessages().length === 0));
  classDone(workers[workers.length - 1]!);

  const updates = workers.flatMap((worker) => worker.setStudentMessages());
  const updatedIds = updates.flatMap((message) =>
    (message.students as Array<{ id: number }>).map((s) => s.id))
    .sort((a, b) => a - b);
  check("after the barrier the GA rebreds exactly the N-k non-elites",
    JSON.stringify(updatedIds)
    === JSON.stringify(Array.from({ length: PRETRAIN_STUDENTS - PRETRAIN_ELITES },
      (_, i) => i + 1))
    && PRETRAIN_STUDENTS - updatedIds.length === PRETRAIN_ELITES);
  check("setStudents ships weights only (no identity/rng fields)",
    updates.every((message) => (message.students as Array<Record<string, unknown>>)
      .every((student) => Object.keys(student).sort().join(",")
        === "id,snapshot")));
  check("no init is resent; the next generation starts on the same workers",
    workers.every((worker) => worker.sent
      .filter((m) => m.type === "init").length === 1
      && worker.classMessages().length === 2));

  progress = trainer.snapshot();
  check("student ids persist 1..N and the rebred half's fitness resets",
    progress.students.map((s) => s.id).join(",")
      === Array.from({ length: PRETRAIN_STUDENTS }, (_, i) => i + 1).join(",")
    && progress.students.slice(0, PRETRAIN_STUDENTS - PRETRAIN_ELITES)
      .every((s) => s.fitness === 0)
    && progress.students.slice(PRETRAIN_STUDENTS - PRETRAIN_ELITES)
      .every((s) => s.fitness === s.id));
  check("generation-end grades are retained from result.best",
    progress.lessons.find((l) => l.name === "level_cruise")?.accuracy
      === 0.5
    && progress.lessons.find((l) => l.name === "takeoff")?.accuracy
      === 0.75);
  check("completed lessons still hold N/N at the generation boundary",
    progress.lessons.every((lesson) => lesson.sample === lesson.samples));
  checkSampleInvariants(progress, "generation boundary");

  // Generation 2: the active lesson runs its own counter again while
  // completed lessons hold N/N; invariants hold at every snapshot.
  for (const worker of workers) {
    report(worker, "level_cruise", 50,
      { level_cruise: 1, takeoff: 1 },
      { level_cruise: 200, takeoff: 200 },
      { level_cruise: 0.6, takeoff: 0.8 });
  }
  progress = trainer.snapshot();
  const g2 = progress.lessons.find((l) => l.name === "level_cruise");
  check("generation 2 active lesson runs 50/N with its own accuracy",
    g2?.sample === 50
    && g2.accuracy !== null && Math.abs(g2.accuracy - 0.6) < 1e-9
    && progress.lessons.find((l) => l.name === "takeoff")?.sample === 100);
  checkSampleInvariants(progress, "generation 2 mid lesson");

  for (const worker of workers) {
    report(worker, "takeoff", 0,
      { level_cruise: 2, takeoff: 1 },
      { level_cruise: 200, takeoff: 200 },
      { level_cruise: 0.6, takeoff: 0.8 });
  }
  progress = trainer.snapshot();
  check("generation 2 increments completions by N for the completed lesson",
    progress.lessons.find((l) => l.name === "level_cruise")?.completed
      === PRETRAIN_STUDENTS * 2
    && progress.lessons.find((l) => l.name === "level_cruise")?.sample === 100);
  checkSampleInvariants(progress, "generation 2 lesson 1 done");

  // Done freezes all N brains in stable id order.
  const snapshots = workers.flatMap((worker) =>
    [...worker.snapshots.entries()].map(([id, snapshot]) => ({ id, snapshot })));
  const finished = trainer.finishPolicies(snapshots);
  check("Done returns all N student brains in stable Student 1..N order",
    finished.length === PRETRAIN_STUDENTS
    && finished.every((policy, index) =>
      markerOf(policy) === index + 1));
  void trainer.finish();
  check("Done stops the workers and requests their snapshots",
    workers.every((worker) =>
      worker.sent.some((m) => m.type === "stop")
      && worker.sent.some((m) => m.type === "requestSnapshots")));
}

section("boot table: diagram-aligned tensor rows and per-lesson accuracy");
{
  const diagramTensors = ASTRA_CUBE_SPOTS
    .filter((spot) => spot.kind === "tensor");
  const specs = pretrainTensorRowSpecs();
  check("boot tensor rows are the 9 diagram tensor nodes in diagram order",
    specs.length === diagramTensors.length
    && specs.every((spec, index) =>
      spec.id === diagramTensors[index]!.id
      && spec.label === humanizeLabel(diagramTensors[index]!.name)));
  const labels = specs.map((spec) => spec.label);
  check("boot tensor rows include Temporal, Manoeuvre and Intuition",
    labels.includes("Temporal Tensor")
    && labels.includes("Manoeuvre Tensor")
    && labels.includes("Intuition Tensor")
    && labels.includes("Skills Tensor")
    && labels.includes("Executive Tensor"));
  check("boot tensor rows contain no legacy ServoPolicy tensor names",
    !labels.some((label) =>
      /Perception panel|Execution panel|Servo \(the hand\)|Goal \(intention\)|Navigation \(location\)|Interoceptive \(energy\)|Inertial \(flight\)/.test(label))
    && !labels.includes("Controls"));
  const progress: PretrainProgress = {
    iterations: 20,
    currentClass: 2,
    lessonCount: 2,
    lessonSamples: 100,
    students: [],
    lessons: [
      { name: "level_cruise", total: 200, completed: 20, sample: 100,
        samples: 100, accuracy: 0.5 },
      { name: "takeoff", total: 200, completed: 20, sample: 100,
        samples: 100, accuracy: 0.75 },
    ],
    gpu: [],
    fraction: 0.9,
    done: false,
  };
  const rows = pretrainBootRows(progress);
  const tensorRows = rows.filter((row) => row.kind === "tensor");
  const lessonRows = rows.filter((row) => row.kind === "lesson");
  check("tensor rows show diagram activity, not fake output accuracy",
    tensorRows.length === specs.length
    && tensorRows.every((row) => row.accuracy === null
      && row.sample === null && row.samples === null
      && row.detail?.includes("diagram activity")));
  check("lesson rows use their own accuracy (never progress.fraction)",
    lessonRows.length === 2
    && lessonRows[0]!.accuracy === 0.5
    && lessonRows[1]!.accuracy === 0.75
    && lessonRows.every((row) => row.accuracy !== progress.fraction)
    && lessonRows.every((row) => row.sample === 100
      && row.samples === 100));
}

finish("pretrain orchestrator");
