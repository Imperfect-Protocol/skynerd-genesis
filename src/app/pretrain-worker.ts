/**
 * THE PRE-TRAINING WORKER — one of the fixed pool of four (the M2's
 * four performance cores). The host hands it a slice of the student
 * pool; it flies them headlessly through the curriculum on ShadowFlights
 * (the twin instructor beside, the error wave + the per-observation
 * Hebbian credit every window), reports per-lesson sample counts, and
 * ships brain snapshots when the class ends or Done is clicked.
 *
 * THE GPU SCHEDULE: the worker owns ONE GpuTensorEngine — the single
 * queued schedule its students' tensor operations ride. On a WebGPU
 * device the gathers dispatch as WGSL; without one, the same queue
 * runs the deterministic CPU reference (exact parity).
 */
import {
  FlightSchool, InstructorTwin,
} from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import {
  ServoPolicy, type BrainSnapshot,
} from "../learning/servo-tensor.js";
import { ShadowFlight } from "../learning/school.js";
import { NumpyPcg64 } from "../core/rng.js";
import { GpuTensorEngine } from "../brain/gpu/index.js";

/** One student as the host ships it in. */
export interface WorkerStudentSpec {
  readonly id: number;
  readonly snapshot: BrainSnapshot;
  /** The student's own dice: state stream + odd increment. */
  readonly rngState: bigint;
  readonly rngInc: bigint;
}

/** Per-student, per-lesson sample accounting for the boot table. */
export interface LessonSamples {
  /** Cumulative ticks this student flew of this lesson, all classes. */
  total: number;
  /** Ticks flown of this lesson in the CURRENT class. */
  current: number;
}

export interface WorkerProgress {
  type: "progress";
  /** Per student: the lesson it is flying, per-lesson sample counts,
   *  and the samples consumed of the current class. */
  students: readonly {
    readonly id: number;
    readonly lesson: string | null;
    readonly classSamples: number;
    readonly lessons: readonly {
      readonly name: string;
      readonly total: number;
      readonly current: number;
    }[];
  }[];
  /** The worker's single GPU schedule's counters (its stats object). */
  gpu: {
    backend: "webgpu" | "cpu";
    jobsEnqueued: number;
    jobsCompleted: number;
    flushes: number;
    samples: number;
  };
  /** Per-tensor memory updates (fires) summed over this worker's
   *  students: total, and the current class's. TENSOR_NODE order. */
  tensorFires: {
    readonly total: readonly number[];
    readonly classFires: readonly number[];
  };
}

export interface WorkerClassDone {
  type: "classDone";
  /** Per student: Σ best per-lesson goal scores this class (the GA
   *  fitness), plus the per-lesson bests themselves. */
  results: readonly {
    readonly id: number;
    readonly fitness: number;
    readonly best: readonly (readonly [string, number])[];
    readonly classSamples: number;
  }[];
}

export interface WorkerSnapshots {
  type: "snapshots";
  snapshots: readonly { id: number; snapshot: BrainSnapshot }[];
}

type WorkerOut = WorkerProgress | WorkerClassDone | WorkerSnapshots;

interface StudentRuntime {
  readonly id: number;
  readonly policy: ServoPolicy;
  rng: NumpyPcg64;
  /** The class's per-lesson sample accounting. */
  readonly lessons: Map<string, LessonSamples>;
  flight: ShadowFlight | null;
  twin: InstructorTwin | null;
  lessonIndex: number;
  classSamples: number;
  best: Map<string, number>;
  fitness: number;
  /** Cumulative ticks this student has flown, every class. */
  lifetimeSamples: number;
  /** The tensors' fire counts when the current class began (the class
   *  fires = now − this). */
  firesAtClassStart: number[];
}

const ctx = self as unknown as {
  postMessage(message: WorkerOut): void;
  onmessage: ((event: MessageEvent) => void) | null;
};

/** The worker's own headless classroom (its own world, its own gusts).
 *  Same school definition everywhere — the students' lessons are the
 *  host's curriculum list, the physics is deterministic. */
const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
  undefined, { gustSeed: 0 });

/** The host's lesson list, set at init (a subset in tests). */
let lessonNames: string[] = [...school.lessons.keys()];
/** The worker's students. */
const students: StudentRuntime[] = [];
/** The class's sample budget per student (host draws it per class). */
let classBudget = 0;
/** Whether the current class is still flying. */
let classFlying = false;
/** The teach pulses' classroom epoch (one window ≈ one decision). */
let epoch = 0;
/** The worker's single GPU schedule. */
const gpu = new GpuTensorEngine();
/** Progress throttling: one message per ~250 ms of wall clock. */
let lastProgressAt = 0.0;

function studentRuntime(spec: WorkerStudentSpec): StudentRuntime {
  const policy = new ServoPolicy();
  policy.restore(spec.snapshot);
  return {
    id: spec.id,
    policy,
    rng: new NumpyPcg64(spec.rngState, spec.rngInc),
    lessons: new Map(),
    flight: null,
    twin: null,
    lessonIndex: 0,
    classSamples: 0,
    best: new Map(),
    fitness: 0.0,
    lifetimeSamples: 0,
    firesAtClassStart: new Array(8).fill(0),
  };
}

/** Hand the student its next lesson's ShadowFlight (the twin instructor
 *  beside, the error wave + the per-observation Hebbian credit inside
 *  step()). Curriculum wraps within a class until the budget is spent. */
function nextFlight(student: StudentRuntime): void {
  if (student.lessonIndex >= lessonNames.length) {
    student.flight = null;
    student.twin = null;
    return;
  }
  const name = lessonNames[student.lessonIndex];
  const lesson = school.lessons.get(name);
  if (lesson === undefined) {
    student.lessonIndex += 1;
    nextFlight(student);
    return;
  }
  student.twin = new InstructorTwin(lesson);
  student.flight = new ShadowFlight(school, lesson, student.policy,
    student.rng, epoch, student.twin);
  if (!student.lessons.has(name)) {
    student.lessons.set(name, { total: 0, current: 0 });
  }
}

/** One tick of the whole worker: every student flies one tick,
 *  round-robin — the four cores' workers run their slices in
 *  parallel while the host breeds between classes. */
function tick(): void {
  let anyFlying = false;
  for (const student of students) {
    if (student.classSamples >= classBudget) {
      continue;
    }
    if (student.flight === null) {
      nextFlight(student);
      if (student.flight === null) {
        // curriculum wrapped: start the class's next lap
        student.lessonIndex = 0;
        nextFlight(student);
        if (student.flight === null) {
          continue;
        }
      }
    }
    anyFlying = true;
    const name = lessonNames[student.lessonIndex];
    const flying = student.flight.step();
    epoch += 1;
    student.classSamples += 1;
    student.lifetimeSamples += 1;
    const samples = student.lessons.get(name);
    if (samples !== undefined) {
      samples.total += 1;
      samples.current += 1;
    }
    if (!flying) {
      // the flight ended: grade it, hand out the next lesson
      const score = student.flight.goalScore;
      student.best.set(name, Math.max(student.best.get(name) ?? 0, score));
      student.lessonIndex += 1;
      student.flight = null;
      student.twin = null;
      if (student.lessonIndex >= lessonNames.length) {
        // one full curriculum lap inside the class: keep flying more
        // laps until the budget runs out (more samples = more learning)
        student.lessonIndex = 0;
      }
    }
  }
  if (!anyFlying) {
    classFlying = false;
  }
}

/** The class's results: fitness = Σ best per-lesson scores, and the
 *  fresh snapshots (the host breeds from these). */
function classResults(): WorkerClassDone["results"] {
  return students.map((student) => {
    student.fitness = [...student.best.values()]
      .reduce((sum, score) => sum + score, 0.0);
    return {
      id: student.id,
      fitness: student.fitness,
      best: [...student.best.entries()],
      classSamples: student.classSamples,
    };
  });
}

function finishClass(): void {
  classFlying = false;
  for (const student of students) {
    for (const samples of student.lessons.values()) {
      samples.current = 0;
    }
  }
  ctx.postMessage({ type: "classDone", results: classResults() });
}

function progress(): WorkerProgress {
  const classFires = new Array(8).fill(0);
  const totalFires = new Array(8).fill(0);
  for (const student of students) {
    const counts = student.policy.tensorFireCounts();
    const atClassStart = student.firesAtClassStart;
    for (let t = 0; t < 8; t++) {
      totalFires[t] += counts[t];
      classFires[t] += counts[t] - (atClassStart[t] ?? 0);
    }
  }
  return {
    type: "progress",
    students: students.map((student) => ({
      id: student.id,
      lesson: student.flight === null ? null
        : lessonNames[student.lessonIndex] ?? null,
      classSamples: student.classSamples,
      lessons: [...student.lessons.entries()].map(([name, samples]) => ({
        name, total: samples.total, current: samples.current,
      })),
    })),
    gpu: {
      backend: gpu.backend,
      jobsEnqueued: gpu.stats.jobsEnqueued,
      jobsCompleted: gpu.stats.jobsCompleted,
      flushes: gpu.stats.flushes,
      samples: gpu.stats.samples,
    },
    tensorFires: { total: totalFires, classFires },
  };
}

function maybePostProgress(force = false): void {
  const now = Date.now();
  if (!force && now - lastProgressAt < 250.0) {
    return;
  }
  lastProgressAt = now;
  ctx.postMessage(progress());
}

/** The worker's message contract. */
type WorkerIn =
  | { type: "init"; students: readonly WorkerStudentSpec[];
      lessons: readonly string[] }
  | { type: "class"; budget: number }
  | { type: "setStudents"; students: readonly WorkerStudentSpec[] }
  | { type: "requestSnapshots" }
  | { type: "stop" };

ctx.onmessage = (event: MessageEvent) => {
  const message = event.data as WorkerIn;
  switch (message.type) {
    case "init": {
      lessonNames = [...message.lessons];
      students.length = 0;
      for (const spec of message.students) {
        students.push(studentRuntime(spec));
      }
      epoch = 0;
      maybePostProgress(true);
      break;
    }
    case "class": {
      classBudget = Math.max(1, Math.trunc(message.budget));
      for (const student of students) {
        student.classSamples = 0;
        student.best = new Map();
        student.lessonIndex = 0;
        student.flight = null;
        student.twin = null;
        student.firesAtClassStart = student.policy.tensorFireCounts();
      }
      classFlying = true;
      break;
    }
    case "setStudents": {
      // A NEW CLASS'S POOL: the host bred between classes — replace
      // the brains and dice, keep the per-lesson sample accounting.
      for (const spec of message.students) {
        const existing = students.find((s) => s.id === spec.id);
        if (existing === undefined) {
          students.push(studentRuntime(spec));
          continue;
        }
        existing.policy.restore(spec.snapshot);
        existing.rng = new NumpyPcg64(spec.rngState, spec.rngInc);
        existing.flight = null;
        existing.twin = null;
        existing.lessonIndex = 0;
      }
      break;
    }
    case "requestSnapshots": {
      ctx.postMessage({
        type: "snapshots",
        snapshots: students.map((student) => ({
          id: student.id,
          snapshot: student.policy.snapshot(),
        })),
      });
      break;
    }
    case "stop": {
      classFlying = false;
      break;
    }
  }
};

/** The worker's drive loop — a 4 ms budget per slice, posted back to
 *  the event loop so progress messages flow while the class flies. */
function drive(): void {
  if (!classFlying) {
    setTimeout(drive, 4.0);
    return;
  }
  const deadline = Date.now() + 4.0;
  while (classFlying && Date.now() < deadline) {
    tick();
  }
  maybePostProgress();
  if (!classFlying) {
    finishClass();
  }
  setTimeout(drive, 0.0);
}

drive();
