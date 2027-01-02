/**
 * THE PRE-TRAINING WORKER — one of the fixed pool of four (the M2's
 * four performance cores). The host hands it a slice of the student
 * pool; it flies them headlessly through the curriculum on ShadowFlights
 * (the twin instructor beside, the error wave + the per-observation
 * Hebbian credit every window), reports per-lesson sample counts, and
 * ships brain snapshots when the class ends or Done is clicked.
 *
 * ATOMIC LESSONS: each student flies ONE whole lesson for a fixed number
 * of samples (the host's `lessonSamples`, default 60,000) before moving
 * to the next. Early flight termination restarts the SAME lesson — it
 * never advances the student and never interrupts the lesson mid-way.
 * The class finishes only after every student has completed the whole
 * curriculum 1..K (the generation barrier).
 *
 * THE GPU SCHEDULE: the worker owns ONE GpuTensorEngine — the single
 * queued schedule its students' tensor operations ride. On a WebGPU
 * device the gathers dispatch as WGSL; without one, the same queue
 * runs the deterministic CPU reference (exact parity).
 */
import { MAX_PRETRAIN_CHUNK_STEPS } from "../core/loop-limits.js";
import { FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import type { UnifiedNetworkSnapshot } from "../brain/learning/unified-network.js";
import { GpuTensorEngine } from "../brain/gpu/index.js";
import {
  StudentSession, type LessonProgress, type StudentSpec,
} from "./pretrain-session.js";

/** One student as the host ships it in. */
export type WorkerStudentSpec = StudentSpec;

/** The weights-only update shipped between generations (the GA never
 *  touches identity, dice, or lesson progress). */
export interface WorkerStudentUpdate {
  readonly id: number;
  readonly snapshot: UnifiedNetworkSnapshot;
}

export interface WorkerProgress {
  type: "progress";
  /** Per student: the lesson it is flying, its current lesson sample
   *  count, the generation's total samples, and per-lesson totals. */
  students: readonly {
    readonly id: number;
    readonly lesson: string | null;
    readonly lessonSamples: number;
    readonly classSamples: number;
    readonly lessons: readonly LessonProgress[];
  }[];
  readonly lessonCount: number;
  /** The worker's single GPU schedule's counters (its stats object). */
  gpu: {
    backend: "webgpu" | "cpu";
    jobsEnqueued: number;
    jobsCompleted: number;
    flushes: number;
    samples: number;
  };
}

export interface WorkerClassDone {
  type: "classDone";
  results: readonly {
    readonly id: number;
    readonly fitness: number;
    readonly best: readonly (readonly [string, number])[];
    readonly classSamples: number;
    readonly lessons: readonly LessonProgress[];
  }[];
  readonly lessonCount: number;
}

export interface WorkerSnapshots {
  type: "snapshots";
  snapshots: readonly { id: number; snapshot: UnifiedNetworkSnapshot }[];
}

type WorkerOut = WorkerProgress | WorkerClassDone | WorkerSnapshots;

const ctx = self as unknown as {
  postMessage(message: WorkerOut): void;
  onmessage: ((event: MessageEvent) => void) | null;
};

/** The worker's own headless classroom (its own world, its own gusts). */
const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
  undefined, { gustSeed: 0 });

let lessonNames: string[] = [...school.lessons.keys()];
let lessonSamples = 60_000;
const students: StudentSession[] = [];
let classFlying = false;
let stopped = false;
let epoch = 0;
const gpu = new GpuTensorEngine();
let lastProgressAt = 0.0;

/** One tick of the whole worker: every student flies one tick,
 *  round-robin — the four cores' workers run their slices in parallel. */
function tick(): void {
  let anyActive = false;
  for (const student of students) {
    if (student.lessonIndex >= lessonNames.length) {
      continue;
    }
    anyActive = true;
    const active = student.advanceTick(epoch);
    if (active) {
      epoch += 1;
    }
  }
  if (!anyActive) {
    classFlying = false;
  }
}

function finishClass(): void {
  classFlying = false;
  ctx.postMessage({
    type: "classDone",
    results: students.map((student) => student.classResult()),
    lessonCount: lessonNames.length,
  });
}

function progress(): WorkerProgress {
  return {
    type: "progress",
    students: students.map((student) => ({
      id: student.id,
      lesson: student.currentLessonName(),
      lessonSamples: student.lessonSamples,
      classSamples: student.classSamples,
      lessons: student.lessonsSnapshot(),
    })),
    lessonCount: lessonNames.length,
    gpu: {
      backend: gpu.backend,
      jobsEnqueued: gpu.stats.jobsEnqueued,
      jobsCompleted: gpu.stats.jobsCompleted,
      flushes: gpu.stats.flushes,
      samples: gpu.stats.samples,
    },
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

type WorkerIn =
  | { type: "init"; students: readonly WorkerStudentSpec[];
      lessons: readonly string[]; lessonSamples?: number }
  | { type: "class" }
  | { type: "setStudents"; students: readonly WorkerStudentUpdate[] }
  | { type: "requestSnapshots" }
  | { type: "stop" };

ctx.onmessage = (event: MessageEvent) => {
  const message = event.data as WorkerIn;
  switch (message.type) {
    case "init": {
      lessonNames = message.lessons.length > 0
        ? [...message.lessons] : [...school.lessons.keys()];
      lessonSamples = Math.max(1,
        Math.trunc(message.lessonSamples ?? 60_000));
      students.length = 0;
      for (const spec of message.students) {
        students.push(new StudentSession(school, lessonNames, lessonSamples,
          spec));
      }
      epoch = 0;
      classFlying = false;
      stopped = false;
      maybePostProgress(true);
      break;
    }
    case "class": {
      stopped = false;
      for (const student of students) {
        student.startClass();
      }
      classFlying = true;
      break;
    }
    case "setStudents": {
      // THE GA'S WEIGHTS-ONLY UPDATE: replace brains on the EXISTING
      // students. Identity, dice, lesson progress and counters stay.
      for (const spec of message.students) {
        const existing = students.find((s) => s.id === spec.id);
        if (existing !== undefined) {
          existing.restoreWeights(spec.snapshot);
        }
      }
      break;
    }
    case "requestSnapshots": {
      ctx.postMessage({
        type: "snapshots",
        snapshots: students.map((student) => ({
          id: student.id,
          snapshot: student.snapshot(),
        })),
      });
      break;
    }
    case "stop": {
      stopped = true;
      classFlying = false;
      break;
    }
  }
};

/** The worker's drive loop — a 4 ms budget per slice, posted back to
 *  the event loop so progress messages flow while the class flies. */
function drive(): void {
  if (stopped || !classFlying) {
    setTimeout(drive, 4.0);
    return;
  }
  const deadline = Date.now() + 4.0;
  for (let guard = 0;
       guard < MAX_PRETRAIN_CHUNK_STEPS
         && !stopped && classFlying && Date.now() < deadline;
       guard++) {
    tick();
  }
  maybePostProgress();
  if (!stopped && !classFlying) {
    finishClass();
  }
  setTimeout(drive, 0.0);
}

drive();
