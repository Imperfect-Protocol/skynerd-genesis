/**
 * THE PRE-TRAINING ORCHESTRATOR — the main thread's side of the
 * four-worker genetic classroom. It owns the student pool's
 * bookkeeping, runs the generation loop (one generation = every student
 * flying the WHOLE curriculum 1..K, one fixed sample count per lesson),
 * breeds between generations (elites survive; the rest are crossed over
 * from the k best + mutated — GA applied only after the whole
 * generation, weights only), and aggregates the boot table's numbers:
 * per-lesson completions, samples, and per-lesson accuracies.
 */
import { MAX_PRETRAIN_PARENT_RETRIES } from "../core/loop-limits.js";
import { NumpyPcg64 } from "../core/rng.js";
import { RNG0_STATE, RNG0_INC, QUALITY_CAP } from "../learning/school.js";
import { getUnifiedNetwork } from "./weights-store.js";
import {
  cloneUnifiedSnapshot, mutateUnifiedSnapshot, weaveUnifiedSnapshots,
  type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import type {
  WorkerStudentSpec, WorkerStudentUpdate, WorkerProgress,
  WorkerClassDone,
} from "./pretrain-worker.js";

/** The pool size (the user's N) — N = 4 for now: exactly N + 1 = 5
 *  brain models (AI loaded-weights copy 0 + Student 1..4). */
export const PRETRAIN_STUDENTS = 4;
/** The survivors each generation keeps (the user's k) — 50% elites. */
export const PRETRAIN_ELITES = 2;
/** The fixed worker pool — the M2's four performance cores. */
export const PRETRAIN_WORKERS = 4;
/** Fixed per-student per-lesson sample count. */
export const PRETRAIN_LESSON_SAMPLES = 60_000;

interface PoolStudent {
  readonly id: number;
  snapshot: UnifiedNetworkSnapshot;
  rngState: bigint;
  rngInc: bigint;
  /** The last completed generation's fitness (Σ best per-lesson scores). */
  fitness: number;
  /** The best fitness ever (the table's ranking + Done's ranking). */
  bestFitness: number;
}

export interface PretrainProgress {
  /** Total student-lesson completions across the pool (cumulative). */
  iterations: number;
  /** The generation now flying (1-based). */
  currentClass: number;
  /** Curriculum size K (0 until the workers report it). */
  lessonCount: number;
  /** The fixed per-student per-lesson sample target N. */
  lessonSamples: number;
  /** Per student: fitness, best fitness, current lesson + samples. */
  students: readonly {
    readonly id: number;
    readonly fitness: number;
    readonly bestFitness: number;
    readonly classSamples: number;
    readonly lesson: string | null;
    readonly lessonSamples: number;
  }[];
  /** Per lesson, summed over all students. */
  lessons: readonly {
    readonly name: string;
    /** Cumulative samples, every student, every generation. */
    readonly total: number;
    /** Cumulative completed whole lessons, every student. */
    readonly completed: number;
    /** The current iteration's sample progress (0..N). */
    readonly sample: number;
    /** The fixed target N. */
    readonly samples: number;
    /** Mean of the students' latest normalized lesson grades (0..1),
     *  or null before any student has a grade. */
    readonly accuracy: number | null;
  }[];
  /** The workers' GPU schedules (backends + counters). */
  gpu: readonly {
    readonly backend: "webgpu" | "cpu";
    readonly jobsEnqueued: number;
    readonly flushes: number;
    readonly samples: number;
  }[];
  /** 0..1 — the current generation's completed student-lessons. */
  fraction: number;
  done: boolean;
}

export interface PretrainOrchestratorOptions {
  lessons?: readonly string[];
  students?: number;
  elites?: number;
  workers?: number;
  seed?: bigint;
  /** Fixed per-student per-lesson sample count (tests use a small one). */
  lessonSamples?: number;
  /** The AI baseline brain each student starts from (deep-copied). */
  baseline?: UnifiedNetworkSnapshot;
  /** Test hook: build the workers (Node tests inject fakes). */
  workerFactory?: (index: number) => Worker;
}

function cloneBrain(snapshot: UnifiedNetworkSnapshot): UnifiedNetworkSnapshot {
  return cloneUnifiedSnapshot(snapshot);
}

export class PretrainOrchestrator {
  readonly lessonNames: readonly string[];
  readonly lessonSamples: number;
  private readonly pool: PoolStudent[] = [];
  private readonly elites: number;
  private readonly rng: NumpyPcg64;
  private readonly workers: Worker[] = [];
  private readonly workerFactory?: (index: number) => Worker;
  private readonly workerLoad = new Map<number, number[]>();  // worker → student ids
  private readonly requestedWorkers: number;
  private currentClass = 0;
  private stopped = false;
  private settled = false;
  /** Workers still flying the current generation. */
  private classesInFlight = 0;
  /** Per-student per-lesson cumulative accounting. */
  private readonly studentLessonTotals = new Map<number,
    Map<string, { total: number; completed: number;
      accuracy: number | null }>>();
  private currentClassSamples = 0;
  private generationBaseCompleted = 0;
  private lessonCount = 0;
  private lastGpu: PretrainProgress["gpu"] = [];
  /** Per-worker GPU schedule reports (keyed by worker index). */
  private readonly workerGpu = new Map<number,
    WorkerProgress["gpu"]>();
  /** The live per-student state the workers report (progress). */
  private liveStudents = new Map<number, {
    classSamples: number; lesson: string | null; lessonSamples: number;
  }>();

  constructor(options: PretrainOrchestratorOptions = {}) {
    const seed = options.seed ?? RNG0_STATE;
    this.workerFactory = options.workerFactory;
    this.requestedWorkers = options.workers ?? PRETRAIN_WORKERS;
    this.rng = new NumpyPcg64(seed ^ 0x9e3779b97f4a7c15n, RNG0_INC);
    this.elites = options.elites ?? PRETRAIN_ELITES;
    this.lessonSamples = Math.max(1,
      Math.trunc(options.lessonSamples ?? PRETRAIN_LESSON_SAMPLES));
    const count = options.students ?? PRETRAIN_STUDENTS;
    const names = options.lessons ?? null;
    this.lessonNames = Object.freeze(names ? [...names] : []);
    this.lessonCount = this.lessonNames.length;
    const loaded = getUnifiedNetwork();
    const baseline = options.baseline
      ?? (loaded !== null ? cloneUnifiedSnapshot(loaded)
        : (() => { throw new Error("pretrain: no AI baseline model loaded"); })());
    for (let i = 0; i < count; i++) {
      this.pool.push({
        id: i + 1,
        snapshot: cloneBrain(baseline),
        rngState: seed + BigInt(2 * i + 1),
        rngInc: (RNG0_INC + BigInt(2 * i)) | 1n,
        fitness: 0.0,
        bestFitness: 0.0,
      });
    }
  }

  /** Spawn the fixed pool of workers and hand each its student slice. */
  start(): void {
    const workerCount = Math.min(this.requestedWorkers,
      Math.max(1, this.pool.length));
    const specs = (worker: number): WorkerStudentSpec[] =>
      this.pool
        .filter((_, index) => index % workerCount === worker)
        .map((student) => ({
          id: student.id,
          snapshot: cloneBrain(student.snapshot),
          rngState: student.rngState,
          rngInc: student.rngInc,
        }));
    for (let w = 0; w < workerCount; w++) {
      const worker = this.workerFactory !== undefined
        ? this.workerFactory(w)
        : new Worker(new URL("./pretrain-worker.js", import.meta.url),
            { type: "module" });
      this.workerLoad.set(w, specs(w).map((spec) => spec.id));
      worker.onmessage = (event: MessageEvent) =>
        this.onWorkerMessage(w, event.data);
      this.workers.push(worker);
      worker.postMessage({
        type: "init",
        students: specs(w),
        lessons: this.lessonNames,
        lessonSamples: this.lessonSamples,
      });
    }
    this.dispatchClass();
  }

  /** One boot-frame tick: yield to the event loop and report progress. */
  async advanceChunk(_budgetMs: number): Promise<PretrainProgress> {
    await new Promise((resolve) => setTimeout(resolve, 0.0));
    return this.snapshot();
  }

  /** THE DONE BUTTON: stop the classes, collect every brain, and return
   *  ALL N students' policies in stable id order (Student 1..N). */
  async finish(): Promise<UnifiedNetworkSnapshot[]> {
    this.stopped = true;
    for (const worker of this.workers) {
      worker.postMessage({ type: "stop" });
    }
    const snapshots = await this.collectSnapshots();
    return this.finishPolicies(snapshots);
  }

  /** Restore all N snapshots in stable id order. */
  finishPolicies(snapshots: readonly { id: number;
    snapshot: UnifiedNetworkSnapshot }[]): UnifiedNetworkSnapshot[] {
    const byId = new Map(snapshots.map((s) => [s.id, s.snapshot]));
    const policies: UnifiedNetworkSnapshot[] = [];
    for (const student of [...this.pool].sort((a, b) => a.id - b.id)) {
      const snapshot = byId.get(student.id) ?? student.snapshot;
      policies.push(cloneUnifiedSnapshot(snapshot));
    }
    this.settled = true;
    return policies;
  }

  /** Compatibility facade: all N policies in stable id order. */
  rankSurvivors(snapshots: readonly { id: number;
    snapshot: UnifiedNetworkSnapshot }[]): UnifiedNetworkSnapshot[] {
    return this.finishPolicies(snapshots);
  }

  /** Terminate the workers (the boot dialog's teardown). */
  dispose(): void {
    for (const worker of this.workers) {
      worker.terminate();
    }
    this.workers.length = 0;
  }

  snapshot(): PretrainProgress {
    const names = new Set<string>();
    for (const own of this.studentLessonTotals.values()) {
      for (const name of own.keys()) {
        names.add(name);
      }
    }
    const lessons = [...names].sort().map((name) => {
      let total = 0;
      let completed = 0;
      let accuracySum = 0;
      let accuracyCount = 0;
      for (const own of this.studentLessonTotals.values()) {
        const entry = own.get(name);
        if (entry !== undefined) {
          total += entry.total;
          completed += entry.completed;
          if (entry.accuracy !== null && Number.isFinite(entry.accuracy)) {
            accuracySum += entry.accuracy;
            accuracyCount += 1;
          }
        }
      }
      let sample = 0;
      let liveFlying = false;
      for (const live of this.liveStudents.values()) {
        if (live.lesson === name) {
          liveFlying = true;
          sample = Math.max(sample, live.lessonSamples);
        }
      }
      if (!liveFlying) {
        // No one is flying this lesson right now: a completed lesson
        // holds its last reached N/N; a future lesson shows 0/N.
        sample = completed > 0 ? this.lessonSamples : 0;
      } else {
        sample = Math.max(0, Math.min(this.lessonSamples, sample));
        if (completed > 0 && sample === 0) {
          sample = 1;   // invariant: completed > 0 never displays 0/N
        }
      }
      const accuracy = accuracyCount > 0
        ? Math.max(0, Math.min(1, accuracySum / accuracyCount)) : null;
      return {
        name, total, completed, sample, samples: this.lessonSamples, accuracy,
      };
    });
    const iterations = this.totalCompleted();
    const lessonCount = this.lessonCount;
    const generationCompletions = Math.max(0,
      iterations - this.generationBaseCompleted);
    const denominator = Math.max(1, this.pool.length * lessonCount);
    return {
      iterations,
      currentClass: this.currentClass,
      lessonCount,
      lessonSamples: this.lessonSamples,
      students: this.pool.map((student) => {
        const live = this.liveStudents.get(student.id);
        return {
          id: student.id,
          fitness: student.fitness,
          bestFitness: student.bestFitness,
          classSamples: live?.classSamples ?? 0,
          lesson: live?.lesson ?? null,
          lessonSamples: live?.lessonSamples ?? 0,
        };
      }),
      lessons,
      gpu: this.lastGpu,
      fraction: lessonCount > 0
        ? Math.min(1.0, generationCompletions / denominator) : 0.0,
      done: this.stopped,
    };
  }

  private totalCompleted(): number {
    let total = 0;
    for (const own of this.studentLessonTotals.values()) {
      for (const entry of own.values()) {
        total += entry.completed;
      }
    }
    return total;
  }

  // --- THE GENERATION LOOP --------------------------------------------------

  /** Dispatch the next generation: every worker flies its whole slice
   *  through the curriculum 1..K. */
  private dispatchClass(): void {
    if (this.stopped) {
      return;
    }
    this.currentClass += 1;
    this.currentClassSamples = 0;
    this.generationBaseCompleted = this.totalCompleted();
    this.classesInFlight = this.workers.length;
    for (const worker of this.workers) {
      worker.postMessage({ type: "class" });
    }
  }

  private onWorkerMessage(workerIndex: number, data: unknown): void {
    const message = data as WorkerProgress | WorkerClassDone
      | { type: "snapshots"; snapshots: readonly {
          id: number; snapshot: UnifiedNetworkSnapshot }[] };
    if (message.type === "progress") {
      this.absorbProgress(workerIndex, message);
    } else if (message.type === "classDone") {
      this.absorbClassDone(message);
    } else if (message.type === "snapshots") {
      this.absorbSnapshots(message);
    }
  }

  private absorbProgress(workerIndex: number,
                         message: WorkerProgress): void {
    if (message.gpu !== undefined) {
      this.workerGpu.set(workerIndex, message.gpu);
    }
    this.lastGpu = [...this.workerGpu.values()];
    if (message.lessonCount > 0) {
      this.lessonCount = message.lessonCount;
    }
    for (const student of message.students) {
      this.liveStudents.set(student.id, {
        classSamples: student.classSamples,
        lesson: student.lesson,
        lessonSamples: student.lessonSamples,
      });
      this.absorbLessons(student.id, student.lessons);
    }
    let samples = 0;
    for (const live of this.liveStudents.values()) {
      samples += live.classSamples;
    }
    this.currentClassSamples = samples;
  }

  private absorbLessons(studentId: number,
                        lessons: readonly {
                          name: string; total: number; completed: number;
                          accuracy?: number | null;
                        }[]): void {
    const own = this.studentLessonTotals.get(studentId)
      ?? new Map<string, { total: number; completed: number;
        accuracy: number | null }>();
    this.studentLessonTotals.set(studentId, own);
    for (const lesson of lessons) {
      const previous = own.get(lesson.name);
      const liveAccuracy = lesson.accuracy === undefined
        || lesson.accuracy === null
        ? previous?.accuracy ?? null
        : Math.max(0, Math.min(1, lesson.accuracy));
      own.set(lesson.name, {
        total: lesson.total, completed: lesson.completed,
        accuracy: liveAccuracy,
      });
    }
  }

  private absorbClassDone(message: WorkerClassDone): void {
    if (message.lessonCount > 0) {
      this.lessonCount = message.lessonCount;
    }
    for (const result of message.results) {
      const student = this.pool.find((s) => s.id === result.id);
      if (student !== undefined) {
        student.fitness = result.fitness;
        student.bestFitness = Math.max(student.bestFitness, result.fitness);
      }
      this.absorbLessons(result.id, result.lessons);
      // THE GENERATION-END GRADES: result.best is authoritative per
      // student/lesson; retain it (normalized to 0..1).
      const own = this.studentLessonTotals.get(result.id)
        ?? new Map<string, { total: number; completed: number;
          accuracy: number | null }>();
      this.studentLessonTotals.set(result.id, own);
      for (const [name, score] of result.best) {
        const entry = own.get(name)
          ?? { total: 0, completed: 0, accuracy: null };
        entry.accuracy = Math.max(0, Math.min(1, score / QUALITY_CAP));
        own.set(name, entry);
      }
      const live = this.liveStudents.get(result.id);
      if (live !== undefined) {
        this.liveStudents.set(result.id, {
          ...live, lesson: null, lessonSamples: 0,
          classSamples: result.classSamples,
        });
      }
    }
    this.classesInFlight -= 1;
    if (this.classesInFlight <= 0) {
      if (this.stopped) {
        return;
      }
      this.breed();
      this.dispatchClass();
    }
  }

  /** THE GA STEP, BETWEEN GENERATIONS: the elites survive unchanged;
   *  the rest are rebred — uniform crossover of two elite parents + a
   *  small mutation. The fresh brains ship to their owning workers
   *  (weights only). */
  private breed(): void {
    const ranked = [...this.pool]
      .sort((a, b) => b.bestFitness - a.bestFitness || a.id - b.id);
    const parents = ranked.slice(0, this.elites)
      .filter((student) => student.bestFitness > 0.0);
    if (parents.length < 2) {
      return;
    }
    const updates: WorkerStudentUpdate[] = [];
    for (const student of ranked.slice(this.elites)) {
      const a = parents[Math.floor(this.rng.uniform() * parents.length)]!;
      let b = parents[Math.floor(this.rng.uniform() * parents.length)]!;
      if (parents.length > 1) {
        for (let guard = 0;
             guard < MAX_PRETRAIN_PARENT_RETRIES && b === a; guard++) {
          b = parents[Math.floor(this.rng.uniform() * parents.length)]!;
        }
        if (b === a) {
          const index = parents.indexOf(a);
          b = parents[(index + 1) % parents.length]!;
        }
      }
      const child = mutateUnifiedSnapshot(
        weaveUnifiedSnapshots(a.snapshot, b.snapshot, this.rng), this.rng);
      student.snapshot = child;
      student.fitness = 0.0;
      updates.push({ id: student.id, snapshot: child });
    }
    this.shipToOwner(updates);
  }

  /** Send bred brains to the worker that owns each student. */
  private shipToOwner(updates: readonly WorkerStudentUpdate[]): void {
    const byWorker = new Map<number, WorkerStudentUpdate[]>();
    for (const [workerIndex, ids] of this.workerLoad) {
      const mine = updates.filter((spec) => ids.includes(spec.id));
      if (mine.length > 0) {
        byWorker.set(workerIndex, mine);
      }
    }
    for (const [workerIndex, specs] of byWorker) {
      this.workers[workerIndex]?.postMessage({
        type: "setStudents", students: specs,
      });
    }
  }

  // --- THE DONE COLLECT -----------------------------------------------------

  private pendingSnapshots: { id: number; snapshot: UnifiedNetworkSnapshot }[] = [];
  private snapshotWaiters: Array<() => void> = [];

  private collectSnapshots():
    Promise<readonly { id: number; snapshot: UnifiedNetworkSnapshot }[]> {
    if (this.pendingSnapshots.length >= this.pool.length) {
      return Promise.resolve(this.pendingSnapshots);
    }
    return new Promise((resolve) => {
      this.snapshotWaiters.push(() => resolve(this.pendingSnapshots));
      for (const worker of this.workers) {
        worker.postMessage({ type: "requestSnapshots" });
      }
      if (this.pendingSnapshots.length >= this.pool.length) {
        const waiters = this.snapshotWaiters.splice(0);
        for (const wake of waiters) {
          wake();
        }
      }
    });
  }

  private absorbSnapshots(message: {
    type: "snapshots"; snapshots: readonly {
      id: number; snapshot: UnifiedNetworkSnapshot }[];
  }): void {
    for (const snapshot of message.snapshots) {
      const existing = this.pendingSnapshots.findIndex(
        (s) => s.id === snapshot.id);
      if (existing >= 0) {
        this.pendingSnapshots[existing] = snapshot;
      } else {
        this.pendingSnapshots.push(snapshot);
      }
    }
    if (this.pendingSnapshots.length >= this.pool.length) {
      const waiters = this.snapshotWaiters.splice(0);
      for (const resolve of waiters) {
        resolve();
      }
    }
  }

  get settledDone(): boolean {
    return this.settled;
  }
}
