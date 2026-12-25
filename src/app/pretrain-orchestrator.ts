/**
 * THE PRE-TRAINING ORCHESTRATOR — the main thread's side of the
 * four-worker genetic classroom. It owns the student pool's
 * bookkeeping, runs the class loop (one class = all N students flying
 * their sample budget across the 4 workers in parallel), breeds
 * between classes (elites survive; the rest are crossed over with the
 * k best + mutated — GA applied after the drawn amount of samples, a
 * fresh random draw every class, mix and match), and aggregates the
 * boot table's numbers: iterations done, per-lesson totals, current-
 * lesson samples, and the workers' GPU schedules.
 */
import { NumpyPcg64 } from "../core/rng.js";
import { RNG0_STATE, RNG0_INC } from "../learning/school.js";
import {
  ServoPolicy, type BrainSnapshot,
} from "../learning/servo-tensor.js";
import { weaveBrains, mutateBrain } from "../learning/ai-pilot.js";
import type {
  WorkerStudentSpec, WorkerProgress, WorkerClassDone,
} from "./pretrain-worker.js";

/** The pool size (the user's N). */
export const PRETRAIN_STUDENTS = 10;
/** The survivors each class keeps (the user's k). */
export const PRETRAIN_ELITES = 5;
/** The fixed worker pool — the M2's four performance cores. */
export const PRETRAIN_WORKERS = 4;
/** The class sample budget's random draw range, per student
 *  (mix and match: GA runs after some amount of samples — a fresh
 *  random draw every class). 2000-6000 ticks = 20-60 s of flight. */
const CLASS_BUDGET_MIN = 2000;
const CLASS_BUDGET_MAX = 6000;

interface PoolStudent {
  readonly id: number;
  snapshot: BrainSnapshot;
  rngState: bigint;
  rngInc: bigint;
  /** The last completed class's fitness (Σ best per-lesson scores). */
  fitness: number;
  /** The best fitness ever (the table's ranking + Done's ranking). */
  bestFitness: number;
}

export interface PretrainProgress {
  /** Classes (iterations) completed. One class = N students. */
  iterations: number;
  /** The class now flying. */
  currentClass: number;
  /** Per student: fitness, best fitness, class samples. */
  students: readonly {
    readonly id: number;
    readonly fitness: number;
    readonly bestFitness: number;
    readonly classSamples: number;
    readonly lesson: string | null;
  }[];
  /** Per lesson, summed over all students. */
  lessons: readonly {
    readonly name: string;
    /** Cumulative samples, every student, every class. */
    readonly total: number;
    /** Samples completed in the CURRENT class. */
    readonly current: number;
  }[];
  /** The workers' GPU schedules (backends + counters). */
  gpu: readonly {
    readonly backend: "webgpu" | "cpu";
    readonly jobsEnqueued: number;
    readonly flushes: number;
    readonly samples: number;
  }[];
  /** 0..1 — the current class's sample progress. */
  fraction: number;
  done: boolean;
}

export interface PretrainOrchestratorOptions {
  lessons?: readonly string[];
  students?: number;
  elites?: number;
  workers?: number;
  seed?: bigint;
}

export class PretrainOrchestrator {
  readonly lessonNames: readonly string[];
  private readonly pool: PoolStudent[] = [];
  private readonly elites: number;
  private readonly rng: NumpyPcg64;
  private readonly workers: Worker[] = [];
  private readonly workerLoad = new Map<number, number[]>();  // worker → student ids
  private iterations = 0;
  private currentClass = 0;
  private stopped = false;
  private settled = false;
  /** Classes in flight (awaiting every worker's classDone). */
  private classesInFlight = 0;
  private doneResolve: ((policies: ServoPolicy[]) => void) | null = null;
  /** Current-class sample accounting, per lesson, summed. */
  private currentSamples = new Map<string, number>();
  private totalSamples = new Map<string, number>();
  private currentClassSamples = 0;
  private currentClassBudget = 0;
  private lastGpu: PretrainProgress["gpu"] = [];

  constructor(options: PretrainOrchestratorOptions = {}) {
    const seed = options.seed ?? RNG0_STATE;
    this.rng = new NumpyPcg64(seed ^ 0x9e3779b97f4a7c15n, RNG0_INC);
    this.elites = options.elites ?? PRETRAIN_ELITES;
    const count = options.students ?? PRETRAIN_STUDENTS;
    const names = options.lessons ?? null;
    // The lesson list resolves lazily (the school lives in the
    // workers); the host just forwards names it was given, or the
    // worker defaults to the full curriculum.
    this.lessonNames = Object.freeze(names ? [...names] : []);
    for (let i = 0; i < count; i++) {
      this.pool.push({
        id: i + 1,
        snapshot: new ServoPolicy().snapshot(),
        rngState: seed + BigInt(2 * i + 1),
        rngInc: (RNG0_INC + BigInt(2 * i)) | 1n,
        fitness: 0.0,
        bestFitness: 0.0,
      });
    }
  }

  /** Spawn the fixed pool of workers and hand each its student slice. */
  async start(): Promise<void> {
    const workerCount = Math.min(PRETRAIN_WORKERS,
      Math.max(1, this.pool.length));
    const specs = (worker: number): WorkerStudentSpec[] =>
      this.pool
        .filter((_, index) => index % workerCount === worker)
        .map((student) => ({
          id: student.id,
          snapshot: student.snapshot,
          rngState: student.rngState,
          rngInc: student.rngInc,
        }));
    for (let w = 0; w < workerCount; w++) {
      const worker = new Worker(
        new URL("./pretrain-worker.js", import.meta.url),
        { type: "module" });
      this.workerLoad.set(w, specs(w).map((spec) => spec.id));
      worker.onmessage = (event: MessageEvent) =>
        this.onWorkerMessage(w, event.data);
      this.workers.push(worker);
      worker.postMessage({
        type: "init",
        students: specs(w),
        lessons: this.lessonNames,
      });
    }
    await Promise.resolve();
  }

  /** One boot-frame tick: the workers fly in the background; this just
   *  yields to the event loop and reports the aggregated progress. */
  async advanceChunk(_budgetMs: number): Promise<PretrainProgress> {
    await new Promise((resolve) => setTimeout(resolve, 0.0));
    return this.snapshot();
  }

  /** THE DONE BUTTON: stop the classes, collect every brain, rank by
   *  best fitness, and return the k best policies (best first). */
  async finish(): Promise<ServoPolicy[]> {
    this.stopped = true;
    for (const worker of this.workers) {
      worker.postMessage({ type: "stop" });
    }
    const snapshots = await this.collectSnapshots();
    const byId = new Map(snapshots.map((s) => [s.id, s.snapshot]));
    const ranked = [...this.pool]
      .sort((a, b) => b.bestFitness - a.bestFitness || a.id - b.id);
    const policies: ServoPolicy[] = [];
    for (const student of ranked.slice(0, this.elites)) {
      const policy = new ServoPolicy();
      const snapshot = byId.get(student.id) ?? student.snapshot;
      policy.restore(snapshot);
      policies.push(policy);
    }
    this.settled = true;
    return policies;
  }

  /** Terminate the workers (the boot dialog's teardown). */
  dispose(): void {
    for (const worker of this.workers) {
      worker.terminate();
    }
    this.workers.length = 0;
  }

  snapshot(): PretrainProgress {
    const lessons = [...new Set([...this.totalSamples.keys()])]
      .sort()
      .map((name) => ({
        name,
        total: this.totalSamples.get(name) ?? 0,
        current: this.currentSamples.get(name) ?? 0,
      }));
    const budget = Math.max(1, this.currentClassBudget);
    return {
      iterations: this.iterations,
      currentClass: this.currentClass,
      students: this.pool.map((student) => {
        const live = this.liveStudents.get(student.id);
        return {
          id: student.id,
          fitness: student.fitness,
          bestFitness: student.bestFitness,
          classSamples: live?.classSamples ?? 0,
          lesson: live?.lesson ?? null,
        };
      }),
      lessons,
      gpu: this.lastGpu,
      fraction: Math.min(1.0, this.currentClassSamples / budget),
      done: this.stopped,
    };
  }

  /** The live per-student state the workers report (progress). */
  private liveStudents = new Map<number, {
    classSamples: number; lesson: string | null;
  }>();

  // --- THE CLASS LOOP -------------------------------------------------------

  /** Dispatch the next class: a fresh random sample budget (the GA's
   *  mix-and-match trigger), every worker flies its slice. */
  private dispatchClass(): void {
    if (this.stopped) {
      return;
    }
    this.currentClass += 1;
    this.currentClassSamples = 0;
    this.currentSamples.clear();
    const spread = CLASS_BUDGET_MAX - CLASS_BUDGET_MIN;
    this.currentClassBudget =
      CLASS_BUDGET_MIN + Math.floor(this.rng.uniform() * (spread + 1));
    this.classesInFlight = this.workers.length;
    for (const worker of this.workers) {
      worker.postMessage({ type: "class", budget: this.currentClassBudget });
    }
  }

  private onWorkerMessage(workerIndex: number, data: unknown): void {
    const message = data as WorkerProgress | WorkerClassDone
      | { type: "snapshots"; snapshots: readonly {
          id: number; snapshot: BrainSnapshot }[] };
    if (message.type === "progress") {
      this.absorbProgress(message);
    } else if (message.type === "classDone") {
      this.absorbClassDone(message);
    } else if (message.type === "snapshots") {
      this.absorbSnapshots(message);
    }
    void workerIndex;
  }

  private absorbProgress(message: WorkerProgress): void {
    this.lastGpu = message.gpu === undefined ? [] : [message.gpu];
    for (const student of message.students) {
      this.liveStudents.set(student.id, {
        classSamples: student.classSamples,
        lesson: student.lesson,
      });
      for (const lesson of student.lessons) {
        this.totalSamples.set(lesson.name, lesson.total);
        this.currentSamples.set(lesson.name, lesson.current);
      }
    }
    // The class's sample progress: sum over students.
    let samples = 0;
    for (const student of message.students) {
      samples += student.classSamples;
    }
    this.currentClassSamples = samples;
  }

  private absorbClassDone(message: WorkerClassDone): void {
    for (const result of message.results) {
      const student = this.pool.find((s) => s.id === result.id);
      if (student === undefined) {
        continue;
      }
      student.fitness = result.fitness;
      student.bestFitness = Math.max(student.bestFitness, result.fitness);
    }
    // Cumulative per-lesson totals: the class's currents fold into the
    // totals once (the workers report cumulative totals themselves —
    // keep the host's totals as the max of the reported, never double).
    this.classesInFlight -= 1;
    if (this.classesInFlight <= 0) {
      this.iterations += 1;
      if (this.stopped) {
        return;
      }
      this.breed();
      this.dispatchClass();
    }
  }

  /** THE GA STEP, BETWEEN CLASSES: the elites survive unchanged; the
   *  rest are rebred — uniform crossover of two elite parents + a
   *  small mutation. The fresh brains ship to their workers. */
  private breed(): void {
    const ranked = [...this.pool]
      .sort((a, b) => b.bestFitness - a.bestFitness || a.id - b.id);
    const parents = ranked.slice(0, this.elites)
      .filter((student) => student.bestFitness > 0.0);
    if (parents.length < 2) {
      // First class (no graded parents yet): the pool flies as-is.
      return;
    }
    const updates: WorkerStudentSpec[] = [];
    for (const student of ranked.slice(this.elites)) {
      const a = parents[Math.floor(this.rng.uniform() * parents.length)]!;
      let b = parents[Math.floor(this.rng.uniform() * parents.length)]!;
      if (parents.length > 1) {
        while (b === a) {
          b = parents[Math.floor(this.rng.uniform() * parents.length)]!;
        }
      }
      const child = mutateBrain(
        weaveBrains(a.snapshot, b.snapshot, this.rng), this.rng);
      student.snapshot = child;
      student.fitness = 0.0;
      updates.push({
        id: student.id, snapshot: child,
        rngState: student.rngState, rngInc: student.rngInc,
      });
    }
    this.shipToOwner(updates);
  }

  /** Send bred brains to the worker that owns each student. */
  private shipToOwner(updates: readonly WorkerStudentSpec[]): void {
    const byWorker = new Map<number, WorkerStudentSpec[]>();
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

  private pendingSnapshots: { id: number; snapshot: BrainSnapshot }[] = [];
  private snapshotWaiters: Array<() => void> = [];

  private collectSnapshots():
    Promise<readonly { id: number; snapshot: BrainSnapshot }[]> {
    if (this.pendingSnapshots.length >= this.pool.length) {
      return Promise.resolve(this.pendingSnapshots);
    }
    for (const worker of this.workers) {
      worker.postMessage({ type: "requestSnapshots" });
    }
    return new Promise((resolve) => {
      this.snapshotWaiters.push(() =>
        resolve(this.pendingSnapshots));
    });
  }

  private absorbSnapshots(message: {
    type: "snapshots"; snapshots: readonly {
      id: number; snapshot: BrainSnapshot }[];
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
