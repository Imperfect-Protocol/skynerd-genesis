/**
 * THE GENETIC CLASSROOM — pre-training as evolution, not per-lesson
 * pattern brains. One pool of students (ServoPolicy each), every
 * generation the whole curriculum flies headlessly per student (the
 * school's own demonstration + exam pipeline), the k best survive and
 * the rest are rebred from them: uniform crossover (`weaveBrains`)
 * plus a small mutation (`mutateBrain`).
 *
 * The engine is CHUNKED for the browser boot dialog: `advanceChunk`
 * flies within a wall-clock budget and returns a progress snapshot;
 * `finish()` freezes the pool and returns the k best policies, ranked.
 * Deterministic: same seed, same students, same ranking.
 */
import {
  MAX_GENETIC_CHUNK_STEPS, MAX_GENETIC_PARENT_RETRIES,
} from "../core/loop-limits.js";
import { NumpyPcg64 } from "../core/rng.js";
import { FlightSchool, RNG0_STATE, RNG0_INC, SchoolSession } from "./school.js";
import { FlightInstruments } from "./instruments.js";
import { TRIM_SPEED } from "./flight.js";
import { ServoPolicy } from "./servo-tensor.js";
import { weaveBrains, mutateBrain } from "./ai-pilot.js";

/** The pool size (the user's N). */
export const GENETIC_STUDENTS = 10;
/** The survivors kept unchanged each generation (the user's k). */
export const GENETIC_ELITES = 5;

interface GaStudent {
  /** 1-based, stable across generations (the dropdown's Student i). */
  readonly id: number;
  policy: ServoPolicy;
  /** The student's best score per lesson in the CURRENT generation. */
  best: Map<string, number>;
  /** The last completed generation's fitness (Σ best scores). */
  fitness: number;
  generationsFlown: number;
  session: SchoolSession | null;
  current: ReturnType<SchoolSession["nextFlight"]>;
}

/** The boot dialog's progress view. */
export interface GaProgress {
  generation: number;
  students: readonly {
    readonly id: number;
    readonly fitness: number;
    readonly generationsFlown: number;
    readonly flying: boolean;
  }[];
  /** 0..1 — how far the current generation has flown. */
  fraction: number;
  done: boolean;
}

export interface GeneticClassroomOptions {
  /** Lesson subset (tests fly a small curriculum). */
  lessons?: readonly string[];
  students?: number;
  elites?: number;
  /** Master seed: distinct per classroom, shared by all runs that
   *  should reproduce each other. */
  seed?: bigint;
  /** Fixed headless exam cap, seconds ("auto" when omitted). */
  examCap?: number;
}

export class GeneticClassroom {
  readonly school: FlightSchool;
  private readonly students: GaStudent[] = [];
  private readonly elites: number;
  private readonly examCap: number | "auto";
  /** The curriculum subset this classroom flies (tests fly a small one). */
  private readonly lessonNames: readonly string[];
  /** The classroom's dice: generations and breeding draws. */
  private readonly rng: NumpyPcg64;
  private generationIndex = 1;
  private studentCursor = 0;
  private stopped = false;

  constructor(options: GeneticClassroomOptions = {}) {
    this.school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
      undefined, { gustSeed: 0 });
    this.elites = options.elites ?? GENETIC_ELITES;
    this.examCap = options.examCap ?? "auto";
    const seed = options.seed ?? RNG0_STATE;
    this.rng = new NumpyPcg64(seed, RNG0_INC);
    const n = options.students ?? GENETIC_STUDENTS;
    const names = options.lessons ?? [...this.school.lessons.keys()];
    this.lessonNames = Object.freeze([...names]);    for (let i = 0; i < n; i++) {
      const policy = new ServoPolicy();
      // Distinct deterministic priors per student: the state stream
      // shifts by the student index, the increment stays odd.
      const childState = seed + BigInt(2 * i + 1);
      const childInc = (RNG0_INC + BigInt(2 * i)) | 1n;
      policy.installPriors(0, new NumpyPcg64(childState, childInc));
      this.students.push({
        id: i + 1,
        policy,
        best: new Map(),
        fitness: 0.0,
        generationsFlown: 0,
        session: null,
        current: null,
      });
    }
    void names;
  }

  /** The student whose aircraft is in the air right now (1-based). */
  get flyingStudentId(): number {
    return this.students[this.studentCursor]?.id ?? 0;
  }

  /** Read-only view of the pool's live brains (diagnostics and tests). */
  policies(): readonly ServoPolicy[] {
    return this.students.map((s) => s.policy);
  }

  /** Stop after the current generation (the Done button). */
  finishNow(): void {
    this.stopped = true;
  }

  /** Fly within a wall-clock budget; returns the progress snapshot. */
  advanceChunk(budgetMs: number): GaProgress {
    const deadline = performance.now() + Math.max(0, budgetMs);
    for (let guard = 0;
         guard < MAX_GENETIC_CHUNK_STEPS
           && !this.stopped && performance.now() < deadline;
         guard++) {
      const student = this.students[this.studentCursor];
      if (student === undefined) {
        this.breed();                    // generation complete
        continue;
      }
      if (student.session === null) {
        student.session = new SchoolSession(this.school, student.policy, {
          lessons: this.lessonNames,
          examCap: this.examCap,
        });
        student.best = new Map();
        student.current = null;
      }
      if (student.current === null) {
        student.current = student.session.nextFlight();
        if (student.current === null) {
          this.completeGeneration(student);
          continue;
        }
      }
      // One tick of the current flight.
      const flying = student.current.flight.step();
      const name = student.current.lesson.name;
      if (!flying) {
        student.session.absorbFlight();
        const score = student.session.scores.get(name);
        if (score !== undefined) {
          student.best.set(name, Math.max(student.best.get(name) ?? 0, score));
        }
        student.current = null;
      }
    }
    return this.snapshot();
  }

  /** One student's lap is over: record fitness, move to the next. */
  private completeGeneration(student: GaStudent): void {
    student.fitness = [...student.best.values()]
      .reduce((sum, score) => sum + score, 0.0);
    student.generationsFlown += 1;
    student.session = null;
    student.current = null;
    this.studentCursor += 1;
  }

  /** The generation's selection step: elites pass unchanged; the rest
   *  are rebred from them (uniform crossover + mutation). */
  private breed(): void {
    this.studentCursor = 0;
    this.generationIndex += 1;
    const ranked = [...this.students].sort((a, b) =>
      b.fitness - a.fitness || a.id - b.id);
    const parents = ranked.slice(0, this.elites)
      .filter((s) => s.generationsFlown > 0);
    if (parents.length < 2) {
      // First generation or a degenerate pool: keep the pool as-is.
      return;
    }
    for (const student of ranked.slice(this.elites)) {
      const a = parents[Math.floor(this.rng.uniform() * parents.length)]!;
      let b = parents[Math.floor(this.rng.uniform() * parents.length)]!;
      if (parents.length > 1) {
        for (let guard = 0;
             guard < MAX_GENETIC_PARENT_RETRIES && b === a; guard++) {
          b = parents[Math.floor(this.rng.uniform() * parents.length)]!;
        }
        if (b === a) {
          const index = parents.indexOf(a);
          b = parents[(index + 1) % parents.length]!;
        }
      }
      const child = weaveBrains(a.policy.snapshot(), b.policy.snapshot(),
        this.rng);
      student.policy.restore(mutateBrain(child, this.rng));
      student.fitness = 0.0;
      student.best = new Map();
    }
  }

  /** Freeze the pool: the k best policies, ranked best-first. */
  finish(): ServoPolicy[] {
    this.stopped = true;
    const ranked = [...this.students].sort((a, b) =>
      b.fitness - a.fitness || a.id - b.id);
    return ranked.slice(0, this.elites).map((s) => {
      const copy = new ServoPolicy();
      copy.restore(s.policy.snapshot());
      return copy;
    });
  }

  snapshot(): GaProgress {
    const flying = this.students[this.studentCursor];
    const students = this.students.map((s) => ({
      id: s.id,
      fitness: s.fitness,
      generationsFlown: s.generationsFlown,
      flying: s === flying,
    }));
    // Generation progress: finished students this lap, plus the flying
    // student's share of the curriculum's lessons.
    const doneCount = this.students
      .filter((s) => s.session === null).length;
    const lessonCount = Math.max(1, this.lessonNames.length);
    const flyingLessons = flying === undefined || flying.session === null
      ? 0 : flying.best.size;
    const fraction = Math.min(1.0,
      (doneCount + Math.min(1.0, flyingLessons / lessonCount))
      / Math.max(1, this.students.length));
    return {
      generation: this.generationIndex,
      students,
      fraction,
      done: this.stopped,
    };
  }
}
