/**
 * ONE PRE-TRAINING STUDENT'S LESSON SESSION — the pure headless loop the
 * worker runs, extracted so Node tests can exercise the exact atomic-
 * lesson rules without a Worker global.
 *
 * Each student flies ONE whole lesson for a fixed sample target N. If a
 * ShadowFlight ends early (instructor finished, crash, cap) the SAME
 * lesson restarts next tick; the student advances only when N samples
 * have been flown. Identity, dice, and per-lesson cumulative counters
 * persist across generations; only weights are replaced by the GA.
 */
import {
  FlightSchool, InstructorTwin, ShadowFlight, QUALITY_CAP,
} from "../learning/school.js";
import { ServoPolicy } from "../learning/servo-tensor.js";
import { NumpyPcg64 } from "../core/rng.js";
import {
  cloneUnifiedSnapshot, type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import { makeUnifiedBrainFromSnapshot } from "./unified-brain.js";

export interface StudentSpec {
  readonly id: number;
  readonly snapshot: UnifiedNetworkSnapshot;
  readonly rngState: bigint;
  readonly rngInc: bigint;
}

export interface LessonSamples {
  /** Cumulative ticks this student flew of this lesson, all classes. */
  total: number;
  /** Completed whole lessons of this name (cumulative, all classes). */
  completed: number;
}

export interface LessonProgress {
  readonly name: string;
  readonly total: number;
  readonly completed: number;
  /** The student's current best grade for this lesson, normalized to
   *  0..1 (`goalScore / QUALITY_CAP`); null before the first grade. */
  readonly accuracy: number | null;
}

export interface StudentClassResult {
  readonly id: number;
  readonly fitness: number;
  readonly best: readonly (readonly [string, number])[];
  readonly classSamples: number;
  readonly lessons: readonly LessonProgress[];
}

export class StudentSession {
  readonly id: number;
  readonly rng: NumpyPcg64;
  /** Persistent whole-model snapshot (fine-tuned in place). */
  private model: UnifiedNetworkSnapshot;
  readonly lessons = new Map<string, LessonSamples>();
  flight: ShadowFlight | null = null;
  twin: InstructorTwin | null = null;
  lessonIndex = 0;
  /** Samples flown in the CURRENT lesson (0..targetSamples). */
  lessonSamples = 0;
  /** Samples flown in the current generation (all lessons). */
  classSamples = 0;
  /** Best goal score per lesson in the current generation. */
  best = new Map<string, number>();
  fitness = 0.0;
  /** Cumulative ticks this student has flown, every class. */
  lifetimeSamples = 0;
  /** Number of ShadowFlights started (diagnostics: early restarts). */
  flightsStarted = 0;

  constructor(readonly school: FlightSchool,
              readonly lessonNames: readonly string[],
              readonly targetSamples: number,
              spec: StudentSpec) {
    this.id = spec.id;
    this.model = cloneUnifiedSnapshot(spec.snapshot);
    this.rng = new NumpyPcg64(spec.rngState, spec.rngInc);
    for (const name of lessonNames) {
      this.lessons.set(name, { total: 0, completed: 0 });
    }
  }

  /** Reset the generation's lesson cursor and scores (cumulative totals
   *  and identity stay). */
  startClass(): void {
    this.classSamples = 0;
    this.lessonSamples = 0;
    this.best = new Map();
    this.lessonIndex = 0;
    this.flight = null;
    this.twin = null;
  }

  /** Replace the whole model's weights only (the GA between generations). */
  restoreWeights(snapshot: UnifiedNetworkSnapshot): void {
    this.model = cloneUnifiedSnapshot(snapshot);
  }

  snapshot(): UnifiedNetworkSnapshot {
    return cloneUnifiedSnapshot(this.model);
  }

  currentLessonName(): string | null {
    if (this.lessonIndex >= this.lessonNames.length) {
      return null;
    }
    return this.lessonNames[this.lessonIndex] ?? null;
  }

  lessonsSnapshot(): LessonProgress[] {
    return [...this.lessons.entries()].map(([name, samples]) => {
      const score = this.best.get(name);
      const accuracy = score === undefined ? null
        : Math.max(0, Math.min(1, score / QUALITY_CAP));
      return {
        name, total: samples.total, completed: samples.completed, accuracy,
      };
    });
  }

  classResult(): StudentClassResult {
    this.fitness = [...this.best.values()]
      .reduce((sum, score) => sum + score, 0.0);
    return {
      id: this.id,
      fitness: this.fitness,
      best: [...this.best.entries()],
      classSamples: this.classSamples,
      lessons: this.lessonsSnapshot(),
    };
  }

  /** One tick of this student. Returns false once the whole curriculum
   *  has been completed for this generation. */
  advanceTick(epoch: number): boolean {
    if (this.lessonIndex >= this.lessonNames.length) {
      return false;
    }
    if (this.flight === null) {
      this.startFlight(epoch);
      if (this.flight === null) {
        return false;
      }
    }
    const name = this.lessonNames[this.lessonIndex];
    const flight = this.flight;
    if (name === undefined || flight === null) {
      return false;
    }
    const flying = flight.step();
    this.classSamples += 1;
    this.lifetimeSamples += 1;
    this.lessonSamples += 1;
    const samples = this.lessonRecord(name);
    samples.total += 1;
    if (!flying) {
      // Early end (instructor finished, crash, cap): grade and restart
      // the SAME lesson next tick — never advance mid-lesson.
      const score = flight.goalScore;
      this.best.set(name, Math.max(this.best.get(name) ?? 0, score));
      this.flight = null;
      this.twin = null;
    }
    if (this.lessonSamples >= this.targetSamples) {
      this.completeLesson(name, samples);
    }
    return true;
  }

  private startFlight(epoch: number): void {
    const name = this.lessonNames[this.lessonIndex];
    if (name === undefined) {
      return;
    }
    const lesson = this.school.lessons.get(name);
    if (lesson === undefined) {
      this.lessonIndex += 1;
      this.startFlight(epoch);
      return;
    }
    this.lessonRecord(name);
    this.twin = new InstructorTwin(lesson);
    const brain = makeUnifiedBrainFromSnapshot(this.model, name);
    this.flight = new ShadowFlight(this.school, lesson, new ServoPolicy(),
      this.rng, epoch, this.twin, undefined, brain);
    this.flightsStarted += 1;
  }

  private completeLesson(name: string, samples: LessonSamples): void {
    if (this.flight !== null) {
      const score = this.flight.goalScore;
      this.best.set(name, Math.max(this.best.get(name) ?? 0, score));
      this.flight.release();
    }
    samples.completed += 1;
    this.lessonSamples = 0;
    this.lessonIndex += 1;
    this.flight = null;
    this.twin = null;
  }

  private lessonRecord(name: string): LessonSamples {
    let record = this.lessons.get(name);
    if (record === undefined) {
      record = { total: 0, completed: 0 };
      this.lessons.set(name, record);
    }
    return record;
  }
}
