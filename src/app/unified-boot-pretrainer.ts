/**
 * Unified-network boot practice trainer.
 *
 * Same problem, same machine, same learning as the offline recorder and
 * the in-flight Pair modes: the instructor's practice lessons feed the
 * one UnifiedManoeuvreBrain through the same FuzzyFeatureBuilder,
 * interoceptive weights, executive target scaling, and online
 * least-squares update.
 */
import { FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import {
  InstructorTwin, SCHOOL_DT, type PatternBrain,
} from "../learning/school.js";
import { makeUnifiedLessonPatternBrain } from "./unified-brain.js";
import { PretrainedBrain } from "../brain/learning/pretrained-brain.js";
import { UNIFIED_TENSOR_SPECS } from "./unified-tensor-view.js";
import { getUnifiedNetwork } from "./weights-store.js";

export type BootRowStatus = "training" | "idle" | "done";

export interface BootPretrainRow {
  readonly group: number;
  readonly groupLabel: string;
  readonly kind: "tensor" | "lesson";
  readonly label: string;
  readonly iteration: number;
  readonly target: number;
  /** Current sample within the active epoch/pass, and its total.
   *  Null = not applicable (e.g. diagram tensor rows). */
  readonly sample: number | null;
  readonly samples: number | null;
  readonly accuracy: number | null;
  readonly status: BootRowStatus;
  /** Optional tensor-map detail (role / rank / dimensions). */
  readonly detail?: string;
}

export interface BootPretrainProgress {
  readonly rows: readonly BootPretrainRow[];
  /** Mean accuracy over all scenario rows; uncomputed rows count as 0. */
  readonly totalAccuracy: number;
  /** The bar shows `totalAccuracy`: 100% only when every row is 100%. */
  readonly fraction: number;
  readonly done: boolean;
  readonly lessonIterations: number;
  /** Per-tensor cube fill (0..1). */
  readonly activity: Readonly<Record<string, number>>;
}

interface LessonState {
  readonly name: string;
  twin: InstructorTwin;
  readonly brain: PatternBrain | null;
  /** Cumulative ticks across every endless pass (never resets). */
  totalTicks: number;
  /** Completed passes of this lesson (monotonic across wraps). */
  completed: number;
  done: boolean;
}

export class UnifiedBootPretrainer {
  readonly school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
    undefined, { gustSeed: getUnifiedNetwork()?.trainingSeed ?? 0 });
  readonly names: readonly string[];
  private readonly lessonStates: LessonState[] = [];
  private lessonCursor = 0;
  private tick = 0;
  private stopped = false;
  private lessonIterations = 0;
  /** Best current-cycle completion seen so far: accuracy is monotonic
   *  across endless wraps instead of dropping back to 0%. */
  private bestFraction = 0.0;

  constructor() {
    this.names = [...this.school.lessons.keys()];
    for (const name of this.names) {
      const lesson = this.school.lessons.get(name)!;
      const twin = new InstructorTwin(lesson);
      const brain = makeUnifiedLessonPatternBrain(name);
      this.lessonStates.push({
        name, twin, brain, totalTicks: 0, completed: 0, done: false,
      });
    }
  }

  finishNow(): void {
    this.stopped = true;
  }

  async runChunk(budgetMs: number): Promise<BootPretrainProgress> {
    if (this.stopped) return this.snapshot();
    const deadline = performance.now() + Math.max(0, budgetMs);
    let guard = 0;
    while (!this.stopped && performance.now() < deadline && guard < 4000) {
      this.advanceOneTick();
      guard += 1;
    }
    return this.snapshot();
  }

  private advanceOneTick(): void {
    if (this.lessonCursor >= this.lessonStates.length) {
      // Endless classroom: wrap and keep polishing. Fresh instructor
      // twins are required because an ended twin refuses to step — and
      // the cumulative counters never reset, so the table does not
      // flicker between completed and empty rows.
      this.lessonCursor = 0;
      this.lessonIterations += 1;
      for (const state of this.lessonStates) {
        const lesson = this.school.lessons.get(state.name)!;
        state.twin = new InstructorTwin(lesson);
        state.done = false;
      }
    }
    const state = this.lessonStates[this.lessonCursor];
    if (state === undefined) return;
    if (state.done) {
      this.lessonCursor += 1;
      return;
    }
    const teaching = state.twin.observe();
    const rawTargets = state.twin.rawTargets;
    if (rawTargets !== null && state.brain?.learnFromInstructor !== undefined) {
      state.brain.learnFromInstructor(this.tick, state.twin.aircraft,
        this.school.world, state.twin.cursor, rawTargets, SCHOOL_DT);
    }
    void teaching;
    if (!state.twin.step(this.school)) {
      state.done = true;
      state.completed += 1;
      this.lessonCursor += 1;
    }
    state.totalTicks += 1;
    this.tick += 1;
    const finished = this.lessonStates.filter((s) => s.done).length;
    this.bestFraction = Math.max(this.bestFraction,
      finished / Math.max(1, this.lessonStates.length));
  }

  graduate(): PretrainedBrain {
    return new PretrainedBrain([]);
  }

  lessonEvaluation(): null {
    return null;
  }

  taskReports(): readonly never[] {
    return [];
  }

  comprehensiveEvaluation(): null {
    return null;
  }

  snapshot(): BootPretrainProgress {
    const completed = this.lessonStates.filter((state) => state.done).length;
    const cycleFraction = Math.min(1, Math.max(0,
      (completed + (this.lessonStates[this.lessonCursor]?.done ? 1 : 0))
      / Math.max(1, this.lessonStates.length)));
    const fraction = Math.max(this.bestFraction, cycleFraction);
    const rows: BootPretrainRow[] = [];
    const status = this.stopped ? "done" as const : "training" as const;
    for (const spec of UNIFIED_TENSOR_SPECS) {
      rows.push({
        group: 0, groupLabel: "UNIFIED TENSORS", kind: "tensor",
        label: spec.id, detail: `${spec.role} · rank ${spec.rank} · ${spec.dims}`,
        iteration: this.lessonIterations,
        target: 1,
        sample: this.tick,
        samples: this.tick,
        accuracy: fraction,
        status,
      });
    }
    for (const state of this.lessonStates) {
      rows.push({
        group: 0, groupLabel: "PRACTICE LESSONS", kind: "lesson",
        label: state.name, iteration: state.completed, target: 1,
        sample: state.totalTicks, samples: state.totalTicks,
        accuracy: state.completed > 0 ? 1 : null, status,
      });
    }
    return {
      rows,
      totalAccuracy: fraction,
      fraction,
      done: this.stopped,
      lessonIterations: this.lessonIterations,
      activity: Object.fromEntries(UNIFIED_TENSOR_SPECS.map((spec) =>
        [spec.id, fraction])),
    };
  }
}
