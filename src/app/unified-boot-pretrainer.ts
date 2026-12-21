/**
 * Unified-network boot practice trainer.
 *
 * Same problem, same machine, same learning as the offline recorder and
 * the in-flight Pair modes: the instructor's practice lessons feed the
 * one UnifiedMissionBrain through the same FuzzyFeatureBuilder, energy
 * weights, execution target scaling, and online least-squares update.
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
import type {
  BootPretrainProgress, BootPretrainRow,
} from "./boot-pretrain.js";

interface LessonState {
  readonly name: string;
  readonly twin: InstructorTwin;
  readonly brain: PatternBrain | null;
  ticks: number;
  done: boolean;
}

export class UnifiedBootPretrainer {
  readonly school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  readonly names: readonly string[];
  private readonly lessonStates: LessonState[] = [];
  private lessonCursor = 0;
  private tick = 0;
  private stopped = false;
  private lessonIterations = 0;

  constructor() {
    this.names = [...this.school.lessons.keys()];
    for (const name of this.names) {
      const lesson = this.school.lessons.get(name)!;
      const twin = new InstructorTwin(lesson);
      const brain = makeUnifiedLessonPatternBrain(name);
      this.lessonStates.push({ name, twin, brain, ticks: 0, done: false });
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
      // Endless classroom: wrap and keep polishing.
      this.lessonCursor = 0;
      for (const state of this.lessonStates) {
        state.done = false;
        state.ticks = 0;
      }
      this.lessonIterations += 1;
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
      this.lessonCursor += 1;
    }
    state.ticks += 1;
    this.tick += 1;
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
    const fraction = Math.min(1, Math.max(0,
      (completed + (this.lessonStates[this.lessonCursor]?.done ? 1 : 0))
      / Math.max(1, this.lessonStates.length)));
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
        label: state.name, iteration: state.done ? 1 : 0, target: 1,
        sample: state.ticks, samples: state.ticks,
        accuracy: state.done ? 1 : null, status,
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
