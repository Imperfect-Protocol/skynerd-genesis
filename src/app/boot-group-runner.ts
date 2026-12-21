/**
 * One Flight School group's endless training loop. Every runner is
 * independent: it owns only its group's lesson heads and repeatedly
 * backprops into the SHARED tensor weights. No active group, no group
 * switch, no barrier with the other runners.
 */
import { PRETRAIN_GROUPS } from "./boot-groups.js";
import { SharedBrainWeights } from "../brain/learning/shared-weights.js";
import {
  buildLessonHead, buildTensorRunners, defaultOptions,
  evaluateLessonE2E, lessonTitle, makeSchool, runLessonExamples,
  tensorDetailOf, tensorIdsOf, trainOneEpoch,
  type BootGroupSnapshot, type BootPretrainOptions, type BootRowStatus,
  type LessonE2EReport, type LessonEvaluation, type LessonHead, type RunningTask,
} from "./boot-curriculum.js";

export class BootGroupRunner {
  readonly group: number;
  readonly options: Required<BootPretrainOptions>;
  readonly school = makeSchool();
  private readonly runners: readonly RunningTask[];
  private readonly heads = new Map<string, LessonHead>();
  private groupIterations = 0;
  private tensorCursor = 0;
  private stopped = false;

  constructor(group: number, shared: SharedBrainWeights,
              options: BootPretrainOptions = {}, initialize: boolean = false) {
    if (!Number.isInteger(group) || group < 0
        || group >= PRETRAIN_GROUPS.length) {
      throw new Error(`boot-group-runner: bad group ${group}`);
    }
    this.group = group;
    this.options = defaultOptions(options);
    this.runners = buildTensorRunners(this.options, shared, initialize);
  }

  get done(): boolean {
    return this.stopped;
  }

  /** Tensor backprop steps this thread has pushed into the shared
   *  buffer (used by the headless cadence test). */
  get tensorSteps(): number {
    return this.tensorCursor;
  }

  stop(): void {
    this.stopped = true;
  }

  /** Tensor-only stepping: group 0's own loop, and the shared-prefix
   *  work every lesson group performs before its lesson pass. */
  runTensorIterations(count: number, onProgress?: () => void): void {
    for (let index = 0; index < count && !this.stopped; index++) {
      trainOneEpoch(this.runners[this.tensorCursor
        % this.runners.length], this.options, onProgress);
      this.tensorCursor += 1;
    }
  }

  runLessonPass(onProgress?: () => void): void {
    if (this.stopped) {
      return;
    }
    for (const name of PRETRAIN_GROUPS[this.group].lessons) {
      let entry = this.heads.get(name);
      if (entry === undefined) {
        entry = buildLessonHead(this.school, name, this.runners,
          this.options);
        this.heads.set(name, entry);
      }
      onProgress?.();
      runLessonExamples(entry, this.runners, name, this.options, onProgress);
    }
    this.groupIterations += 1;
  }

  /** Full-flight acceptance metrics for the comprehensive group. */
  evaluateE2E(): LessonE2EReport | null {
    if (this.group !== PRETRAIN_GROUPS.length - 1) {
      return null;
    }
    const entry = this.heads.get("comprehensive");
    return entry === undefined ? null
      : evaluateLessonE2E(entry, this.runners, "comprehensive",
        this.options);
  }

  snapshot(): BootGroupSnapshot {
    const status: BootRowStatus = this.stopped ? "done" : "training";
    if (this.group === 0) {
      const rows = tensorIdsOf(this.options.tensorMap).map((tensorId) => {
        const matching = this.runners.filter((runner) =>
          runner.spec.tensorId === tensorId);
        const epoch = matching.reduce((max, runner) =>
          Math.max(max, runner.epoch), 0);
        const accuracy = matching.length === 0 || epoch === 0 ? null
          : matching.reduce((max, runner) =>
            Math.max(max, runner.validationAccuracy), 0);
        const sample = matching.reduce((max, runner) =>
          Math.max(max, runner.currentSample), 0);
        const samples = matching.reduce((max, runner) =>
          Math.max(max, runner.totalSamples), 0);
        return {
          group: this.group, groupLabel: PRETRAIN_GROUPS[this.group].label,
          kind: "tensor" as const, label: tensorId,
          detail: tensorDetailOf(this.options.tensorMap, tensorId),
          iteration: epoch,
          target: this.options.epochs, sample, samples, accuracy, status,
        };
      });
      return { group: this.group, rows, lessonIterations: 0, evaluations: {} };
    }
    const rows = PRETRAIN_GROUPS[this.group].lessons.map((name) => {
      const head = this.heads.get(name);
      return {
        group: this.group, groupLabel: PRETRAIN_GROUPS[this.group].label,
        kind: "lesson" as const, label: lessonTitle(name),
        iteration: this.groupIterations, target: 1,
        sample: head?.currentSample ?? 0,
        samples: head?.totalSamples ?? 0,
        accuracy: head?.evaluation?.accuracy ?? null,
        status,
      };
    });
    const evaluations: Record<string, LessonEvaluation | null> = {};
    for (const [name, head] of this.heads) {
      evaluations[name] = head.evaluation;
    }
    return {
      group: this.group, rows, lessonIterations: this.groupIterations,
      evaluations,
    };
  }
}
