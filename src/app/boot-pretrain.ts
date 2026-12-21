/**
 * STAGE A SUPERVISED PRETRAINING for the boot dialog (plan §5.1 /
 * Appendix B.9 Phase 1): the initial Flight School screen is an ENDLESS
 * grouped curriculum.
 *
 * Each group now owns its own Web Worker. All workers attach MlpClassifier
 * views to ONE SharedArrayBuffer and race: no active group, no barriers,
 * no Atomics, no locks. The four perception tensors are therefore shared
 * state that every group's backprop writes into concurrently. Group 0's
 * thread trains deterministic classifications; the lesson threads train
 * continuous control policies and causal control-to-perception dynamics,
 * then push their combined control/perception error back into those same
 * shared tensors. Lesson regressors use the explicit hybrid rule in
 * ADR-008: backprop plus gradient-modulated local Hebbian plasticity.
 *
 * Only the person's DONE press freezes the checkpoints into the
 * `PretrainedBrain` transplanted into the live Astra stack.
 */
import { FEATURE_CHANNELS } from "../brain/learning/pretraining.js";
import { SharedBrainWeights } from "../brain/learning/shared-weights.js";
import {
  PretrainedBrain, type PretrainedModelEntry,
} from "../brain/learning/pretrained-brain.js";
import { PRETRAIN_GROUPS } from "./boot-groups.js";
import { BootGroupRunner } from "./boot-group-runner.js";
import {
  TASKS, buildTensorRunners, defaultOptions, initialGroupRows,
  makeSchool, taskInputSize, taskOutputSize, tensorIdsOf, totalAccuracyOf,
  type BootGroupSnapshot, type BootPretrainOptions,
  type BootPretrainRow, type BootPretrainTaskReport, type LessonE2EReport,
  type LessonEvaluation, type RunningTask,
} from "./boot-curriculum.js";

export {
  totalAccuracyOf,
  type BootPretrainOptions,
  type BootPretrainRow,
  type BootPretrainTaskReport,
  type BootRowStatus,
} from "./boot-curriculum.js";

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

export interface BootWorkerInit {
  readonly type: "init";
  readonly group: number;
  /** Serializable options: tensorMap is posted as its plain JSON config
   *  (methods are reconstructed inside the worker). */
  readonly options: Omit<Required<BootPretrainOptions>, "tensorMap"> & {
    readonly tensorMap: unknown;
  };
  readonly buffer: SharedArrayBuffer;
}

export interface BootWorkerStop {
  readonly type: "stop";
}

export interface BootWorkerProgress {
  readonly type: "progress";
  readonly snapshot: BootGroupSnapshot;
}

/** Structural worker surface: Node tests inject fakes; the browser
 *  passes real `Worker`s, with the DOM type kept out of this module. */
export interface BootWorkerHandle {
  postMessage(message: BootWorkerInit | BootWorkerStop): void;
  terminate(): void;
  onmessage: ((event: { data: BootWorkerProgress }) => void) | null;
}

export type BootWorkerFactory = (url: string) => BootWorkerHandle;

export class BootPretrainer {
  readonly school = makeSchool();
  readonly names: readonly string[];
  readonly epochs: number;
  readonly tensorIterations: number;
  readonly shared: SharedBrainWeights;
  private readonly options: Required<BootPretrainOptions>;
  private readonly runners: readonly RunningTask[];
  private readonly groupRunners: readonly BootGroupRunner[];
  private readonly workers: readonly BootWorkerHandle[] = [];
  private readonly snapshots = new Map<number, BootGroupSnapshot>();
  private stopped = false;
  private finalized = false;
  private headlessCursor = 0;
  private readonly entries: PretrainedModelEntry[] = [];
  private readonly reports = new Map<string, BootPretrainTaskReport>();

  constructor(options: BootPretrainOptions = {},
              workerFactory?: BootWorkerFactory) {
    this.options = defaultOptions(options);
    this.names = [...this.school.lessons.keys()];
    this.epochs = this.options.epochs;
    this.tensorIterations = this.options.tensorIterations;
    this.shared = new SharedBrainWeights(TASKS.map((spec) => ({
      inputSize: taskInputSize(spec.task, this.options.tensorMap),
      hiddenSize: this.options.hiddenSize,
      outputSize: taskOutputSize(spec.task),
    })));
    // The host seeds the ONE buffer. Everything after this attaches to
    // the same cells without reinitialising them.
    this.runners = buildTensorRunners(this.options, this.shared, true);
    this.groupRunners = workerFactory === undefined
      ? PRETRAIN_GROUPS.map((_, group) =>
        new BootGroupRunner(group, this.shared, this.options, false))
      : [];
    if (workerFactory !== undefined) {
      this.startWorkers(workerFactory);
    }
  }

  private startWorkers(factory: BootWorkerFactory): void {
    const url = new URL("./boot-group-worker.js", import.meta.url).href;
    for (let group = 0; group < PRETRAIN_GROUPS.length; group++) {
      const worker = factory(url);
      worker.onmessage = (event) => {
        if (event.data.type === "progress") {
          this.snapshots.set(group, event.data.snapshot);
        }
      };
      worker.postMessage({
        type: "init", group,
        options: {
          ...this.options,
          tensorMap: this.options.tensorMap.config,
        },
        buffer: this.shared.buffer,
      });
      (this.workers as BootWorkerHandle[]).push(worker);
    }
  }

  /** Loaded tensor-map configuration used by the boot dialog. */
  get tensorMap() {
    return this.options.tensorMap;
  }

  /** The classroom is endless: only the person's DONE press ends it. */
  get done(): boolean {
    return this.stopped;
  }

  finishNow(): void {
    if (this.stopped) {
      return;
    }
    this.stopped = true;
    for (const worker of this.workers) {
      worker.postMessage({ type: "stop" });
      worker.terminate();
    }
    for (const runner of this.groupRunners) {
      runner.stop();
    }
    this.syncHeadless();
    this.finalizeAll();
  }

  /** One browser paint slice. Worker mode simply lets the seven racing
   *  threads advance and paints the latest messages; headless mode
   *  interleaves the same runners deterministically for the tests. */
  async runChunk(budgetMs: number): Promise<BootPretrainProgress> {
    if (this.stopped) {
      return this.snapshot();
    }
    if (this.workers.length > 0) {
      await new Promise<void>((resolve) => { setTimeout(resolve, budgetMs); });
      return this.snapshot();
    }
    const deadline = performance.now() + budgetMs;
    while (!this.stopped) {
      const runner = this.groupRunners[this.headlessCursor];
      this.headlessCursor = (this.headlessCursor + 1)
        % this.groupRunners.length;
      if (runner.group === 0) {
        runner.runTensorIterations(1);
      } else {
        runner.runTensorIterations(this.tensorIterations);
        runner.runLessonPass();
      }
      this.snapshots.set(runner.group, runner.snapshot());
      if (performance.now() >= deadline) {
        break;
      }
    }
    return this.snapshot();
  }

  /** Deterministic tensor-only stepping (headless scripted runs/tests). */
  runEpochs(count: number): void {
    if (this.workers.length > 0 || this.stopped) {
      return;
    }
    this.groupRunners[0].runTensorIterations(count);
    this.syncHeadless();
  }

  /** Deterministic lesson stepping (headless scripted runs/tests). */
  runLessonPasses(count: number): void {
    if (this.workers.length > 0 || this.stopped) {
      return;
    }
    for (const runner of this.groupRunners) {
      if (runner.group > 0) {
        for (let index = 0; index < count; index++) {
          runner.runTensorIterations(this.tensorIterations);
          runner.runLessonPass();
        }
      }
    }
    this.syncHeadless();
  }

  private syncHeadless(): void {
    if (this.workers.length > 0) {
      return;
    }
    for (const runner of this.groupRunners) {
      this.snapshots.set(runner.group, runner.snapshot());
    }
  }

  private finalizeAll(): void {
    if (this.finalized) {
      return;
    }
    this.finalized = true;
    for (const runner of this.runners) {
      runner.model.freeze();
      const validation = runner.model.evaluate(runner.validation);
      const test = runner.model.evaluate(runner.test);
      this.reports.set(runner.spec.task, {
        task: runner.spec.task, tensorId: runner.spec.tensorId,
        axisId: runner.spec.axisId, validation, test,
      });
      this.entries.push({
        task: runner.spec.task,
        tensorId: runner.spec.tensorId,
        axisId: runner.spec.axisId,
        snapshot: runner.model.snapshot(),
      });
    }
  }

  graduate(): PretrainedBrain {
    this.finalizeAll();
    return new PretrainedBrain(this.entries);
  }

  snapshot(): BootPretrainProgress {
    this.syncHeadless();
    const rows: BootPretrainRow[] = [];
    for (let group = 0; group < PRETRAIN_GROUPS.length; group++) {
      const snapshot = this.snapshots.get(group);
      const fallback = initialGroupRows(group, this.options.epochs,
        this.stopped ? "done" : "training", this.options.tensorMap);
      const groupRows = snapshot?.rows ?? fallback;
      rows.push(...groupRows.map((row) => this.stopped
        ? { ...row, status: "done" as const } : row));
    }
    const totalAccuracy = totalAccuracyOf(rows);
    const fraction = totalAccuracy;
    const activity: Record<string, number> = {};
    for (const tensorId of tensorIdsOf(this.options.tensorMap)) {
      activity[tensorId] = 0.85 * fraction;
    }
    for (const runner of this.runners) {
      const pass = Math.min(1.0, runner.epoch / this.options.epochs);
      const accuracy = runner.model.evaluate(runner.validation).accuracy;
      activity[runner.spec.tensorId] = Math.max(activity[runner.spec.tensorId],
        Math.max(0.0, accuracy) * pass);
    }
    return {
      rows, totalAccuracy, fraction, done: this.done,
      lessonIterations: [...this.snapshots.values()].reduce((sum, value) =>
        sum + value.lessonIterations, 0),
      activity,
    };
  }

  taskReports(): readonly BootPretrainTaskReport[] {
    return [...this.reports.values()];
  }

  lessonEvaluation(name: string): LessonEvaluation | null {
    for (const snapshot of this.snapshots.values()) {
      const evaluation = snapshot.evaluations[name];
      if (evaluation !== null && evaluation !== undefined) {
        return evaluation;
      }
    }
    return null;
  }

  lessonAccuracy(name: string): number | null {
    return this.lessonEvaluation(name)?.accuracy ?? null;
  }

  /** Headless e2e access; browser workers expose row progress, not their
   *  private per-channel model state. */
  comprehensiveEvaluation(): LessonE2EReport | null {
    return this.groupRunners[this.groupRunners.length - 1]?.evaluateE2E()
      ?? null;
  }
}
