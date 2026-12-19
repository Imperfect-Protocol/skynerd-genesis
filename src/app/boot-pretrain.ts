/**
 * STAGE A SUPERVISED PRETRAINING for the boot dialog (plan §5.1 /
 * Appendix B.9 Phase 1): the initial Flight School screen is an ENDLESS
 * grouped curriculum.
 *
 * Group 0 trains the deterministic tensor classifications with local
 * backpropagation (known intermediate outputs). Each later group trains
 * its flight lessons: the already-trained tensor classifiers are TRUSTED
 * to supply the missing intermediate targets for a lesson head ("A's
 * answer is used as if it were ground truth for B"), and the
 * instructor's SERVO OUTPUTS are backpropagated through the head AND
 * back into the tensors — error flows both ways. Accuracy is measured
 * where the error originates: perception outputs on tensor rows, servo
 * outputs on lesson rows. One lesson iteration costs `tensorIterations`
 * (default 100) tensor backprop iterations.
 *
 * Only the person's DONE press freezes the checkpoints into the
 * `PretrainedBrain` transplanted into the live Astra stack.
 */
import { FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import { DEFAULT_PROFILE, type AircraftProfile }
  from "../brain/config/profile.js";
import {
  FEATURE_CHANNELS, buildDataset, splitByEpisode, MlpClassifier,
  type Dataset, type LabelledSample, type PretrainTask,
} from "../brain/learning/pretraining.js";
import { type ClassificationReport }
  from "../brain/evaluation/metrics.js";
import {
  PretrainedBrain, type PretrainedModelEntry,
} from "../brain/learning/pretrained-brain.js";
import { PRETRAIN_GROUPS } from "./boot-groups.js";
import { buildLessonDataset, servoLabelOf, SERVO_CHANNELS,
  type LessonDataset } from "./lesson-samples.js";

export interface BootPretrainOptions {
  readonly episodes?: number;
  readonly ticksPerEpisode?: number;
  /** Epochs in one tensor pass (the bar/cube fill rate). */
  readonly epochs?: number;
  /** Tensor backprop iterations per lesson iteration (default 100). */
  readonly tensorIterations?: number;
  readonly lessonTicks?: number;
  readonly hiddenSize?: number;
  readonly learningRate?: number;
  readonly lessonLearningRate?: number;
  readonly seedBase?: number;
  readonly profile?: AircraftProfile;
}

export type BootRowStatus = "training" | "idle" | "done";

/** The boot bar's value: one vote per scenario row, measured at that
 *  scenario's own backprop output (perception tensors initially, servo
 *  actions in flight lessons). A row whose accuracy is not yet computed
 *  votes 0, so the bar reaches 100% only when EVERY row is 100%. */
export function totalAccuracyOf(
  rows: readonly Pick<BootPretrainRow, "accuracy">[]): number {
  if (rows.length === 0) {
    return 0.0;
  }
  const sum = rows.reduce((total, row) => total + (row.accuracy ?? 0.0), 0.0);
  return Math.min(1.0, Math.max(0.0, sum / rows.length));
}

export interface BootPretrainRow {
  readonly group: number;
  readonly groupLabel: string;
  readonly kind: "tensor" | "lesson";
  readonly label: string;
  readonly iteration: number;
  readonly target: number;
  readonly accuracy: number | null;
  readonly status: BootRowStatus;
}

export interface BootPretrainProgress {
  readonly rows: readonly BootPretrainRow[];
  /** Mean accuracy over all scenario rows; uncomputed rows count as 0. */
  readonly totalAccuracy: number;
  /** The bar shows `totalAccuracy`: 100% only when every row is 100%. */
  readonly fraction: number;
  readonly done: boolean;
  readonly activeGroup: number;
  readonly lessonIterations: number;
  /** Per-tensor cube fill (0..1). */
  readonly activity: Readonly<Record<string, number>>;
}

export interface BootPretrainTaskReport {
  readonly task: PretrainTask;
  readonly tensorId: string;
  readonly axisId: string;
  readonly validation: ClassificationReport;
  readonly test: ClassificationReport;
}

interface TaskSpec {
  readonly task: PretrainTask;
  readonly tensorId: string;
  readonly axisId: string;
  readonly label: string;
}

const TASKS: readonly TaskSpec[] = [
  { task: "PitchClass", tensorId: "FlightTensor", axisId: "PitchClass",
    label: "FlightTensor · PitchClass" },
  { task: "BankClass", tensorId: "FlightTensor", axisId: "BankClass",
    label: "FlightTensor · BankClass" },
  { task: "AltitudeBand", tensorId: "LocationTensor", axisId: "AltitudeBand",
    label: "LocationTensor · AltitudeBand" },
  { task: "StallMargin", tensorId: "EnergyTensor", axisId: "StallMargin",
    label: "EnergyTensor · StallMargin" },
];

const ALL_TENSORS = [
  "MissionTensor", "IntuitionTensor", "LocationTensor", "FlightTensor",
  "EnergyTensor", "ControlsTensor", "ManeuverTensor", "ServoTensor",
  "ActuatorFeedbackTensor", "ErrorTensor",
] as const;

interface RunningTask {
  readonly spec: TaskSpec;
  readonly train: readonly LabelledSample[];
  readonly validation: readonly LabelledSample[];
  readonly test: readonly LabelledSample[];
  readonly model: MlpClassifier;
  epoch: number;
  validationAccuracy: number;
}

interface LessonHead {
  readonly dataset: LessonDataset;
  readonly head: MlpClassifier;
  evaluation: ClassificationReport | null;
}

function lessonTitle(name: string): string {
  const spaced = name.replace(/_/g, " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

export class BootPretrainer {
  readonly school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  readonly names: readonly string[];
  readonly epochs: number;
  readonly tensorIterations: number;
  private readonly options: Required<BootPretrainOptions>;
  private readonly runners: readonly RunningTask[];
  private readonly heads = new Map<string, LessonHead>();
  private readonly groupIterations: number[] =
    PRETRAIN_GROUPS.map(() => 0);
  private activeGroup = 0;
  private tensorSteps = 0;
  private tensorCursor = 0;
  private stopped = false;
  private finalized = false;
  private readonly entries: PretrainedModelEntry[] = [];
  private readonly reports = new Map<string, BootPretrainTaskReport>();

  constructor(options: BootPretrainOptions = {}) {
    this.options = {
      episodes: options.episodes ?? 10,
      ticksPerEpisode: options.ticksPerEpisode ?? 180,
      epochs: options.epochs ?? 20,
      tensorIterations: options.tensorIterations ?? 100,
      lessonTicks: options.lessonTicks ?? 200,
      hiddenSize: options.hiddenSize ?? 10,
      learningRate: options.learningRate ?? 0.05,
      lessonLearningRate: options.lessonLearningRate ?? 0.01,
      seedBase: options.seedBase ?? 5000,
      profile: options.profile ?? DEFAULT_PROFILE,
    };
    this.names = [...this.school.lessons.keys()];
    this.epochs = this.options.epochs;
    this.tensorIterations = this.options.tensorIterations;
    this.runners = TASKS.map((spec, index) => this.newRunner(spec, index));
  }

  private newRunner(spec: TaskSpec, index: number): RunningTask {
    const dataset: Dataset = buildDataset({
      task: spec.task,
      episodes: this.options.episodes,
      ticksPerEpisode: this.options.ticksPerEpisode,
      seedBase: this.options.seedBase + index * 1000,
    }, this.options.profile);
    const trainEpisodes = Math.max(1, this.options.episodes - 2);
    const split = splitByEpisode(dataset, trainEpisodes, 1);
    return {
      spec,
      train: split.train,
      validation: split.validation,
      test: split.test.length > 0 ? split.test : split.validation,
      model: new MlpClassifier(FEATURE_CHANNELS.length,
        this.options.hiddenSize, dataset.labels, {
          datasetVersion: dataset.version,
          labelVersion: dataset.labelVersion,
          profileVersion: dataset.profileVersion,
          modelVersion: `mlp-${spec.task.toLowerCase()}-v1`,
        }, this.options.seedBase + index * 17),
      epoch: 0,
      validationAccuracy: 0.0,
    };
  }

  /** The group the dialog is currently training. */
  get activeGroupIndex(): number {
    return this.activeGroup;
  }

  /** NEXT GROUP — cycles back to the first group after the last one. */
  nextGroup(): number {
    this.activeGroup = (this.activeGroup + 1) % PRETRAIN_GROUPS.length;
    this.tensorSteps = 0;
    return this.activeGroup;
  }

  /** TRAIN — jump straight to a group. */
  setGroup(index: number): void {
    if (!Number.isInteger(index) || index < 0
        || index >= PRETRAIN_GROUPS.length) {
      throw new Error(`boot-pretrain: bad group ${index}`);
    }
    this.activeGroup = index;
    this.tensorSteps = 0;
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
    this.finalizeAll();
  }

  /** Train for up to `budgetMs` of wall time: `tensorIterations` tensor
   *  backprop steps, then one pass over the active group's lessons. */
  runChunk(budgetMs: number): BootPretrainProgress {
    const deadline = performance.now() + budgetMs;
    while (!this.stopped) {
      if (this.activeGroup > 0
          && this.tensorSteps >= this.tensorIterations) {
        this.runLessonPass();
        this.tensorSteps = 0;
        if (performance.now() >= deadline) {
          break;
        }
      }
      this.trainOneEpoch(this.runners[this.tensorCursor
        % this.runners.length]);
      this.tensorCursor += 1;
      this.tensorSteps += 1;
      if (performance.now() >= deadline) {
        break;
      }
    }
    return this.progress();
  }

  /** Deterministic tensor-only stepping (scripted runs / tests). */
  runEpochs(count: number): void {
    for (let index = 0; index < count && !this.stopped; index++) {
      this.trainOneEpoch(this.runners[index % this.runners.length]);
    }
  }

  /** Deterministic lesson stepping (scripted runs / tests). */
  runLessonPasses(count: number): void {
    for (let index = 0; index < count && !this.stopped; index++) {
      this.runLessonPass();
    }
  }

  private trainOneEpoch(runner: RunningTask): void {
    runner.model.train(runner.train, {
      hiddenSize: this.options.hiddenSize,
      epochs: 1,
      learningRate: this.options.learningRate,
      seed: 0,
    });
    runner.epoch += 1;
    runner.validationAccuracy = runner.model.evaluate(runner.validation).accuracy;
  }

  /** One lesson iteration: trusted tensor outputs -> head -> the
   *  instructor's SERVO OUTPUT. The servo error originates at that
   *  output and goes back into the head AND into the tensor classifiers
   *  (both ways). Accuracy for the row is measured at the servo output. */
  private runLessonPass(): void {
    const group = PRETRAIN_GROUPS[this.activeGroup];
    for (const name of group.lessons) {
      const entry = this.lessonHead(name);
      const examples = entry.dataset.samples.flatMap((sample) =>
        Array.from({ length: SERVO_CHANNELS }, (_, channel) => ({
          features: this.trustedFeatures(sample.features, channel),
          label: servoLabelOf(sample.actions[channel] ?? -1),
          source: sample.features,
        })));
      for (const example of examples) {
        const dOut = entry.head.outputError(example.features, example.label);
        const dHeadInput = entry.head.inputError(example.features, dOut);
        entry.head.train([{ episode: name, features: example.features,
          label: example.label }], {
          hiddenSize: this.options.hiddenSize, epochs: 1,
          learningRate: this.options.lessonLearningRate, seed: 0,
        });
        // Feed the downstream error back into each trusted tensor stage.
        let offset = 0;
        for (const runner of this.runners) {
          const size = runner.model.outputSize;
          runner.model.trainWithOutputError(
            dHeadInput.slice(offset, offset + size),
            this.options.lessonLearningRate, example.source);
          offset += size;
        }
      }
      entry.evaluation = entry.head.evaluate(examples.map((example) => ({
        episode: name, features: example.features, label: example.label,
      })));
    }
    this.groupIterations[this.activeGroup] += 1;
  }

  private lessonHead(name: string): LessonHead {
    const existing = this.heads.get(name);
    if (existing !== undefined) {
      return existing;
    }
    const dataset = buildLessonDataset(this.school, name,
      this.options.lessonTicks);
    const trustedSize = this.runners.reduce((sum, runner) =>
      sum + runner.model.outputSize, 0);
    const head = new MlpClassifier(
      trustedSize + FEATURE_CHANNELS.length + SERVO_CHANNELS,
      this.options.hiddenSize, dataset.labels, {
        datasetVersion: "lesson-samples/1", labelVersion: `lesson/${name}`,
        profileVersion: "flight-school/1", modelVersion: `lesson-head/${name}`,
      }, this.options.seedBase + 31);
    const entry: LessonHead = { dataset, head, evaluation: null };
    this.heads.set(name, entry);
    return entry;
  }

  /** A's trusted answer for a lesson input: the tensor classifiers'
   *  probabilities plus the measured features and a one-hot servo
   *  channel — B predicts that channel's lever stop / hold. */
  private trustedFeatures(features: readonly number[],
                          channel: number): number[] {
    const trusted = this.runners.flatMap((runner) =>
      [...runner.model.predictProbabilities(features)]);
    const channelId = Array.from({ length: SERVO_CHANNELS },
      (_, index) => index === channel ? 1.0 : 0.0);
    return [...trusted, ...features, ...channelId];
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
    return this.progress();
  }

  taskReports(): readonly BootPretrainTaskReport[] {
    return [...this.reports.values()];
  }

  lessonAccuracy(name: string): number | null {
    return this.lessonEvaluation(name)?.accuracy ?? null;
  }

  /** The lesson's accuracy is measured at the SERVO OUTPUT — the
   *  output where its backpropagation error originates. */
  lessonEvaluation(name: string): ClassificationReport | null {
    return this.heads.get(name)?.evaluation ?? null;
  }

  private progress(): BootPretrainProgress {
    const rows: BootPretrainRow[] = [];
    for (let groupIndex = 0; groupIndex < PRETRAIN_GROUPS.length;
         groupIndex++) {
      const group = PRETRAIN_GROUPS[groupIndex];
      const active = groupIndex === this.activeGroup;
      const status: BootRowStatus = this.stopped ? "done"
        : active ? "training" : "idle";
      if (groupIndex === 0) {
        for (const tensorId of ALL_TENSORS) {
          const matching = this.runners.filter((runner) =>
            runner.spec.tensorId === tensorId);
          const maxEpoch = matching.reduce((max, runner) =>
            Math.max(max, runner.epoch), 0);
          const accuracy = matching.length === 0 || maxEpoch === 0 ? null
            : matching.reduce((max, runner) =>
              Math.max(max, runner.validationAccuracy), 0);
          rows.push({
            group: groupIndex, groupLabel: group.label, kind: "tensor",
            label: tensorId, iteration: maxEpoch, target: this.epochs,
            accuracy, status,
          });
        }
      }
      for (const name of group.lessons) {
        rows.push({
          group: groupIndex, groupLabel: group.label, kind: "lesson",
          label: lessonTitle(name),
          iteration: this.groupIterations[groupIndex], target: 1,
          accuracy: this.lessonAccuracy(name), status,
        });
      }
    }
    // The bar is no longer a schedule indicator: it is the mean over all
    // scenario rows of their accuracy at their own backprop output. Rows
    // not yet computed count as 0; 100% requires every row to be 100%.
    const totalAccuracy = totalAccuracyOf(rows);
    const fraction = totalAccuracy;
    const activity: Record<string, number> = {};
    for (const tensorId of ALL_TENSORS) {
      activity[tensorId] = 0.85 * fraction;
    }
    for (const runner of this.runners) {
      const pass = Math.min(1.0, runner.epoch / this.epochs);
      activity[runner.spec.tensorId] = Math.max(activity[runner.spec.tensorId],
        Math.max(0.0, runner.validationAccuracy) * pass);
    }
    return {
      rows, totalAccuracy, fraction, done: this.done,
      activeGroup: this.activeGroup,
      lessonIterations: this.groupIterations.reduce((sum, value) =>
        sum + value, 0), activity,
    };
  }
}
