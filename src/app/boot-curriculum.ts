/**
 * Shared Stage A curriculum pieces used by both the worker threads and
 * the deterministic headless harness. Protocol/data work lives here;
 * Worker, DOM and message wiring stay in `boot-pretrain.ts` / the worker.
 */
import { TRIM_SPEED } from "../learning/flight.js";
import { FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { DEFAULT_PROFILE, type AircraftProfile }
  from "../brain/config/profile.js";
import {
  FEATURE_CHANNELS, buildDataset, splitByEpisode, MlpClassifier,
  type Dataset, type LabelledSample, type MlpWeightViews,
  type PretrainTask,
} from "../brain/learning/pretraining.js";
import { type ClassificationReport }
  from "../brain/evaluation/metrics.js";
import { SharedBrainWeights } from "../brain/learning/shared-weights.js";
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

export interface BootGroupSnapshot {
  readonly group: number;
  readonly rows: readonly BootPretrainRow[];
  readonly lessonIterations: number;
  readonly evaluations: Readonly<Record<string, ClassificationReport | null>>;
}

export interface BootPretrainTaskReport {
  readonly task: PretrainTask;
  readonly tensorId: string;
  readonly axisId: string;
  readonly validation: ClassificationReport;
  readonly test: ClassificationReport;
}

/** One vote per scenario row; uncomputed values count as zero. */
export function totalAccuracyOf(
  rows: readonly Pick<BootPretrainRow, "accuracy">[]): number {
  if (rows.length === 0) {
    return 0.0;
  }
  const sum = rows.reduce((total, row) => total + (row.accuracy ?? 0.0), 0.0);
  return Math.min(1.0, Math.max(0.0, sum / rows.length));
}

export interface TaskSpec {
  readonly task: PretrainTask;
  readonly tensorId: string;
  readonly axisId: string;
  readonly label: string;
}

export const TASKS: readonly TaskSpec[] = [
  { task: "PitchClass", tensorId: "FlightTensor", axisId: "PitchClass",
    label: "FlightTensor · PitchClass" },
  { task: "BankClass", tensorId: "FlightTensor", axisId: "BankClass",
    label: "FlightTensor · BankClass" },
  { task: "AltitudeBand", tensorId: "LocationTensor", axisId: "AltitudeBand",
    label: "LocationTensor · AltitudeBand" },
  { task: "StallMargin", tensorId: "EnergyTensor", axisId: "StallMargin",
    label: "EnergyTensor · StallMargin" },
];

export const ALL_TENSORS = [
  "MissionTensor", "IntuitionTensor", "LocationTensor", "FlightTensor",
  "EnergyTensor", "ControlsTensor", "ManeuverTensor", "ServoTensor",
  "ActuatorFeedbackTensor", "ErrorTensor",
] as const;

export function lessonTitle(name: string): string {
  const spaced = name.replace(/_/g, " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

export interface RunningTask {
  readonly spec: TaskSpec;
  readonly train: readonly LabelledSample[];
  readonly validation: readonly LabelledSample[];
  readonly test: readonly LabelledSample[];
  readonly model: MlpClassifier;
  epoch: number;
  validationAccuracy: number;
}

export interface LessonHead {
  readonly dataset: LessonDataset;
  readonly head: MlpClassifier;
  evaluation: ClassificationReport | null;
}

export function defaultOptions(
  options: BootPretrainOptions): Required<BootPretrainOptions> {
  return {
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
}

export function makeSchool(): FlightSchool {
  return new FlightSchool(new FlightInstruments(TRIM_SPEED));
}

export function buildTensorRunners(
  options: Required<BootPretrainOptions>, shared: SharedBrainWeights,
  initialize: boolean): readonly RunningTask[] {
  return TASKS.map((spec, index) => {
    const dataset: Dataset = buildDataset({
      task: spec.task,
      episodes: options.episodes,
      ticksPerEpisode: options.ticksPerEpisode,
      seedBase: options.seedBase + index * 1000,
    }, options.profile);
    const trainEpisodes = Math.max(1, options.episodes - 2);
    const split = splitByEpisode(dataset, trainEpisodes, 1);
    const views: MlpWeightViews = shared.view(index, {
      inputSize: FEATURE_CHANNELS.length,
      hiddenSize: options.hiddenSize,
      outputSize: dataset.labels.length,
    });
    return {
      spec,
      train: split.train,
      validation: split.validation,
      test: split.test.length > 0 ? split.test : split.validation,
      model: new MlpClassifier(FEATURE_CHANNELS.length,
        options.hiddenSize, dataset.labels, {
          datasetVersion: dataset.version,
          labelVersion: dataset.labelVersion,
          profileVersion: dataset.profileVersion,
          modelVersion: `mlp-${spec.task.toLowerCase()}-v1`,
        }, options.seedBase + index * 17, views, initialize),
      epoch: 0,
      validationAccuracy: 0.0,
    };
  });
}

export function trainOneEpoch(runner: RunningTask,
                              options: Required<BootPretrainOptions>): void {
  runner.model.train(runner.train, {
    hiddenSize: options.hiddenSize,
    epochs: 1,
    learningRate: options.learningRate,
    seed: 0,
  });
  runner.epoch += 1;
  runner.validationAccuracy = runner.model.evaluate(runner.validation).accuracy;
}

export function buildLessonHead(
  school: FlightSchool, name: string,
  runners: readonly RunningTask[],
  options: Required<BootPretrainOptions>): LessonHead {
  const dataset = buildLessonDataset(school, name, options.lessonTicks);
  const trustedSize = runners.reduce((sum, runner) =>
    sum + runner.model.outputSize, 0);
  const head = new MlpClassifier(
    trustedSize + FEATURE_CHANNELS.length + SERVO_CHANNELS,
    options.hiddenSize, dataset.labels, {
      datasetVersion: "lesson-samples/1", labelVersion: `lesson/${name}`,
      profileVersion: "flight-school/1", modelVersion: `lesson-head/${name}`,
    }, options.seedBase + 31);
  return { dataset, head, evaluation: null };
}

/** A's trusted answer for a lesson input: tensor probabilities, measured
 *  features and a one-hot servo channel selector. */
export function trustedFeatures(
  runners: readonly RunningTask[], features: readonly number[],
  channel: number): number[] {
  const trusted = runners.flatMap((runner) =>
    [...runner.model.predictProbabilities(features)]);
  const channelId = Array.from({ length: SERVO_CHANNELS },
    (_, index) => index === channel ? 1.0 : 0.0);
  return [...trusted, ...features, ...channelId];
}

/** One lesson iteration: servo error originates at the head output and
 *  is fed back into the head AND the shared tensor weights. */
export function runLessonExamples(
  entry: LessonHead, runners: readonly RunningTask[], name: string,
  options: Required<BootPretrainOptions>): void {
  const examples = entry.dataset.samples.flatMap((sample) =>
    Array.from({ length: SERVO_CHANNELS }, (_, channel) => ({
      features: trustedFeatures(runners, sample.features, channel),
      label: servoLabelOf(sample.actions[channel] ?? -1),
      source: sample.features,
    })));
  for (const example of examples) {
    const dOut = entry.head.outputError(example.features, example.label);
    const dHeadInput = entry.head.inputError(example.features, dOut);
    entry.head.train([{ episode: name, features: example.features,
      label: example.label }], {
      hiddenSize: options.hiddenSize, epochs: 1,
      learningRate: options.lessonLearningRate, seed: 0,
    });
    let offset = 0;
    for (const runner of runners) {
      const size = runner.model.outputSize;
      runner.model.trainWithOutputError(
        dHeadInput.slice(offset, offset + size),
        options.lessonLearningRate, example.source);
      offset += size;
    }
  }
  entry.evaluation = entry.head.evaluate(examples.map((example) => ({
    episode: name, features: example.features, label: example.label,
  })));
}

/** Rows the dialog can paint before a worker's first progress message. */
export function initialGroupRows(group: number, target: number,
                                 status: BootRowStatus): readonly BootPretrainRow[] {
  const label = PRETRAIN_GROUPS[group].label;
  if (group === 0) {
    return ALL_TENSORS.map((tensorId) => ({
      group, groupLabel: label, kind: "tensor" as const, label: tensorId,
      iteration: 0, target, accuracy: null, status,
    }));
  }
  return PRETRAIN_GROUPS[group].lessons.map((name) => ({
    group, groupLabel: label, kind: "lesson" as const,
    label: lessonTitle(name), iteration: 0, target: 1,
    accuracy: null, status,
  }));
}
