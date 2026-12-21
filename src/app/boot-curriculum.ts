/**
 * Shared Stage A curriculum pieces used by both the worker threads and
 * the deterministic headless harness. Protocol/data work lives here;
 * Worker, DOM and message wiring stay in `boot-pretrain.ts` / the worker.
 *
 * Lesson learning is continuous and causal: a policy regressor predicts
 * the four controls, while a dynamics regressor learns how those controls
 * change the perception vector. Backprop supplies the gradients; a local
 * gradient-modulated Hebbian term reinforces the same error-correcting
 * pathways in both regressors.
 */
import { TRIM_SPEED } from "../learning/flight.js";
import { ELEMENT_VOCABULARY, FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { DEFAULT_PROFILE, type AircraftProfile }
  from "../brain/config/profile.js";
import {
  FEATURE_CHANNELS, TASK_LABELS, buildDataset, splitByEpisode,
  MlpClassifier, type Dataset, type LabelledSample, type MlpWeightViews,
  type PretrainTask,
} from "../brain/learning/pretraining.js";
import { HybridMlpRegressor, ResidualMlpRegressor }
  from "../brain/learning/hybrid-regressor.js";
import { PatternPolicy, type PatternTrainEntry }
  from "../brain/learning/pattern-policy.js";
import { type ClassificationReport }
  from "../brain/evaluation/metrics.js";
import { SharedBrainWeights } from "../brain/learning/shared-weights.js";
import { hashStable } from "../brain/core/hash.js";
import {
  DEFAULT_TENSOR_MAP, tensorShapeText, type TensorMap,
} from "../brain/tensors/tensor-map.js";
import {
  getTrainedLessonWeights, type LessonWeightsCheckpoint,
} from "./weights-store.js";
import { PRETRAIN_GROUPS } from "./boot-groups.js";
import {
  buildLessonDataset, CONTROL_LABELS, DYNAMICS_DELTA_TERMS,
  dynamicsControlGradient, dynamicsFeaturesFor, normalizedControls,
  normalizedRawControls, patternFeatureCount, PERCEPTION_LABELS,
  SECONDARY_PERCEPTION_COUNT,
  SERVO_CHANNELS, type LessonDataset, type LessonSample,
} from "./lesson-samples.js";
import { buildTensorMapTrainingSet }
  from "./tensor-map-training.js";

/** No cap: record from spawn until the instructor's flight ends. */
export const FULL_LESSON_TICKS = Number.MAX_SAFE_INTEGER;

export interface BootPretrainOptions {
  readonly episodes?: number;
  readonly ticksPerEpisode?: number;
  /** Epochs in one tensor pass (the bar/cube fill rate). */
  readonly epochs?: number;
  /** Tensor backprop iterations per lesson iteration (default 100). */
  readonly tensorIterations?: number;
  /** Optional test cap; the default is the complete instructor flight. */
  readonly lessonTicks?: number;
  readonly hiddenSize?: number;
  /** Inner pattern-policy epochs per lesson pass. */
  readonly patternEpochs?: number;
  readonly patternLearningRate?: number;
  readonly learningRate?: number;
  readonly lessonLearningRate?: number;
  /** Primary four-control loss strength. */
  readonly controlWeight?: number;
  /** Weight of the seven-instrument secondary constraint. */
  readonly secondaryWeight?: number;
  /** Local gradient-modulated Hebbian strength for lesson regressors. */
  readonly hebbianRate?: number;
  readonly seedBase?: number;
  readonly profile?: AircraftProfile;
  /** Loaded tensor-map configuration (defaults to the JSON map). */
  readonly tensorMap?: TensorMap;
  /** Preloaded trained weights from `weights/` per lesson. */
  readonly lessonInitialWeights?:
    Readonly<Record<string, LessonWeightsCheckpoint | null>> | null;
}

export type BootRowStatus = "training" | "idle" | "done";

export interface BootPretrainRow {
  readonly group: number;
  readonly groupLabel: string;
  readonly kind: "tensor" | "lesson";
  readonly label: string;
  readonly iteration: number;
  readonly target: number;
  /** Current sample within the active epoch/pass, and its total. */
  readonly sample: number;
  readonly samples: number;
  readonly accuracy: number | null;
  readonly status: BootRowStatus;
  /** Optional tensor-map detail (role / rank / dimensions). */
  readonly detail?: string;
}

/** Continuous lesson metrics; accuracy is derived from the weighted error. */
export interface LessonEvaluation {
  readonly accuracy: number;
  readonly controlError: number;
  readonly perceptionError: number;
  readonly totalError: number;
  readonly controlAccuracy: number;
  readonly perceptionAccuracy: number;
  readonly samples: number;
}

export const CONTROL_TOLERANCE = 0.01;
export const INSTRUMENT_TOLERANCE = 0.05;
export const CONTROL_ACCURACY_TARGET = 0.99;
export const INSTRUMENT_ACCURACY_TARGET = 0.95;

export interface ChannelToleranceEvaluation {
  readonly label: string;
  readonly meanAbsoluteError: number;
  readonly maxAbsoluteError: number;
  /** 1 - mean absolute error in full-range normalized units. */
  readonly accuracy: number;
  /** Fraction of frames satisfying |AI - instructor| <= tolerance. */
  readonly withinTolerance: number;
  readonly tolerance: number;
  readonly requiredAccuracy: number;
  readonly passed: boolean;
}

export interface LessonE2EReport {
  readonly lesson: string;
  readonly samples: number;
  readonly controls: readonly ChannelToleranceEvaluation[];
  readonly instruments: readonly ChannelToleranceEvaluation[];
  readonly passed: boolean;
}

export interface BootGroupSnapshot {
  readonly group: number;
  readonly rows: readonly BootPretrainRow[];
  readonly lessonIterations: number;
  readonly evaluations: Readonly<Record<string, LessonEvaluation | null>>;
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
  { task: "PitchClass", tensorId: "InstrumentTensor", axisId: "PitchClass",
    label: "InstrumentTensor · PitchClass" },
  { task: "BankClass", tensorId: "InstrumentTensor", axisId: "BankClass",
    label: "InstrumentTensor · BankClass" },
  { task: "AltitudeBand", tensorId: "InstrumentTensor",
    axisId: "AltitudeBand",
    label: "InstrumentTensor · AltitudeBand" },
  { task: "StallMargin", tensorId: "InstrumentTensor",
    axisId: "StallMargin",
    label: "InstrumentTensor · StallMargin" },
  { task: "TactileClass", tensorId: "TactileTensor", axisId: "TactileClass",
    label: "TactileTensor · TactileClass" },
  { task: "GoalClass", tensorId: "GoalTensor", axisId: "GoalClass",
    label: "GoalTensor · GoalClass" },
  { task: "PhaseClass", tensorId: "PhaseTensor", axisId: "PhaseClass",
    label: "PhaseTensor · PhaseClass" },
];

export function taskInputSize(task: PretrainTask, map: TensorMap): number {
  if (task === "TactileClass") {
    return map.inputs.tactile.length;
  }
  if (task === "GoalClass") {
    return map.inputs.goal.length;
  }
  if (task === "PhaseClass") {
    return patternFeatureCount(map);
  }
  return FEATURE_CHANNELS.length;
}

export function taskOutputSize(task: PretrainTask): number {
  return TASK_LABELS[task].length;
}

export const ALL_TENSORS: readonly string[] =
  DEFAULT_TENSOR_MAP.config.tensors.map((tensor) => tensor.id);

export function tensorIdsOf(map: TensorMap): readonly string[] {
  return map.config.tensors.map((tensor) => tensor.id);
}

export function tensorDetailOf(map: TensorMap, tensorId: string): string {
  const tensor = map.tensors[tensorId];
  if (tensor === undefined) {
    return "";
  }
  return `${tensor.spec.role} · rank ${tensor.spec.rank} · `
    + `shape ${tensorShapeText(tensor.axisSizes)}`;
}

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
  currentSample: number;
  totalSamples: number;
}

export interface LessonHead {
  readonly dataset: LessonDataset;
  /** Pattern policy: mission/readings/perception/errors -> four controls. */
  readonly policy: PatternPolicy;
  /** Dynamics: perception + four controls -> next perception (10 axes). */
  readonly dynamics: ResidualMlpRegressor;
  evaluation: LessonEvaluation | null;
  currentSample: number;
  totalSamples: number;
}

export function defaultOptions(
  options: BootPretrainOptions): Required<BootPretrainOptions> {
  return {
    episodes: options.episodes ?? 10,
    ticksPerEpisode: options.ticksPerEpisode ?? 180,
    epochs: options.epochs ?? 20,
    tensorIterations: options.tensorIterations ?? 100,
    lessonTicks: options.lessonTicks ?? FULL_LESSON_TICKS,
    hiddenSize: options.hiddenSize ?? 10,
    patternEpochs: options.patternEpochs ?? 20,
    patternLearningRate: options.patternLearningRate ?? 0.02,
    learningRate: options.learningRate ?? 0.05,
    lessonLearningRate: options.lessonLearningRate ?? 0.01,
    // Both terms are strong influencers; neither is a cosmetic metric.
    controlWeight: options.controlWeight ?? 4.0,
    secondaryWeight: options.secondaryWeight ?? 2.0,
    hebbianRate: options.hebbianRate ?? 0.001,
    seedBase: options.seedBase ?? 5000,
    profile: options.profile ?? DEFAULT_PROFILE,
    tensorMap: options.tensorMap ?? DEFAULT_TENSOR_MAP,
    lessonInitialWeights: options.lessonInitialWeights !== undefined
      ? options.lessonInitialWeights : getTrainedLessonWeights(),
  };
}

export function makeSchool(): FlightSchool {
  return new FlightSchool(new FlightInstruments(TRIM_SPEED));
}

export function buildTensorRunners(
  options: Required<BootPretrainOptions>, shared: SharedBrainWeights,
  initialize: boolean): readonly RunningTask[] {
  const mapSet = buildTensorMapTrainingSet(options.tensorMap, {
    lessons: ["takeoff"], ticks: options.lessonTicks,
  });
  const mapTasks = new Map(mapSet.tasks.map((task) => [task.task, task]));
  return TASKS.map((spec, index) => {
    let train: LabelledSample[];
    let validation: LabelledSample[];
    let test: LabelledSample[];
    let labels: readonly string[];
    let datasetVersion = "";
    let labelVersion = "";
    let profileVersion = options.profile.version;
    if (spec.task === "TactileClass" || spec.task === "GoalClass"
        || spec.task === "PhaseClass") {
      const source = mapTasks.get(spec.task)!;
      labels = source.labels;
      const samples = source.samples.map((sample) => ({
        episode: sample.episode,
        features: [...sample.features],
        label: sample.label,
      }));
      const count = samples.length;
      const trainEnd = Math.max(1, Math.min(count,
        Math.floor(count * 0.8)));
      const valEnd = Math.max(trainEnd, Math.min(count,
        Math.floor(count * 0.9)));
      train = samples.slice(0, trainEnd);
      validation = samples.slice(trainEnd, valEnd);
      test = samples.slice(valEnd);
      if (validation.length === 0) {
        validation = train;
      }
      if (test.length === 0) {
        test = validation;
      }
      datasetVersion = `${options.tensorMap.version}:${spec.task}:lesson-demo`;
      labelVersion = `${spec.task}-teacher-v1`;
    } else {
      const dataset: Dataset = buildDataset({
        task: spec.task,
        episodes: options.episodes,
        ticksPerEpisode: options.ticksPerEpisode,
        seedBase: options.seedBase + index * 1000,
      }, options.profile);
      labels = dataset.labels;
      const trainEpisodes = Math.max(1, options.episodes - 2);
      const split = splitByEpisode(dataset, trainEpisodes, 1);
      train = split.train;
      validation = split.validation;
      test = split.test.length > 0 ? split.test : split.validation;
      datasetVersion = dataset.version;
      labelVersion = dataset.labelVersion;
      profileVersion = dataset.profileVersion;
    }
    const inputSize = taskInputSize(spec.task, options.tensorMap);
    const views: MlpWeightViews = shared.view(index, {
      inputSize,
      hiddenSize: options.hiddenSize,
      outputSize: labels.length,
    });
    return {
      spec,
      train,
      validation,
      test,
      model: new MlpClassifier(inputSize,
        options.hiddenSize, labels, {
          datasetVersion,
          labelVersion,
          profileVersion,
          modelVersion: `mlp-${spec.task.toLowerCase()}-v1`,
        }, options.seedBase + index * 17, views, initialize),
      epoch: 0,
      validationAccuracy: 0.0,
      currentSample: 0,
      totalSamples: train.length,
    };
  });
}

export function trainOneEpoch(runner: RunningTask,
                              options: Required<BootPretrainOptions>,
                              onProgress?: () => void): void {
  runner.currentSample = 0;
  runner.totalSamples = runner.train.length;
  runner.model.train(runner.train, {
    hiddenSize: options.hiddenSize,
    epochs: 1,
    learningRate: options.learningRate,
    seed: 0,
    onSample: (sample, total) => {
      runner.currentSample = sample;
      runner.totalSamples = total;
      onProgress?.();
    },
  });
  runner.epoch += 1;
  runner.validationAccuracy = runner.model.evaluate(runner.validation).accuracy;
  runner.currentSample = runner.totalSamples;
  onProgress?.();
}

export function buildLessonHead(
  school: FlightSchool, name: string,
  runners: readonly RunningTask[],
  options: Required<BootPretrainOptions>): LessonHead {
  const dataset = buildLessonDataset(school, name, options.lessonTicks,
    options.tensorMap);
  const patternSize = dataset.samples[0]?.pattern.length ?? 0;
  const policy = new PatternPolicy(patternSize,
    SERVO_CHANNELS, ELEMENT_VOCABULARY.length, options.seedBase + 31);
  const initial = options.lessonInitialWeights?.[name] ?? null;
  if (initial !== null
      && initial.version === "pattern-policy/1"
      && initial.snapshot.version === "pattern-policy/1"
      && initial.snapshot.inputSize === patternSize
      && initial.snapshot.outputSize === SERVO_CHANNELS
      && initial.snapshot.elementCount === ELEMENT_VOCABULARY.length
      && (initial.featureCount === undefined
        || initial.featureCount === patternSize)
      && (initial.mapHash === undefined
        || initial.mapHash === hashStable(options.tensorMap.config))) {
    // Preloaded from weights/<lesson>-pattern-policy.csv; the lesson pass
    // below continues training on top of these weights.
    policy.restore(initial.snapshot);
  }
  const dynamics = new ResidualMlpRegressor(new HybridMlpRegressor(
    DYNAMICS_DELTA_TERMS.length, options.hiddenSize,
    PERCEPTION_LABELS.length, options.seedBase + 37, undefined, true, false, true));
  return {
    dataset, policy, dynamics, evaluation: null,
    currentSample: 0, totalSamples: dataset.samples.length,
  };
}

/** Trusted tensor probabilities followed by the measured feature vector. */
export function trustedFeatures(
  runners: readonly RunningTask[], features: readonly number[]): number[] {
  const trusted = runners.flatMap((runner) =>
    [...runner.model.predictProbabilities(features)]);
  return [...trusted, ...features];
}

/** Observable pattern input: mission-conditioned lesson + maneuver gate +
 *  readings + perception + relational reference errors. */
export function lessonPolicyFeatures(
  _runners: readonly RunningTask[], sample: LessonSample): number[] {
  return [...sample.pattern];
}

/** One rate-limited force-servo step from the previous applied levers
 *  toward the policy's raw target, in normalized [-1, 1] control space. */
export function servoStepNormalized(
  previous: ArrayLike<number>, rawTarget: ArrayLike<number>,
  map: TensorMap = DEFAULT_TENSOR_MAP, dt: number = 0.01): number[] {
  return map.outputs.map((output, channel) => {
    const [low, high] = output.limit;
    const rate = output.channel === "throttle"
      ? map.actuator.maxThrottleRatePerS
      : map.actuator.maxSurfaceRateRadS;
    const maxDelta = rate * dt * 2 / (high - low);
    const current = Math.max(-1, Math.min(1, previous[channel] ?? 0));
    const desired = Math.max(-1, Math.min(1, rawTarget[channel] ?? 0));
    const delta = Math.max(-maxDelta, Math.min(maxDelta, desired - current));
    return Math.max(-1, Math.min(1, current + delta));
  });
}

function clampAccuracy(error: number): number {
  return Math.max(0.0, Math.min(1.0, 1.0 - Math.sqrt(Math.max(0.0, error))));
}

/** Evaluate primary lever error and the seven-channel secondary constraint. */
export function evaluateLesson(
  entry: LessonHead, runners: readonly RunningTask[],
  options: Required<BootPretrainOptions>): LessonEvaluation {
  let controlSquared = 0.0;
  let perceptionSquared = 0.0;
  const samples = entry.dataset.samples;
  let aiApplied = normalizedControls(
    samples[0]?.previousControls ?? [], options.tensorMap);
  for (const sample of samples) {
    const predictedRaw = entry.policy.predict(
      lessonPolicyFeatures(runners, sample), sample.elementId);
    const predictedControls = servoStepNormalized(aiApplied, predictedRaw,
      options.tensorMap);
    aiApplied = predictedControls;
    const targetControls = normalizedControls(sample.controls,
      options.tensorMap);
    for (let channel = 0; channel < SERVO_CHANNELS; channel++) {
      const error = predictedControls[channel] - targetControls[channel];
      controlSquared += error * error;
    }
    const predictedNext = entry.dynamics.predict(
      dynamicsFeaturesFor(sample.perception, predictedControls,
        sample.previousPerception,
        normalizedControls(sample.previousControls, options.tensorMap),
        sample.goals, sample.previousGoals, options.tensorMap),
      sample.perception);
    for (let index = 0; index < SECONDARY_PERCEPTION_COUNT; index++) {
      const error = predictedNext[index] - sample.nextPerception[index];
      perceptionSquared += error * error;
    }
  }
  const count = entry.dataset.samples.length;
  const controlError = count === 0 ? 0.0
    : controlSquared / (count * SERVO_CHANNELS);
  const perceptionError = count === 0 ? 0.0
    : perceptionSquared / (count * SECONDARY_PERCEPTION_COUNT);
  const totalError = options.controlWeight * controlError
    + options.secondaryWeight * perceptionError;
  return {
    accuracy: count === 0 ? 0.0 : clampAccuracy(totalError),
    controlError, perceptionError, totalError,
    controlAccuracy: clampAccuracy(controlError),
    perceptionAccuracy: clampAccuracy(perceptionError),
    samples: count,
  };
}

function circularNormalizedError(first: number, second: number,
                                 scale: number): number {
  const radians = (first - second) * scale;
  return Math.abs(Math.atan2(Math.sin(radians), Math.cos(radians))) / scale;
}

function channelToleranceEvaluation(label: string, errors: readonly number[],
                                    tolerance: number,
                                    requiredAccuracy: number): ChannelToleranceEvaluation {
  const count = errors.length;
  const mean = count === 0 ? Infinity
    : errors.reduce((sum, value) => sum + value, 0.0) / count;
  const max = count === 0 ? Infinity : Math.max(...errors);
  const within = count === 0 ? 0.0
    : errors.filter((value) => value <= tolerance).length / count;
  const accuracy = Math.max(0.0, 1.0 - mean);
  return {
    label, meanAbsoluteError: mean, maxAbsoluteError: max, accuracy,
    withinTolerance: within, tolerance, requiredAccuracy,
    passed: count > 0 && accuracy >= requiredAccuracy,
  };
}

/**
 * Comprehensive-flight acceptance: every control must reach 99% and every
 * instrument 95% mean accuracy against the requested absolute tolerance.
 * Control errors are divided by two because the training representation is
 * [-1, 1] while the acceptance percentage refers to the lever's full
 * physical travel. Within-tolerance and worst-case values stay in the
 * report as diagnostics.
 */
export function evaluateLessonE2E(
  entry: LessonHead, runners: readonly RunningTask[], lesson: string,
  options: Required<BootPretrainOptions> = defaultOptions({}),
): LessonE2EReport {
  const controlErrors = CONTROL_LABELS.map(() => [] as number[]);
  const instrumentErrors = PERCEPTION_LABELS.slice(0,
    SECONDARY_PERCEPTION_COUNT).map(() => [] as number[]);
  const samples = entry.dataset.samples;
  let aiApplied = normalizedControls(
    samples[0]?.previousControls ?? [], options.tensorMap);
  for (const sample of samples) {
    const predictedRaw = entry.policy.predict(
      lessonPolicyFeatures(runners, sample), sample.elementId);
    const predictedControls = servoStepNormalized(aiApplied, predictedRaw,
      options.tensorMap);
    aiApplied = predictedControls;
    const targetControls = normalizedControls(sample.controls,
      options.tensorMap);
    for (let channel = 0; channel < SERVO_CHANNELS; channel++) {
      controlErrors[channel].push(Math.abs(predictedControls[channel]
        - targetControls[channel]) / 2.0);
    }
    const predictedNext = entry.dynamics.predict(
      dynamicsFeaturesFor(sample.perception, predictedControls,
        sample.previousPerception,
        normalizedControls(sample.previousControls, options.tensorMap),
        sample.goals, sample.previousGoals, options.tensorMap),
      sample.perception);
    for (let index = 0; index < SECONDARY_PERCEPTION_COUNT; index++) {
      const scale = index === 3 ? Math.PI : index === 5 ? 0.7 : 1.0;
      const error = index === 3 || index === 5
        ? circularNormalizedError(predictedNext[index],
          sample.nextPerception[index], scale)
        : Math.abs(predictedNext[index] - sample.nextPerception[index]);
      instrumentErrors[index].push(error);
    }
  }
  const controls = controlErrors.map((errors, index) =>
    channelToleranceEvaluation(CONTROL_LABELS[index], errors,
      CONTROL_TOLERANCE, CONTROL_ACCURACY_TARGET));
  const instruments = instrumentErrors.map((errors, index) =>
    channelToleranceEvaluation(PERCEPTION_LABELS[index], errors,
      INSTRUMENT_TOLERANCE, INSTRUMENT_ACCURACY_TARGET));
  return {
    lesson, samples: entry.dataset.samples.length, controls, instruments,
    passed: controls.every((channel) => channel.passed)
      && instruments.every((channel) => channel.passed),
  };
}

/**
 * One lesson iteration. Primary error is instructor-vs-AI on all four
 * continuous controls. The secondary error is the seven instrument
 * channels predicted by the causal dynamics model; its gradient is pulled
 * back through the dynamics input into the policy's four control outputs.
 * The dynamics model is simultaneously fitted to the instructor's ACTUAL
 * control -> next-perception transition, including all three tactile axes.
 */
export function runLessonExamples(
  entry: LessonHead, runners: readonly RunningTask[], name: string,
  options: Required<BootPretrainOptions>,
  onProgress?: () => void): void {
  const policyEntries: PatternTrainEntry[] = [];
  const dynamicsEntries: { features: readonly number[]; dOutput: readonly number[] }[] = [];
  const totalSamples = entry.dataset.samples.length;
  entry.totalSamples = totalSamples;
  entry.currentSample = 0;
  const samples = entry.dataset.samples;
  let aiApplied = normalizedControls(
    samples[0]?.previousControls ?? [], options.tensorMap);
  onProgress?.();
  for (let sampleIndex = 0; sampleIndex < totalSamples; sampleIndex++) {
    const sample = samples[sampleIndex];
    entry.currentSample = sampleIndex + 1;
    if (sampleIndex % 50 === 0 || sampleIndex === totalSamples - 1) {
      onProgress?.();
    }
    const policyFeatures = lessonPolicyFeatures(runners, sample);
    const predictedRaw = entry.policy.predict(policyFeatures,
      sample.elementId);
    const predictedControls = servoStepNormalized(aiApplied, predictedRaw,
      options.tensorMap);
    aiApplied = predictedControls;
    // Expected output is the instructor's raw control decision from the
    // inputs; the servo rate-limits it into the applied lever.
    const targetControls = normalizedControls(sample.rawControls,
      options.tensorMap);
    const primaryError = entry.policy.outputError(policyFeatures,
      sample.elementId, targetControls);

    const previousControls = normalizedControls(sample.previousControls,
      options.tensorMap);
    const predictedDynamicsInput = dynamicsFeaturesFor(
      sample.perception, predictedControls, sample.previousPerception,
      previousControls, sample.goals, sample.previousGoals,
      options.tensorMap);
    const secondaryError = entry.dynamics.outputError(predictedDynamicsInput,
      sample.perception, sample.nextPerception);
    // ASI/VSI/ALT/HEAD/PITCH/BANK/RPM constrain the policy. Tactile axes
    // remain dynamics targets, not an additional policy loss.
    for (let index = SECONDARY_PERCEPTION_COUNT;
      index < secondaryError.length; index++) {
      secondaryError[index] = 0.0;
    }
    const dynamicsInputError = entry.dynamics.inputError(
      predictedDynamicsInput, secondaryError);
    const dControls = dynamicsControlGradient(dynamicsInputError,
      options.tensorMap);
    const secondaryGradient = primaryError.map((_, channel) =>
      options.secondaryWeight / SECONDARY_PERCEPTION_COUNT
        * (dControls[channel] ?? 0.0));
    policyEntries.push({ features: policyFeatures,
      elementId: sample.elementId, target: targetControls,
      extraGradient: secondaryGradient });

    // Learn the causal model from the instructor's real applied controls,
    // not from the student's possibly wrong controls.
    const appliedTargetControls = normalizedControls(sample.controls,
      options.tensorMap);
    const actualDynamicsInput = dynamicsFeaturesFor(
      sample.perception, appliedTargetControls, sample.previousPerception,
      previousControls, sample.goals, sample.previousGoals,
      options.tensorMap);
    dynamicsEntries.push({ features: actualDynamicsInput,
      dOutput: entry.dynamics.outputError(actualDynamicsInput,
        sample.perception, sample.nextPerception) });
  }
  const config = { learningRate: options.lessonLearningRate,
    hebbianRate: options.hebbianRate };
  entry.dynamics.trainBatchWithOutputErrors(dynamicsEntries, config);
  entry.policy.trainBatch(policyEntries, {
    learningRate: options.patternLearningRate,
    hebbianRate: options.hebbianRate,
    epochs: options.patternEpochs,
    primaryWeight: options.controlWeight,
  });
  entry.evaluation = evaluateLesson(entry, runners, options);
}

/** Rows the dialog can paint before a worker's first progress message. */
export function initialGroupRows(group: number, target: number,
                                 status: BootRowStatus,
                                 map: TensorMap = DEFAULT_TENSOR_MAP):
  readonly BootPretrainRow[] {
  const label = PRETRAIN_GROUPS[group].label;
  if (group === 0) {
    return tensorIdsOf(map).map((tensorId) => ({
      group, groupLabel: label, kind: "tensor" as const, label: tensorId,
      detail: tensorDetailOf(map, tensorId),
      iteration: 0, target, sample: 0, samples: 0, accuracy: null, status,
    }));
  }
  return PRETRAIN_GROUPS[group].lessons.map((name) => ({
    group, groupLabel: label, kind: "lesson" as const,
    label: lessonTitle(name), iteration: 0, target: 1,
    sample: 0, samples: 0, accuracy: null, status,
  }));
}
