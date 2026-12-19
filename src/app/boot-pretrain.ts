/**
 * STAGE A SUPERVISED PRETRAINING for the boot dialog (plan §5.1 /
 * Appendix B.9 Phase 1): the initial Flight School screen trains each
 * Astra perception encoder/classifier independently with supervised
 * BACKPROPAGATION on labelled simulator episodes, split by complete
 * episode.
 *
 * The classroom is ENDLESS, exactly like the legacy one: the four
 * classifiers train round-robin until the person presses DONE; only
 * then are their checkpoints frozen into the `PretrainedBrain`
 * transplanted into the live Astra stack.
 *
 * Stage B — reward-modulated Hebbian/STDP online learning — stays
 * separate: it runs during flight (shadow / experiment modes) and never
 * updates these frozen pretrained perception models.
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
import {
  type ClassificationReport,
} from "../brain/evaluation/metrics.js";
import {
  PretrainedBrain, type PretrainedModelEntry,
} from "../brain/learning/pretrained-brain.js";

export interface BootPretrainOptions {
  readonly episodes?: number;
  readonly ticksPerEpisode?: number;
  /** Epochs in one pass through all four classifiers — the fill rate
   *  of the bar and the cubes. Training itself never stops on its own. */
  readonly epochs?: number;
  readonly hiddenSize?: number;
  readonly learningRate?: number;
  readonly seedBase?: number;
  readonly profile?: AircraftProfile;
}

export interface BootPretrainRow {
  readonly task: string;
  readonly tensor: string;
  readonly epoch: number;
  readonly epochs: number;
  readonly accuracy: number | null;
  readonly status: "training" | "done";
}

export interface BootPretrainProgress {
  readonly rows: readonly BootPretrainRow[];
  readonly fraction: number;
  readonly done: boolean;
  /** Per-tensor cube fill (0..1): validation accuracy for pretrained
   *  tensors; overall classroom progress for the deterministic ones. */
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

export class BootPretrainer {
  /** The lesson curriculum the live classroom will fly (same school). */
  readonly school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  readonly names: readonly string[];
  readonly epochs: number;
  private readonly options: Required<BootPretrainOptions>;
  private readonly runners: readonly RunningTask[];
  private stopped = false;
  private finalized = false;
  private readonly entries: PretrainedModelEntry[] = [];
  private readonly reports = new Map<string, BootPretrainTaskReport>();

  constructor(options: BootPretrainOptions = {}) {
    this.options = {
      episodes: options.episodes ?? 10,
      ticksPerEpisode: options.ticksPerEpisode ?? 180,
      epochs: options.epochs ?? 20,
      hiddenSize: options.hiddenSize ?? 10,
      learningRate: options.learningRate ?? 0.05,
      seedBase: options.seedBase ?? 5000,
      profile: options.profile ?? DEFAULT_PROFILE,
    };
    this.names = [...this.school.lessons.keys()];
    this.epochs = this.options.epochs;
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

  /** The classroom is endless: only the person's DONE press ends it. */
  get done(): boolean {
    return this.stopped;
  }

  /** THE DONE BUTTON: stop backpropagation and freeze the checkpoints
   *  exactly as they stand. */
  finishNow(): void {
    if (this.stopped) {
      return;
    }
    this.stopped = true;
    this.finalizeAll();
  }

  /** Train for up to `budgetMs` of wall time, round-robin across the four
   *  classifiers. Always at least one epoch of work while not stopped,
   *  so the browser keeps painting and the cubes keep filling. */
  runChunk(budgetMs: number): BootPretrainProgress {
    const deadline = performance.now() + budgetMs;
    let didWork = false;
    while (!this.stopped) {
      for (const runner of this.runners) {
        if (didWork && performance.now() >= deadline) {
          return this.progress();
        }
        this.trainOneEpoch(runner);
        didWork = true;
      }
    }
    return this.progress();
  }

  /** Deterministic epoch stepping (scripted runs / tests): `count`
   *  backprop epochs, round-robin across the four classifiers. */
  runEpochs(count: number): void {
    for (let index = 0; index < count && !this.stopped; index++) {
      this.trainOneEpoch(this.runners[index % this.runners.length]);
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

  /** Freeze every classifier and record its evaluation once, at DONE. */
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

  /** The frozen Stage A brain to transplant into the Astra stack. */
  graduate(): PretrainedBrain {
    this.finalizeAll();
    return new PretrainedBrain(this.entries);
  }

  /** Read-only progress snapshot (no training). */
  snapshot(): BootPretrainProgress {
    return this.progress();
  }

  /** Per-task evaluation reports (validation + held-out test). */
  taskReports(): readonly BootPretrainTaskReport[] {
    return [...this.reports.values()];
  }

  private progress(): BootPretrainProgress {
    const rows: BootPretrainRow[] = this.runners.map((runner) => ({
      task: runner.spec.label, tensor: runner.spec.tensorId,
      epoch: runner.epoch, epochs: this.epochs,
      accuracy: runner.epoch > 0 ? runner.validationAccuracy : null,
      status: this.stopped ? "done" : "training",
    }));
    const totalEpochs = this.runners.reduce((sum, runner) =>
      sum + Math.min(runner.epoch, this.epochs), 0);
    let fraction = Math.min(1.0, totalEpochs / this.runners.length);
    if (this.stopped) {
      fraction = 1.0;
    }
    const activity: Record<string, number> = {};
    for (const tensorId of ALL_TENSORS) {
      activity[tensorId] = 0.85 * fraction;
    }
    for (const runner of this.runners) {
      const pass = Math.min(1.0, runner.epoch / this.epochs);
      activity[runner.spec.tensorId] = Math.max(
        activity[runner.spec.tensorId],
        Math.max(0.0, runner.validationAccuracy) * pass);
    }
    return { rows, fraction, done: this.done, activity };
  }
}
