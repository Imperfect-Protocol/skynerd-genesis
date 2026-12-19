/**
 * STAGE A SUPERVISED PRETRAINING for the boot dialog (plan §5.1 /
 * Appendix B.9 Phase 1): the initial Flight School screen now trains
 * each Astra perception encoder/classifier independently with
 * supervised BACKPROPAGATION on labelled simulator episodes, split by
 * complete episode, and freezes the resulting checkpoints.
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
   *  tensors; overall progress for the deterministic encoders. */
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
  private taskIndex = 0;
  private current: RunningTask | null = null;
  private stopped = false;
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
  }

  get done(): boolean {
    return this.stopped
      || (this.current === null && this.taskIndex >= TASKS.length);
  }

  /** The DONE button: stop early, freezing the models as they stand. */
  finishNow(): void {
    this.stopped = true;
  }

  /** Train for up to `budgetMs` of wall time (always at least one epoch
   *  of work when work remains, so progress is guaranteed). */
  runChunk(budgetMs: number): BootPretrainProgress {
    const deadline = performance.now() + budgetMs;
    let didWork = false;
    while (!this.stopped) {
      if (this.current === null) {
        if (!this.startNextTask()) {
          break;
        }
      }
      if (didWork && performance.now() >= deadline) {
        break;
      }
      this.trainOneEpoch();
      didWork = true;
    }
    if (this.stopped && this.current !== null) {
      this.finalizeCurrent();
    }
    return this.progress();
  }

  private startNextTask(): boolean {
    if (this.taskIndex >= TASKS.length) {
      return false;
    }
    const spec = TASKS[this.taskIndex];
    this.taskIndex += 1;
    const dataset: Dataset = buildDataset({
      task: spec.task,
      episodes: this.options.episodes,
      ticksPerEpisode: this.options.ticksPerEpisode,
      seedBase: this.options.seedBase + this.taskIndex * 1000,
    }, this.options.profile);
    const trainEpisodes = Math.max(1, this.options.episodes - 2);
    const split = splitByEpisode(dataset, trainEpisodes, 1);
    const model = new MlpClassifier(FEATURE_CHANNELS.length,
      this.options.hiddenSize, dataset.labels, {
        datasetVersion: dataset.version,
        labelVersion: dataset.labelVersion,
        profileVersion: dataset.profileVersion,
        modelVersion: `mlp-${spec.task.toLowerCase()}-v1`,
      }, this.options.seedBase + this.taskIndex * 17);
    this.current = {
      spec,
      train: split.train,
      validation: split.validation,
      test: split.test.length > 0 ? split.test : split.validation,
      model,
      epoch: 0,
      validationAccuracy: 0.0,
    };
    return true;
  }

  private trainOneEpoch(): void {
    const task = this.current!;
    task.model.train(task.train, {
      hiddenSize: this.options.hiddenSize,
      epochs: 1,
      learningRate: this.options.learningRate,
      seed: 0,
    });
    task.epoch += 1;
    task.validationAccuracy = task.model.evaluate(task.validation).accuracy;
    if (task.epoch >= this.options.epochs) {
      this.finalizeCurrent();
    }
  }

  private finalizeCurrent(): void {
    const task = this.current!;
    this.current = null;
    task.model.freeze();
    const validation = task.model.evaluate(task.validation);
    const test = task.model.evaluate(task.test);
    this.reports.set(task.spec.task, {
      task: task.spec.task, tensorId: task.spec.tensorId,
      axisId: task.spec.axisId, validation, test,
    });
    this.entries.push({
      task: task.spec.task,
      tensorId: task.spec.tensorId,
      axisId: task.spec.axisId,
      snapshot: task.model.snapshot(),
    });
  }

  /** The frozen Stage A brain to transplant into the Astra stack. */
  graduate(): PretrainedBrain {
    return new PretrainedBrain(this.entries);
  }

  /** Per-task evaluation reports (validation + held-out test). */
  taskReports(): readonly BootPretrainTaskReport[] {
    return [...this.reports.values()];
  }

  private progress(): BootPretrainProgress {
    const rows: BootPretrainRow[] = TASKS.map((spec) => {
      const report = this.reports.get(spec.task);
      if (report !== undefined) {
        return {
          task: spec.label, tensor: spec.tensorId,
          epoch: this.options.epochs, epochs: this.options.epochs,
          accuracy: report.validation.accuracy, status: "done",
        };
      }
      if (this.current !== null && this.current.spec.task === spec.task) {
        return {
          task: spec.label, tensor: spec.tensorId,
          epoch: this.current.epoch, epochs: this.options.epochs,
          accuracy: this.current.validationAccuracy, status: "training",
        };
      }
      return {
        task: spec.label, tensor: spec.tensorId,
        epoch: 0, epochs: this.options.epochs, accuracy: null,
        status: "training",
      };
    });
    let fraction = this.reports.size;
    if (this.current !== null) {
      fraction += this.current.epoch / this.options.epochs;
    }
    fraction = Math.min(1.0, fraction / TASKS.length);
    if (this.stopped && this.reports.size > 0) {
      fraction = 1.0;
    }
    const activity: Record<string, number> = {};
    for (const tensorId of ALL_TENSORS) {
      activity[tensorId] = 0.0;
    }
    for (const spec of TASKS) {
      const report = this.reports.get(spec.task);
      let value = 0.0;
      if (report !== undefined) {
        value = report.validation.accuracy;
      } else if (this.current !== null
                 && this.current.spec.task === spec.task) {
        const progressFraction = this.current.epoch / this.options.epochs;
        value = Math.max(0.0, this.current.validationAccuracy)
          * progressFraction;
      }
      activity[spec.tensorId] = Math.max(activity[spec.tensorId], value);
    }
    for (const tensorId of ALL_TENSORS) {
      if (!TASKS.some((spec) => spec.tensorId === tensorId)) {
        activity[tensorId] = 0.85 * fraction;
      }
    }
    return { rows, fraction, done: this.done, activity };
  }
}
