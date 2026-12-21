/**
 * Stage A supervised pretraining (gap closure for plan §5.1 / Appendix
 * B.9): a small deterministic MLP classifier trained with backprop on
 * labelled simulator episodes, split by COMPLETE EPISODE, with frozen
 * checkpoints and independent dataset/label/profile/model versioning.
 * Features come only from measured runtime sensor channels — never from
 * simulator truth fields.
 */
import { rngFromSeed } from "../core/seeded-rng.js";
import { hashStable } from "../core/hash.js";
import { Quaternion } from "../../core/quaternion.js";
import { type AircraftProfile } from "../config/profile.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { SimulatorPlant, TRIM_COMMAND }
  from "../adapters/simulator-adapter.js";
import { type EpisodeId, episodeId }
  from "../core/ids.js";
import {
  classificationMetrics, type ClassificationReport,
} from "../evaluation/metrics.js";
import { ELEMENT_VOCABULARY } from "../../learning/school.js";

export const FEATURE_CHANNELS = [
  "pitch", "bank", "roll_rate", "pitch_rate", "yaw_rate", "airspeed",
  "vertical_speed", "altitude",
] as const;

export interface LabelledSample {
  readonly episode: string;
  readonly features: readonly number[];
  readonly label: number;
}

export type PretrainTask =
  | "PitchClass"
  | "BankClass"
  | "AltitudeBand"
  | "StallMargin"
  | "TactileClass"
  | "GoalClass"
  | "PhaseClass";

export interface DatasetConfig {
  readonly task: PretrainTask;
  readonly episodes: number;
  readonly ticksPerEpisode: number;
  readonly seedBase: number;
}

export interface Dataset {
  readonly version: string;
  readonly labelVersion: string;
  readonly profileVersion: string;
  readonly task: string;
  readonly labels: readonly string[];
  readonly samples: readonly LabelledSample[];
}

function nearestCentre(value: number, centres: readonly number[]): number {
  let best = 0;
  let bestDistance = Infinity;
  for (let i = 0; i < centres.length; i++) {
    const distance = Math.abs(value - centres[i]);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return best;
}

const FEATURE_SCALES: Record<string, number> = {
  pitch: 0.35, bank: 0.7, roll_rate: 2.0, pitch_rate: 1.0, yaw_rate: 1.0,
  airspeed: 40.0, vertical_speed: 8.0, altitude: 2000.0,
};

/** Inference features for a frame — measured runtime channels ONLY
 *  (never AoA truth, never force channels that are not sensed). */
export function featuresFromFrame(frame: SensorFrame): number[] {
  return FEATURE_CHANNELS.map((name) => frame.isValid(name)
    ? frame.value(name) / FEATURE_SCALES[name] : 0.0);
}

const TACTILE_DIRECTIONS = [
  "pull", "push", "roll-left", "roll-right", "yaw-left", "yaw-right",
] as const;
const TACTILE_INTENSITIES = ["light", "moderate", "strong"] as const;
const GOAL_VERTICALS = ["level", "climb", "descend"] as const;
const GOAL_BANKS = [
  "none", "left-light", "left-moderate", "left-steep",
  "right-light", "right-moderate", "right-steep",
] as const;
const PHASE_BANDS = ["early", "mid", "late"] as const;

export const TASK_LABELS: Readonly<Record<PretrainTask, readonly string[]>> = {
  PitchClass: ["strong nose-down", "nose-down", "slight down", "level",
    "slight up", "nose-up", "strong nose-up"],
  BankClass: ["steep left", "moderate left", "shallow left", "wings level",
    "shallow right", "moderate right", "steep right"],
  AltitudeBand: ["under 500 ft", "500-1000 ft", "1000-2000 ft",
    "2000-3000 ft", "3000-4000 ft", "4000-5000 ft", "5000-6000 ft",
    "above 6000 ft"],
  StallMargin: ["comfortable", "reducing", "caution", "warning", "critical",
    "stalled"],
  // 1 neutral + 6 directions × 3 intensity bands = 19 classes.
  TactileClass: [
    "neutral",
    ...TACTILE_DIRECTIONS.flatMap((direction) =>
      TACTILE_INTENSITIES.map((intensity) => `${direction}-${intensity}`)),
  ],
  // 3 vertical regimes × 7 bank regimes = 21 classes.
  GoalClass: GOAL_VERTICALS.flatMap((vertical) =>
    GOAL_BANKS.map((bank) => bank === "none"
      ? vertical : `${vertical}-${bank}`)),
  // 21 elements × 3 phase-progress bands = 63 classes.
  PhaseClass: ELEMENT_VOCABULARY.flatMap((element) =>
    PHASE_BANDS.map((band) => `${element}-${band}`)),
};

export const PHASE_BAND_TICKS = {
  early: 10,   // < 0.1 s at 10 ms
  mid: 100,    // < 1.0 s at 10 ms
} as const;

function taskLabel(task: PretrainTask, frame: SensorFrame,
                   profile: AircraftProfile): number {
  switch (task) {
    case "PitchClass":
      return nearestCentre(frame.value("pitch"), profile.pitchCentresRad);
    case "BankClass":
      return nearestCentre(frame.value("bank"), profile.bankCentresRad);
    case "AltitudeBand": {
      const feet = frame.value("altitude") * 3.28084;
      const edges = profile.altitudeBandEdgesFt;
      let band = 0;
      while (band < edges.length && feet >= edges[band]) {
        band += 1;
      }
      return band;
    }
    case "StallMargin":
      // Simulator AoA truth is a LABEL ORACLE ONLY — never a feature.
      return nearestCentre(frame.truth?.alphaRad ?? 0.0,
        profile.stallMarginAoaCentresRad);
    case "TactileClass":
    case "GoalClass":
    case "PhaseClass":
      return 0;   // these tasks use lesson-demonstration datasets
  }
}

/** Build a labelled dataset from complete deterministic episodes. */
export function buildDataset(config: DatasetConfig,
                            profile: AircraftProfile): Dataset {
  const labels = TASK_LABELS[config.task];
  const samples: LabelledSample[] = [];
  for (let episode = 0; episode < config.episodes; episode++) {
    const id = `dataset-ep-${episode}`;
    const plant = SimulatorPlantSafe(episodeId(id),
      config.seedBase + episode, episode);
    for (let tick = 0; tick < config.ticksPerEpisode; tick++) {
      const command = Float64Array.from(TRIM_COMMAND);
      // Excite attitude across the class range deterministically.
      const phase = episode * 0.7;
      command[0] = 0.22 * Math.sin(tick * 0.02 + phase)
        + 0.12 * Math.sin(tick * 0.009 + phase * 2.0);
      command[1] = 0.02485 + 0.16 * Math.sin(tick * 0.013 + phase)
        + 0.08 * Math.cos(tick * 0.031 + phase * 0.5);
      command[3] = 0.55 + 0.35 * Math.sin(tick * 0.01 + phase);
      const frame = plant.step(command).frame;
      samples.push({
        episode: id,
        features: featuresFromFrame(frame),
        label: taskLabel(config.task, frame, profile),
      });
    }
  }
  const version = hashStable({
    task: config.task, episodes: config.episodes,
    ticks: config.ticksPerEpisode, seedBase: config.seedBase,
    profile: profile.version,
  });
  return {
    version,
    labelVersion: `${config.task}-teacher-v1`,
    profileVersion: profile.version,
    task: config.task,
    labels,
    samples,
  };
}



function SimulatorPlantSafe(id: EpisodeId, seed: number, episode: number) {
  // Episode 0 starts level; later episodes start with deterministic
  // attitude perturbation so the dataset covers the class range.
  const plant = new SimulatorPlant({ episodeId: id, seed, perturb: true });
  if (episode > 0) {
    const body = plant.aircraft.body;
    const roll = ((episode % 5) - 2) * 0.18;
    const pitch = (((episode * 3) % 5) - 2) * 0.06;
    body.attitude = Quaternion.fromEuler(0, pitch, roll);
  }
  return plant;
}

/** Split samples by complete episode (never frame-level shuffling). */
export function splitByEpisode(dataset: Dataset,
                               trainEpisodes: number,
                               valEpisodes: number):
  { train: LabelledSample[]; validation: LabelledSample[];
    test: LabelledSample[] } {
  const episodes = [...new Set(dataset.samples.map((s) => s.episode))];
  const trainSet = new Set(episodes.slice(0, trainEpisodes));
  const valSet = new Set(episodes.slice(trainEpisodes,
    trainEpisodes + valEpisodes));
  return {
    train: dataset.samples.filter((s) => trainSet.has(s.episode)),
    validation: dataset.samples.filter((s) => valSet.has(s.episode)),
    test: dataset.samples.filter((s) =>
      !trainSet.has(s.episode) && !valSet.has(s.episode)),
  };
}

/** Raw matrix storage. When all four views point into one
 *  SharedArrayBuffer, several workers train the SAME weights with no
 *  locks and no Atomics — the deliberate data race of the boot threads. */
export interface MlpWeightViews {
  readonly w1: Float64Array;
  readonly b1: Float64Array;
  readonly w2: Float64Array;
  readonly b2: Float64Array;
}

export interface MlpSnapshot {
  readonly version: string;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly labels: readonly string[];
  readonly w1: number[][];
  readonly b1: number[];
  readonly w2: number[][];
  readonly b2: number[];
  readonly metadata: {
    readonly datasetVersion: string;
    readonly labelVersion: string;
    readonly profileVersion: string;
    readonly modelVersion: string;
  };
}

export interface TrainConfig {
  readonly hiddenSize: number;
  readonly epochs: number;
  readonly learningRate: number;
  readonly seed: number;
  readonly modelVersion?: string;
  /** Optional throttled progress callback (1-based sample within an epoch). */
  readonly onSample?: (sample: number, total: number) => void;
}

export class MlpClassifier {
  private readonly w1: Float64Array;
  private readonly b1: Float64Array;
  private readonly w2: Float64Array;
  private readonly b2: Float64Array;
  private frozen = false;
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
  readonly labels: readonly string[];
  readonly metadata: MlpSnapshot["metadata"];

  /** `views` may be backed by a SharedArrayBuffer; pass `initialize=false`
   *  in every worker after the host has seeded the one shared buffer. */
  constructor(inputSize: number, hiddenSize: number, labels: readonly string[],
              metadata: MlpSnapshot["metadata"], seed: number = 1,
              views?: MlpWeightViews, initialize: boolean = true) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = labels.length;
    this.labels = labels;
    this.metadata = metadata;
    this.w1 = views?.w1 ?? new Float64Array(hiddenSize * inputSize);
    this.b1 = views?.b1 ?? new Float64Array(hiddenSize);
    this.w2 = views?.w2 ?? new Float64Array(labels.length * hiddenSize);
    this.b2 = views?.b2 ?? new Float64Array(labels.length);
    if (!initialize) {
      return;
    }
    const rng = rngFromSeed(seed);
    const scale = (size: number): number => Math.sqrt(2.0 / size);
    for (let h = 0; h < hiddenSize; h++) {
      for (let i = 0; i < inputSize; i++) {
        this.w1[h * inputSize + i] = (rng.uniform() * 2 - 1)
          * scale(inputSize);
      }
      this.b1[h] = 0.0;
    }
    for (let c = 0; c < labels.length; c++) {
      for (let h = 0; h < hiddenSize; h++) {
        this.w2[c * hiddenSize + h] = (rng.uniform() * 2 - 1)
          * scale(hiddenSize);
      }
      this.b2[c] = 0.0;
    }
  }

  /** Forward pass; returns softmax probabilities. */
  predictProbabilities(features: readonly number[]): number[] {
    const hidden = this.hiddenActivations(features);
    const logits = new Array<number>(this.outputSize);
    for (let c = 0; c < this.outputSize; c++) {
      let sum = this.b2[c];
      for (let h = 0; h < this.hiddenSize; h++) {
        sum += this.w2[c * this.hiddenSize + h] * hidden[h];
      }
      logits[c] = sum;
    }
    const max = Math.max(...logits);
    const exps = logits.map((value) => Math.exp(value - max));
    const total = exps.reduce((sum, value) => sum + value, 0);
    return exps.map((value) => value / total);
  }

  predict(features: readonly number[]): number {
    const probs = this.predictProbabilities(features);
    return probs.indexOf(Math.max(...probs));
  }

  private hiddenActivations(features: readonly number[]): number[] {
    const hidden = new Array<number>(this.hiddenSize);
    for (let h = 0; h < this.hiddenSize; h++) {
      let sum = this.b1[h];
      for (let i = 0; i < this.inputSize; i++) {
        sum += this.w1[h * this.inputSize + i] * features[i];
      }
      hidden[h] = Math.tanh(sum);
    }
    return hidden;
  }

  train(samples: readonly LabelledSample[], config: TrainConfig): void {
    if (this.frozen) {
      throw new Error("pretraining: classifier is frozen");
    }
    for (let epoch = 0; epoch < config.epochs; epoch++) {
      for (let sampleIndex = 0; sampleIndex < samples.length; sampleIndex++) {
        const sample = samples[sampleIndex];
        if (config.onSample !== undefined
            && (sampleIndex % 50 === 0
              || sampleIndex === samples.length - 1)) {
          config.onSample(sampleIndex + 1, samples.length);
        }
        const hidden = this.hiddenActivations(sample.features);
        const logits = new Array<number>(this.outputSize);
        for (let c = 0; c < this.outputSize; c++) {
          let sum = this.b2[c];
          for (let h = 0; h < this.hiddenSize; h++) {
            sum += this.w2[c * this.hiddenSize + h] * hidden[h];
          }
          logits[c] = sum;
        }
        const max = Math.max(...logits);
        const exps = logits.map((value) => Math.exp(value - max));
        const total = exps.reduce((sum, value) => sum + value, 0);
        const probs = exps.map((value) => value / total);
        const dLogits = probs.map((prob, c) =>
          prob - (c === sample.label ? 1 : 0));
        const dHidden = new Array<number>(this.hiddenSize).fill(0);
        for (let c = 0; c < this.outputSize; c++) {
          for (let h = 0; h < this.hiddenSize; h++) {
            dHidden[h] += dLogits[c] * this.w2[c * this.hiddenSize + h];
            this.w2[c * this.hiddenSize + h] -= config.learningRate
              * dLogits[c] * hidden[h];
          }
          this.b2[c] -= config.learningRate * dLogits[c];
        }
        for (let h = 0; h < this.hiddenSize; h++) {
          const dPre = dHidden[h] * (1.0 - hidden[h] * hidden[h]);
          for (let i = 0; i < this.inputSize; i++) {
            this.w1[h * this.inputSize + i] -= config.learningRate
              * dPre * sample.features[i];
          }
          this.b1[h] -= config.learningRate * dPre;
        }
      }
    }
  }

  /** dL/dlogits for a labelled sample — the error `train` backprops.
   *  A trusted upstream stage can turn a known downstream outcome into
   *  this gradient signal for its own weights. */
  outputError(features: readonly number[], label: number): number[] {
    const probs = this.predictProbabilities(features);
    return probs.map((prob, classIndex) =>
      prob - (classIndex === label ? 1 : 0));
  }

  /** Propagate an output error back to this module's inputs — the
   *  trusted intermediate target for the preceding stage. */
  inputError(features: readonly number[],
             dLogits: readonly number[]): number[] {
    const hidden = this.hiddenActivations(features);
    const dInput = new Array<number>(this.inputSize).fill(0.0);
    for (let h = 0; h < this.hiddenSize; h++) {
      let dHidden = 0.0;
      for (let c = 0; c < this.outputSize; c++) {
        dHidden += dLogits[c] * this.w2[c * this.hiddenSize + h];
      }
      dHidden *= 1.0 - hidden[h] * hidden[h];
      for (let i = 0; i < this.inputSize; i++) {
        dInput[i] += dHidden * this.w1[h * this.inputSize + i];
      }
    }
    return dInput;
  }

  /** Backprop from a downstream-supplied output error: this module keeps
   *  its own local error AND receives the error arriving from after it
   *  ("feed error both ways" in the boot curriculum). */
  trainWithOutputError(dLogits: readonly number[], learningRate: number,
                       features: readonly number[]): void {
    if (this.frozen) {
      throw new Error("pretraining: classifier is frozen");
    }
    const hidden = this.hiddenActivations(features);
    const dHidden = new Array<number>(this.hiddenSize).fill(0.0);
    for (let c = 0; c < this.outputSize; c++) {
      for (let h = 0; h < this.hiddenSize; h++) {
        dHidden[h] += dLogits[c] * this.w2[c * this.hiddenSize + h];
        this.w2[c * this.hiddenSize + h] -= learningRate
          * dLogits[c] * hidden[h];
      }
      this.b2[c] -= learningRate * dLogits[c];
    }
    for (let h = 0; h < this.hiddenSize; h++) {
      const dPre = dHidden[h] * (1.0 - hidden[h] * hidden[h]);
      for (let i = 0; i < this.inputSize; i++) {
        this.w1[h * this.inputSize + i] -= learningRate * dPre * features[i];
      }
      this.b1[h] -= learningRate * dPre;
    }
  }

  evaluate(samples: readonly LabelledSample[]): ClassificationReport {
    const truth = samples.map((sample) => sample.label);
    const predicted: number[] = [];
    const confidence: number[] = [];
    for (const sample of samples) {
      const probs = this.predictProbabilities(sample.features);
      const best = probs.indexOf(Math.max(...probs));
      predicted.push(best);
      confidence.push(probs[best]);
    }
    return classificationMetrics(this.labels, truth, predicted, confidence);
  }

  /** Freeze the checkpoint (no further training). */
  freeze(): void {
    this.frozen = true;
  }

  get isFrozen(): boolean {
    return this.frozen;
  }

  snapshot(): MlpSnapshot {
    const rows = (flat: Float64Array, width: number, height: number): number[][] =>
      Array.from({ length: height }, (_, index) =>
        Array.from(flat.subarray(index * width, (index + 1) * width)));
    return {
      version: this.metadata.modelVersion,
      inputSize: this.inputSize,
      hiddenSize: this.hiddenSize,
      outputSize: this.outputSize,
      labels: [...this.labels],
      w1: rows(this.w1, this.inputSize, this.hiddenSize),
      b1: Array.from(this.b1),
      w2: rows(this.w2, this.hiddenSize, this.outputSize),
      b2: Array.from(this.b2),
      metadata: { ...this.metadata },
    };
  }

  static restore(snapshot: MlpSnapshot): MlpClassifier {
    const model = new MlpClassifier(snapshot.inputSize,
      snapshot.hiddenSize, snapshot.labels, snapshot.metadata, 1,
      undefined, false);
    snapshot.w1.forEach((row, h) => row.forEach((value, i) => {
      model.w1[h * snapshot.inputSize + i] = value;
    }));
    snapshot.b1.forEach((value, h) => { model.b1[h] = value; });
    snapshot.w2.forEach((row, c) => row.forEach((value, h) => {
      model.w2[c * snapshot.hiddenSize + h] = value;
    }));
    snapshot.b2.forEach((value, c) => { model.b2[c] = value; });
    model.freeze();
    return model;
  }
}

export function trainAndFreeze(dataset: Dataset,
                              split: { train: readonly LabelledSample[];
                                       validation: readonly LabelledSample[];
                                       test: readonly LabelledSample[] },
                              config: TrainConfig):
  { model: MlpClassifier; validation: ClassificationReport;
    test: ClassificationReport } {
  const modelVersion = config.modelVersion
    ?? `mlp-${dataset.task.toLowerCase()}-v1`;
  const model = new MlpClassifier(FEATURE_CHANNELS.length,
    config.hiddenSize, dataset.labels, {
      datasetVersion: dataset.version,
      labelVersion: dataset.labelVersion,
      profileVersion: dataset.profileVersion,
      modelVersion,
    }, config.seed);
  model.train(split.train, config);
  model.freeze();
  return {
    model,
    validation: model.evaluate(split.validation),
    test: model.evaluate(split.test),
  };
}

export function classifierMetadata(dataset: Dataset,
                                   config: TrainConfig): MlpSnapshot["metadata"] {
  return {
    datasetVersion: dataset.version,
    labelVersion: dataset.labelVersion,
    profileVersion: dataset.profileVersion,
    modelVersion: config.modelVersion
      ?? `mlp-${dataset.task.toLowerCase()}-v1`,
  };
}
