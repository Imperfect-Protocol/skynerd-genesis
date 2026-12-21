/**
 * Supervised training sets for the configured tensor map.
 *
 * The instructor demonstrations are the training set: every 10 ms lesson
 * sample already carries normalized instrument/tactile perception, the
 * desired goal channels, the active phase/element and the deltified
 * pattern. From those we derive labelled tasks for the non-instrument
 * input tensors (TactileTensor, GoalTensor, PhaseTensor).
 */
import {
  buildLessonDataset, type LessonSample,
} from "./lesson-samples.js";
import { ELEMENT_VOCABULARY, FlightSchool } from "../learning/school.js";
import { FlightInstruments } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import type { TensorMap } from "../brain/tensors/tensor-map.js";
import {
  PHASE_BAND_TICKS, TASK_LABELS,
} from "../brain/learning/pretraining.js";

function makeSchool(): FlightSchool {
  return new FlightSchool(new FlightInstruments(TRIM_SPEED));
}

export const TACTILE_CLASS_LABELS: readonly string[] =
  TASK_LABELS.TactileClass;
export const GOAL_REGIME_LABELS: readonly string[] =
  TASK_LABELS.GoalClass;
export const PHASE_CLASS_LABELS: readonly string[] =
  TASK_LABELS.PhaseClass;

export interface TensorMapTrainingSample {
  readonly episode: string;
  readonly features: readonly number[];
  readonly label: number;
}

export interface TensorMapTaskDataset {
  readonly task: "TactileClass" | "GoalClass" | "PhaseClass";
  readonly tensorId: string;
  readonly labels: readonly string[];
  readonly samples: readonly TensorMapTrainingSample[];
}

export interface TensorMapTrainingSet {
  readonly lessons: readonly string[];
  readonly tasks: readonly TensorMapTaskDataset[];
}

function perceptionChannelIndex(map: TensorMap, channelId: string): number {
  const channels = [...map.inputs.instruments, ...map.inputs.tactile];
  return channels.findIndex((channel) => channel.id === channelId);
}

function tactileFeaturesOf(map: TensorMap, sample: LessonSample): number[] {
  return map.inputs.tactile.map((channel) => {
    const index = perceptionChannelIndex(map, channel.id);
    return index >= 0 ? (sample.perception[index] ?? 0.0) : 0.0;
  });
}

function tactileLabelOf(map: TensorMap, sample: LessonSample): number {
  const features = tactileFeaturesOf(map, sample);
  const ids = map.inputs.tactile.map((channel) => channel.id);
  const at = (id: string): number => {
    const index = ids.indexOf(id);
    return index >= 0 ? Math.abs(features[index] ?? 0.0) : 0.0;
  };
  const signed = (id: string): number => {
    const index = ids.indexOf(id);
    return index >= 0 ? (features[index] ?? 0.0) : 0.0;
  };
  const x = at("tactile_x");
  const y = at("tactile_y");
  const r = at("tactile_r");
  const magnitude = Math.max(x, y, r);
  const threshold = 0.05;
  if (magnitude < threshold) {
    return 0;
  }
  const intensity = magnitude < 0.15 ? 0 : magnitude < 0.45 ? 1 : 2;
  let direction = 0;
  if (y >= x && y >= r) {
    direction = signed("tactile_y") >= 0 ? 0 : 1;   // pull / push
  } else if (x >= r) {
    direction = signed("tactile_x") >= 0 ? 2 : 3;   // roll-left / roll-right
  } else {
    direction = signed("tactile_r") >= 0 ? 4 : 5;   // yaw-left / yaw-right
  }
  return 1 + direction * 3 + intensity;
}

function goalFeaturesOf(sample: LessonSample): number[] {
  return sample.goals.map((value) => value ?? 0.0);
}

function goalRegimeOf(map: TensorMap, sample: LessonSample): number {
  const ids = map.inputs.goal.map((goal) => goal.id);
  const value = (id: string): number | null => {
    const index = ids.indexOf(id);
    return index >= 0 ? (sample.goals[index] ?? null) : null;
  };
  const bank = value("goal_bank");
  let bankClass = 0;
  if (bank !== null && Math.abs(bank) > 0.1) {
    const magnitude = Math.abs(bank);
    const band = magnitude < 0.35 ? 1 : magnitude < 0.85 ? 2 : 3;
    bankClass = bank > 0 ? 3 + band : band;
  }
  const pitch = value("goal_pitch");
  const vs = value("goal_vsi");
  const vertical = pitch !== null && pitch > 0.15 ? 1
    : pitch !== null && pitch < -0.05 ? 2
    : vs !== null && vs < -0.2 ? 2
    : vs !== null && vs > 0.2 ? 1 : 0;
  return vertical * 7 + bankClass;
}

/** Build the labelled training sets for TactileTensor, GoalTensor and
 *  PhaseTensor from instructor lesson demonstrations. */
export function buildTensorMapTrainingSet(
  map: TensorMap,
  options: {
    readonly lessons?: readonly string[];
    readonly ticks?: number;
    readonly school?: ReturnType<typeof makeSchool>;
  } = {},
): TensorMapTrainingSet {
  const school = options.school ?? makeSchool();
  const lessons = options.lessons ?? [...school.lessons.keys()];
  const ticks = options.ticks ?? Number.MAX_SAFE_INTEGER;
  const tactile: TensorMapTrainingSample[] = [];
  const goal: TensorMapTrainingSample[] = [];
  const phase: TensorMapTrainingSample[] = [];
  for (const lessonName of lessons) {
    if (!school.lessons.has(lessonName)) {
      continue;
    }
    const dataset = buildLessonDataset(school, lessonName, ticks, map);
    for (let index = 0; index < dataset.samples.length; index++) {
      const sample = dataset.samples[index];
      const episode = `${lessonName}:${index}`;
      tactile.push({
        episode,
        features: tactileFeaturesOf(map, sample),
        label: tactileLabelOf(map, sample),
      });
      goal.push({
        episode,
        features: goalFeaturesOf(sample),
        label: goalRegimeOf(map, sample),
      });
      const band = sample.phaseTicks < PHASE_BAND_TICKS.early ? 0
        : sample.phaseTicks < PHASE_BAND_TICKS.mid ? 1 : 2;
      const element = Math.max(0, Math.min(ELEMENT_VOCABULARY.length - 1,
        sample.elementId));
      phase.push({
        episode,
        features: [...sample.pattern],
        label: element * 3 + band,
      });
    }
  }
  return {
    lessons,
    tasks: [
      {
        task: "TactileClass",
        tensorId: "TactileTensor",
        labels: TACTILE_CLASS_LABELS,
        samples: tactile,
      },
      {
        task: "GoalClass",
        tensorId: "GoalTensor",
        labels: GOAL_REGIME_LABELS,
        samples: goal,
      },
      {
        task: "PhaseClass",
        tensorId: "PhaseTensor",
        labels: PHASE_CLASS_LABELS,
        samples: phase,
      },
    ],
  };
}
