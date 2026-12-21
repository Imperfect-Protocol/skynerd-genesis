/**
 * Tensor-map fuzzing: mutate the JSON/code tensor map, train the
 * deltified policy on a headless lesson simulation, and rank variants
 * by final AI-vs-instructor servo line alignment.
 */
import {
  DEFAULT_TENSOR_MAP, loadTensorMap,
  type TensorMap, type TensorMapConfig, type TensorMapDeltaBankConfig,
} from "../brain/tensors/tensor-map.js";
import { hashStable } from "../brain/core/hash.js";
import { rngFromSeed } from "../brain/core/seeded-rng.js";
import { PatternPolicy }
  from "../brain/learning/pattern-policy.js";
import {
  buildLessonDataset, normalizedControls,
} from "./lesson-samples.js";
import { makeSchool } from "./boot-curriculum.js";
import { InstructorTwin } from "../learning/school.js";

export type TensorMapOutputMode = "absolute" | "raw-demand" | "impulse";

export interface TensorMapFuzzOptions {
  readonly seed?: number;
  readonly candidates?: number;
  readonly lesson?: string;
  readonly ticks?: number;
  readonly passes?: number;
  readonly epochs?: number;
  readonly learningRate?: number;
  readonly hebbianRate?: number;
  readonly primaryWeight?: number;
  readonly outputMode?: TensorMapOutputMode;
  readonly includePrevControls?: boolean;
  readonly base?: TensorMap;
}

export interface TensorMapEvaluation {
  readonly candidateId: string;
  readonly featureCount: number;
  readonly controlLabels: readonly string[];
  readonly controlAccuracy: readonly number[];
  readonly meanAccuracy: number;
  readonly minAccuracy: number;
  readonly maxAbsError: readonly number[];
  readonly withinTolerance: readonly number[];
  readonly samples: number;
}

export interface TensorMapFuzzCandidate {
  readonly id: string;
  readonly map: TensorMap;
  readonly evaluation: TensorMapEvaluation;
}

export interface TensorMapFuzzReport {
  readonly options: Required<Omit<TensorMapFuzzOptions, "base">>;
  readonly candidates: readonly TensorMapFuzzCandidate[];
  readonly best: TensorMapFuzzCandidate | null;
}

function optionsWithDefaults(options: TensorMapFuzzOptions):
  Required<Omit<TensorMapFuzzOptions, "base">> {
  return {
    seed: options.seed ?? 1,
    candidates: Math.max(1, Math.floor(options.candidates ?? 8)),
    lesson: options.lesson ?? "takeoff",
    ticks: options.ticks ?? Number.MAX_SAFE_INTEGER,
    passes: Math.max(1, Math.floor(options.passes ?? 8)),
    epochs: Math.max(1, Math.floor(options.epochs ?? 20)),
    learningRate: options.learningRate ?? 0.02,
    hebbianRate: options.hebbianRate ?? 0.001,
    primaryWeight: options.primaryWeight ?? 4.0,
    outputMode: options.outputMode ?? "absolute",
    includePrevControls: options.includePrevControls ?? false,
  };
}

function rawTargetsForLesson(school: ReturnType<typeof makeSchool>,
                             lessonName: string): number[][] {
  const lesson = school.lessons.get(lessonName);
  if (lesson === undefined) {
    throw new Error(`tensor-map-fuzz: unknown lesson ${lessonName}`);
  }
  const twin = new InstructorTwin(lesson);
  const raws: number[][] = [];
  while (twin.flying) {
    twin.observe();
    const raw = (twin as unknown as { lastRaw: Float64Array | null }).lastRaw;
    raws.push(Array.from(raw ?? new Float64Array(4)));
    twin.step(school);
  }
  return raws;
}

function cloneConfig(config: TensorMapConfig): {
  version: string; description?: string;
  inputs: TensorMapConfig["inputs"];
  outputs: TensorMapConfig["outputs"];
  deltaBanks: Record<string, TensorMapDeltaBankConfig>;
  tensors: TensorMapConfig["tensors"];
  connections: TensorMapConfig["connections"];
} {
  return JSON.parse(JSON.stringify(config)) as ReturnType<typeof cloneConfig>;
}

function shuffledSubset(values: readonly string[], probability: number,
                       rng: ReturnType<typeof rngFromSeed>): string[] {
  return values.filter(() => rng.uniform() < probability);
}

function makeVariant(base: TensorMapConfig, seed: number):
  TensorMap | null {
  const rng = rngFromSeed(seed);
  const config = cloneConfig(base);
  const instruments = base.inputs.instruments.map((channel) => channel.id);
  const tactile = base.inputs.tactile.map((channel) => channel.id);
  const controls = base.outputs.map((output) => output.id);
  const perception = [...instruments, ...tactile];

  const chosenPerception = shuffledSubset(perception, 0.8, rng);
  if (chosenPerception.length < 2) {
    return null;
  }
  const chosenControls = shuffledSubset(controls, 0.7, rng);
  const internal: TensorMapDeltaBankConfig = {
    group: "internal",
    crossChannel: chosenPerception,
    temporal: [...chosenPerception, ...chosenControls],
    crossTimePairs: (base.deltaBanks.pattern_internal?.crossTimePairs ?? [])
      .filter(() => rng.uniform() < 0.5),
  };
  const goalBase = base.deltaBanks.goal;
  let goalPairs = (goalBase?.goalPairs ?? [])
    .filter(() => rng.uniform() < 0.7);
  if (goalPairs.length === 0 && (goalBase?.goalPairs ?? []).length > 0) {
    goalPairs = [goalBase.goalPairs![0]];
  }
  const goal: TensorMapDeltaBankConfig = {
    group: "goal",
    goalPairs,
    temporalGoal: (goalBase?.temporalGoal ?? [])
      .filter(() => rng.uniform() < 0.5),
  };
  if ((goal.goalPairs?.length ?? 0) === 0
      && (goal.temporalGoal?.length ?? 0) === 0) {
    return null;
  }
  config.deltaBanks.pattern_internal = internal;
  config.deltaBanks.goal = goal;

  const includeInternal = rng.uniform() < 0.95;
  const includeGoal = rng.uniform() < 0.85;
  const bankIds: string[] = [];
  if (includeInternal) {
    bankIds.push("pattern_internal");
  }
  if (includeGoal) {
    bankIds.push("goal");
  }
  if (bankIds.length === 0) {
    return null;
  }
  config.tensors = config.tensors.map((tensor) => {
    if (tensor.id !== "ServoPolicyTensor") {
      return {
        ...tensor,
        axes: tensor.axes.map((axis) => axis.kind === "delta_bank"
          ? { ...axis, size: undefined } : axis),
      };
    }
    return {
      ...tensor,
      axes: tensor.axes.map((axis) => axis.kind === "delta_bank"
        ? { ...axis, bank: bankIds, size: undefined } : axis),
    };
  });
  config.connections = config.connections.filter((connection) => {
    if (connection.to !== "ServoPolicyTensor") {
      return true;
    }
    if (connection.kind === "what") {
      return includeGoal;
    }
    if (connection.kind === "how") {
      return includeInternal;
    }
    return true;
  });
  try {
    return loadTensorMap(config);
  } catch {
    return null;
  }
}

export function evaluateTensorMap(
  map: TensorMap,
  options: TensorMapFuzzOptions = {},
): TensorMapEvaluation {
  const opts = optionsWithDefaults(options);
  const school = makeSchool();
  const dataset = buildLessonDataset(school, opts.lesson,
    opts.ticks, map);
  const samples = dataset.samples;
  const raws = opts.outputMode === "raw-demand"
    ? rawTargetsForLesson(school, opts.lesson).slice(0, samples.length)
    : null;
  const prevs = samples.map((sample) =>
    normalizedControls(sample.previousControls, map));
  const features = samples.map((sample, index) =>
    opts.includePrevControls
      ? [...sample.pattern, ...prevs[index]]
      : [...sample.pattern]);
  const featureCount = features[0]?.length ?? 0;
  const elementCount = samples.reduce((max, sample) =>
    Math.max(max, sample.elementId + 1), 1);
  const policy = new PatternPolicy(featureCount, map.outputs.length,
    elementCount, opts.seed + 31);
  const entries = samples.map((sample, index) => {
    const control = normalizedControls(sample.controls, map);
    const prev = prevs[index];
    let target = control;
    if (opts.outputMode === "raw-demand") {
      const raw = raws?.[index] ?? sample.controls;
      target = normalizedControls(raw, map);
    } else if (opts.outputMode === "impulse") {
      target = control.map((value, channel) => value - prev[channel]);
    }
    return {
      features: features[index],
      elementId: sample.elementId,
      target,
    };
  });
  for (let pass = 0; pass < opts.passes; pass++) {
    policy.trainBatch(entries, {
      learningRate: opts.learningRate,
      hebbianRate: opts.hebbianRate,
      epochs: opts.epochs,
      primaryWeight: opts.primaryWeight,
    });
  }
  const channels = map.outputs.length;
  const absError = new Array<number>(channels).fill(0.0);
  const maxAbsError = new Array<number>(channels).fill(0.0);
  const within = new Array<number>(channels).fill(0);
  const dt = 0.005;
  const rates = map.outputs.map((output) => {
    const [low, high] = output.limit;
    const rate = output.channel === "throttle"
      ? map.actuator.maxThrottleRatePerS
      : map.actuator.maxSurfaceRateRadS;
    return rate * dt * 2 / (high - low);
  });
  const state = prevs[0] === undefined
    ? new Array<number>(channels).fill(0) : [...prevs[0]];
  for (let index = 0; index < samples.length; index++) {
    const sample = samples[index];
    let predicted = policy.predict(features[index], sample.elementId);
    if (opts.outputMode === "raw-demand") {
      for (let channel = 0; channel < channels; channel++) {
        const desired = predicted[channel] - state[channel];
        const delta = Math.max(-rates[channel],
          Math.min(rates[channel], desired));
        state[channel] = Math.max(-1, Math.min(1,
          state[channel] + delta));
      }
      predicted = state.slice();
    } else if (opts.outputMode === "impulse") {
      for (let channel = 0; channel < channels; channel++) {
        const delta = Math.max(-rates[channel],
          Math.min(rates[channel], predicted[channel]));
        state[channel] = Math.max(-1, Math.min(1,
          state[channel] + delta));
      }
      predicted = state.slice();
    }
    const target = normalizedControls(sample.controls, map);
    for (let channel = 0; channel < channels; channel++) {
      const error = Math.abs(predicted[channel] - target[channel]);
      absError[channel] += error / 2 / samples.length;
      if (error > maxAbsError[channel]) {
        maxAbsError[channel] = error;
      }
      if (error <= 0.01) {
        within[channel] += 1;
      }
    }
  }
  const controlAccuracy = absError.map((error) =>
    Math.max(0.0, 1.0 - error));
  const meanAccuracy = controlAccuracy.length === 0 ? 0.0
    : controlAccuracy.reduce((sum, value) => sum + value, 0)
      / controlAccuracy.length;
  const minAccuracy = controlAccuracy.length === 0 ? 0.0
    : Math.min(...controlAccuracy);
  const id = hashStable({ version: map.version, config: map.config })
    .slice(0, 12);
  return {
    candidateId: id,
    featureCount,
    controlLabels: map.outputs.map((output) => output.label),
    controlAccuracy,
    meanAccuracy,
    minAccuracy,
    maxAbsError,
    withinTolerance: within.map((count) =>
      samples.length === 0 ? 0.0 : count / samples.length),
    samples: samples.length,
  };
}

/** Generate and evaluate mutated tensor maps, best (highest worst-channel
 *  accuracy) first. Deterministic for a given seed. */
export function fuzzTensorMaps(
  options: TensorMapFuzzOptions = {},
): TensorMapFuzzReport {
  const opts = optionsWithDefaults(options);
  const base = (options.base ?? DEFAULT_TENSOR_MAP).config;
  const seen = new Set<string>();
  const candidates: TensorMapFuzzCandidate[] = [];
  for (let index = 0; index < opts.candidates; index++) {
    const map = makeVariant(base, opts.seed * 1009 + index * 37);
    if (map === null) {
      continue;
    }
    const evaluation = evaluateTensorMap(map, options);
    if (seen.has(evaluation.candidateId)) {
      continue;
    }
    seen.add(evaluation.candidateId);
    candidates.push({ id: evaluation.candidateId, map, evaluation });
  }
  candidates.sort((a, b) =>
    b.evaluation.minAccuracy - a.evaluation.minAccuracy
    || b.evaluation.meanAccuracy - a.evaluation.meanAccuracy
    || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return { options: opts, candidates, best: candidates[0] ?? null };
}
