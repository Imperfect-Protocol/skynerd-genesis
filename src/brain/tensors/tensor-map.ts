/**
 * Configurable tensor map (configuration as code / JSON).
 *
 * The map declares the known inputs (instruments, tactile feedback,
 * goal, current phase), the outputs (steering/rudder/throttle), the
 * delta banks (internal "how" deltas vs goal "what" deltas), and the
 * tensors/connections between them — including each tensor's rank and
 * axes. `config/learning/tensor-map-default.json` is the default map;
 * `loadTensorMap(raw)` validates any JSON/code configuration fail-closed.
 */
import defaultTensorMapJson from
  "../../../config/learning/tensor-map-default.json" with { type: "json" };
import {
  crossChannelTerms, temporalTerms, temporalCrossTerms, temporalPairTerms,
  goalDeltaTerms, temporalGoalTerms,
  type DeltaTermGroup, type DeltaTermSpec,
} from "./delta.js";

export class TensorMapError extends Error {
  constructor(message: string) {
    super(`tensor-map: ${message}`);
  }
}

export interface TensorMapInstrumentChannel {
  readonly id: string;
  readonly label: string;
  readonly sensor: string;
  readonly unit: string;
  readonly scale: number;
}

export interface TensorMapGoalChannel {
  readonly id: string;
  readonly label: string;
  readonly actual: string;
  readonly source: "error" | "throttleBase";
  readonly error?: string;
  readonly has?: string;
  readonly scale?: number;
}

export interface TensorMapPhaseInput {
  readonly id: string;
  readonly label: string;
  readonly kind: "categorical";
  readonly source: string;
  readonly labels: readonly string[];
}

export interface TensorMapInputs {
  readonly instruments: readonly TensorMapInstrumentChannel[];
  readonly tactile: readonly TensorMapInstrumentChannel[];
  readonly goal: readonly TensorMapGoalChannel[];
  readonly phase: TensorMapPhaseInput;
}

export interface TensorMapOutput {
  readonly id: string;
  readonly label: string;
  readonly channel: string;
  readonly limit: readonly [number, number];
}

export interface TensorMapActuatorConfig {
  readonly outputSemantics: "force" | "position";
  readonly integration: "rate_limited" | "direct";
  readonly holdOnZero: boolean;
  readonly maxSurfaceRateRadS: number;
  readonly maxThrottleRatePerS: number;
  readonly tactileFeedback: "delta";
}

export interface TensorMapTemporalCrossSpec {
  readonly left: readonly string[];
  readonly right: readonly string[];
  readonly lagTicks?: number;
}

export interface TensorMapDeltaBankConfig {
  readonly group: DeltaTermGroup;
  readonly crossChannel?: readonly string[];
  readonly temporal?: readonly string[];
  readonly temporalCross?: readonly TensorMapTemporalCrossSpec[];
  readonly crossTimePairs?: readonly (readonly [string, string])[];
  readonly goalPairs?: readonly (readonly [string, string])[];
  readonly temporalGoal?: readonly string[];
}

export interface TensorMapAxisSpec {
  readonly id: string;
  readonly kind: string;
  readonly channels?: string;
  readonly bank?: string | readonly string[];
  readonly size?: number;
}

export interface TensorMapTensorSpec {
  readonly id: string;
  readonly role: "input" | "goal" | "context" | "how" | "what"
    | "output" | "model";
  readonly rank: number;
  readonly axes: readonly TensorMapAxisSpec[];
  readonly inputs: readonly string[];
  readonly outputs: readonly string[];
}

export interface TensorMapConnectionSpec {
  readonly from: string;
  readonly to: string;
  readonly kind: string;
  readonly group?: DeltaTermGroup;
}

export interface TensorMapConfig {
  readonly version: string;
  readonly description?: string;
  readonly inputs: TensorMapInputs;
  readonly outputs: readonly TensorMapOutput[];
  readonly actuator?: TensorMapActuatorConfig;
  readonly deltaBanks: Readonly<Record<string, TensorMapDeltaBankConfig>>;
  readonly tensors: readonly TensorMapTensorSpec[];
  readonly connections: readonly TensorMapConnectionSpec[];
}

/** Display shape: a rank-1 tensor is shown as N×1 (column vector). */
export function tensorShapeText(axisSizes: readonly number[]): string {
  if (axisSizes.length === 1) {
    return `${axisSizes[0]}\u00d71`;
  }
  return axisSizes.join("\u00d7");
}

export interface TensorMapBank {
  readonly id: string;
  readonly group: DeltaTermGroup;
  readonly config: TensorMapDeltaBankConfig;
  readonly terms: readonly DeltaTermSpec[];
}

export interface TensorMapTensor {
  readonly spec: TensorMapTensorSpec;
  readonly axisSizes: readonly number[];
}

export interface TensorMap {
  readonly version: string;
  readonly config: TensorMapConfig;
  readonly inputs: TensorMapInputs;
  readonly outputs: readonly TensorMapOutput[];
  readonly actuator: TensorMapActuatorConfig;
  readonly banks: Readonly<Record<string, TensorMapBank>>;
  readonly tensors: Readonly<Record<string, TensorMapTensor>>;
  readonly connections: readonly TensorMapConnectionSpec[];
  bank(id: string): TensorMapBank;
  termCount(bankIds: string | readonly string[]): number;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireString(container: Record<string, unknown>, key: string,
                       path: string): string {
  const value = container[key];
  if (typeof value !== "string" || value.length === 0) {
    throw new TensorMapError(`${path}.${key} must be a non-empty string`);
  }
  return value;
}

function optionalString(container: Record<string, unknown>, key: string,
                        path: string): string | undefined {
  const value = container[key];
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== "string" || value.length === 0) {
    throw new TensorMapError(`${path}.${key} must be a non-empty string`);
  }
  return value;
}

function requireBoolean(container: Record<string, unknown>, key: string,
                        path: string): boolean {
  const value = container[key];
  if (typeof value !== "boolean") {
    throw new TensorMapError(`${path}.${key} must be boolean`);
  }
  return value;
}

function requireNumber(container: Record<string, unknown>, key: string,
                       path: string): number {
  const value = container[key];
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TensorMapError(`${path}.${key} must be a finite number`);
  }
  return value;
}

function stringArray(container: Record<string, unknown>, key: string,
                     path: string): readonly string[] {
  const value = container[key];
  if (!Array.isArray(value)
      || !value.every((item) => typeof item === "string" && item.length > 0)) {
    throw new TensorMapError(`${path}.${key} must be an array of strings`);
  }
  return [...value];
}

function optionalStringArray(container: Record<string, unknown>, key: string,
                             path: string): readonly string[] | undefined {
  if (container[key] === undefined) {
    return undefined;
  }
  return stringArray(container, key, path);
}

function pairArray(container: Record<string, unknown>, key: string,
                   path: string): readonly (readonly [string, string])[] | undefined {
  const value = container[key];
  if (value === undefined) {
    return undefined;
  }
  if (!Array.isArray(value)
      || !value.every((pair) => Array.isArray(pair) && pair.length === 2
        && typeof pair[0] === "string" && typeof pair[1] === "string")) {
    throw new TensorMapError(`${path}.${key} must be an array of [left, right]`);
  }
  return value.map((pair: [string, string]) => [pair[0], pair[1]] as const);
}

function parseInputChannels(raw: unknown, path: string):
  readonly TensorMapInstrumentChannel[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new TensorMapError(`${path} must be a non-empty array`);
  }
  return raw.map((entry, index) => {
    const item = entry as Record<string, unknown>;
    const at = `${path}[${index}]`;
    if (!isObject(item)) {
      throw new TensorMapError(`${at} must be an object`);
    }
    const scale = requireNumber(item, "scale", at);
    if (scale <= 0) {
      throw new TensorMapError(`${at}.scale must be positive`);
    }
    return {
      id: requireString(item, "id", at),
      label: requireString(item, "label", at),
      sensor: requireString(item, "sensor", at),
      unit: requireString(item, "unit", at),
      scale,
    };
  });
}

function parseGoalChannels(raw: unknown, path: string):
  readonly TensorMapGoalChannel[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new TensorMapError(`${path} must be a non-empty array`);
  }
  return raw.map((entry, index) => {
    const item = entry as Record<string, unknown>;
    const at = `${path}[${index}]`;
    if (!isObject(item)) {
      throw new TensorMapError(`${at} must be an object`);
    }
    const source = requireString(item, "source", at);
    if (source !== "error" && source !== "throttleBase") {
      throw new TensorMapError(`${at}.source must be error | throttleBase`);
    }
    const scale = item.scale === undefined
      ? undefined : requireNumber(item, "scale", at);
    if (scale !== undefined && scale <= 0) {
      throw new TensorMapError(`${at}.scale must be positive`);
    }
    const error = optionalString(item, "error", at);
    const has = optionalString(item, "has", at);
    if (source === "error" && (error === undefined || scale === undefined)) {
      throw new TensorMapError(
        `${at}: error source needs error and scale`);
    }
    return {
      id: requireString(item, "id", at),
      label: requireString(item, "label", at),
      actual: requireString(item, "actual", at),
      source, error, has, scale,
    };
  });
}

function parsePhaseInput(raw: unknown, path: string): TensorMapPhaseInput {
  if (!isObject(raw)) {
    throw new TensorMapError(`${path} must be an object`);
  }
  if (raw.kind !== "categorical") {
    throw new TensorMapError(`${path}.kind must be categorical`);
  }
  const labels = stringArray(raw, "labels", path);
  if (labels.length === 0) {
    throw new TensorMapError(`${path}.labels must not be empty`);
  }
  return {
    id: requireString(raw, "id", path),
    label: requireString(raw, "label", path),
    kind: "categorical",
    source: requireString(raw, "source", path),
    labels,
  };
}

function parseActuator(raw: unknown): TensorMapActuatorConfig {
  if (raw === undefined) {
    return {
      outputSemantics: "force",
      integration: "rate_limited",
      holdOnZero: true,
      maxSurfaceRateRadS: 0.25,
      maxThrottleRatePerS: 0.25,
      tactileFeedback: "delta",
    };
  }
  if (!isObject(raw)) {
    throw new TensorMapError("actuator must be an object");
  }
  const outputSemantics = requireString(raw, "outputSemantics", "actuator");
  if (outputSemantics !== "force" && outputSemantics !== "position") {
    throw new TensorMapError(
      "actuator.outputSemantics must be force | position");
  }
  const integration = requireString(raw, "integration", "actuator");
  if (integration !== "rate_limited" && integration !== "direct") {
    throw new TensorMapError(
      "actuator.integration must be rate_limited | direct");
  }
  if (raw.tactileFeedback !== "delta") {
    throw new TensorMapError("actuator.tactileFeedback must be delta");
  }
  const holdOnZero = requireBoolean(raw, "holdOnZero", "actuator");
  const maxSurfaceRateRadS = requireNumber(raw, "maxSurfaceRateRadS",
    "actuator");
  const maxThrottleRatePerS = requireNumber(raw, "maxThrottleRatePerS",
    "actuator");
  if (!(maxSurfaceRateRadS > 0) || !(maxThrottleRatePerS > 0)) {
    throw new TensorMapError("actuator rates must be positive");
  }
  return {
    outputSemantics, integration, holdOnZero,
    maxSurfaceRateRadS, maxThrottleRatePerS,
    tactileFeedback: "delta",
  };
}

function parseOutputs(raw: unknown): readonly TensorMapOutput[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new TensorMapError("outputs must be a non-empty array");
  }
  return raw.map((entry, index) => {
    const item = entry as Record<string, unknown>;
    const at = `outputs[${index}]`;
    if (!isObject(item)) {
      throw new TensorMapError(`${at} must be an object`);
    }
    const limit = item.limit;
    if (!Array.isArray(limit) || limit.length !== 2
        || typeof limit[0] !== "number" || typeof limit[1] !== "number"
        || !Number.isFinite(limit[0]) || !Number.isFinite(limit[1])
        || limit[0] >= limit[1]) {
      throw new TensorMapError(`${at}.limit must be [low, high]`);
    }
    return {
      id: requireString(item, "id", at),
      label: requireString(item, "label", at),
      channel: requireString(item, "channel", at),
      limit: [limit[0], limit[1]] as const,
    };
  });
}

function bankTerms(bank: TensorMapDeltaBankConfig,
                   path: string): readonly DeltaTermSpec[] {
  const terms: DeltaTermSpec[] = [];
  if (bank.crossChannel !== undefined) {
    terms.push(...crossChannelTerms(bank.crossChannel));
  }
  if (bank.temporal !== undefined) {
    terms.push(...temporalTerms(bank.temporal, 1));
  }
  if (bank.temporalCross !== undefined) {
    for (const spec of bank.temporalCross) {
      terms.push(...temporalCrossTerms(spec.left, spec.right,
        spec.lagTicks ?? 1));
    }
  }
  if (bank.crossTimePairs !== undefined) {
    terms.push(...temporalPairTerms(bank.crossTimePairs, 1));
  }
  if (bank.goalPairs !== undefined) {
    terms.push(...goalDeltaTerms(
      bank.goalPairs.map((pair) => pair[0]),
      bank.goalPairs.map((pair) => pair[1])));
  }
  if (bank.temporalGoal !== undefined) {
    terms.push(...temporalGoalTerms(bank.temporalGoal, 1));
  }
  if (terms.length === 0) {
    throw new TensorMapError(`${path} has no delta terms`);
  }
  return terms.map((term) => bank.group === "goal"
    ? { ...term, group: "goal" as const }
    : { ...term, group: undefined });
}

function parseDeltaBanks(raw: unknown): Readonly<Record<string, TensorMapBank>> {
  if (!isObject(raw) || Object.keys(raw).length === 0) {
    throw new TensorMapError("deltaBanks must be a non-empty object");
  }
  const banks: Record<string, TensorMapBank> = {};
  for (const [id, value] of Object.entries(raw)) {
    const at = `deltaBanks.${id}`;
    if (!isObject(value)) {
      throw new TensorMapError(`${at} must be an object`);
    }
    const group = value.group;
    if (group !== "internal" && group !== "goal") {
      throw new TensorMapError(`${at}.group must be internal | goal`);
    }
    const config: TensorMapDeltaBankConfig = {
      group,
      crossChannel: optionalStringArray(value, "crossChannel", at),
      temporal: optionalStringArray(value, "temporal", at),
      temporalCross: Array.isArray(value.temporalCross)
        ? value.temporalCross.map((entry, index) => {
          const item = entry as Record<string, unknown>;
          const entryAt = `${at}.temporalCross[${index}]`;
          if (!isObject(item)) {
            throw new TensorMapError(`${entryAt} must be an object`);
          }
          const lagTicks = item.lagTicks === undefined
            ? 1 : requireNumber(item, "lagTicks", entryAt);
          if (!Number.isSafeInteger(lagTicks) || lagTicks < 0) {
            throw new TensorMapError(`${entryAt}.lagTicks must be >= 0`);
          }
          return {
            left: stringArray(item, "left", entryAt),
            right: stringArray(item, "right", entryAt),
            lagTicks,
          };
        })
        : undefined,
      crossTimePairs: pairArray(value, "crossTimePairs", at),
      goalPairs: pairArray(value, "goalPairs", at),
      temporalGoal: optionalStringArray(value, "temporalGoal", at),
    };
    if (group === "internal"
        && (config.goalPairs !== undefined
          || config.temporalGoal !== undefined)) {
      throw new TensorMapError(`${at}: internal bank cannot have goal terms`);
    }
    if (group === "goal"
        && (config.crossChannel !== undefined
          || config.temporal !== undefined
          || config.temporalCross !== undefined
          || config.crossTimePairs !== undefined)) {
      throw new TensorMapError(`${at}: goal bank cannot have internal terms`);
    }
    banks[id] = {
      id, group, config, terms: bankTerms(config, at),
    };
  }
  return banks;
}

export function loadTensorMap(raw: unknown): TensorMap {
  if (!isObject(raw)) {
    throw new TensorMapError("configuration must be an object");
  }
  const version = requireString(raw, "version", "tensor-map");
  if (version !== "tensor-map-v1") {
    throw new TensorMapError(`unsupported version ${version}`);
  }
  const inputsRaw = raw.inputs;
  if (!isObject(inputsRaw)) {
    throw new TensorMapError("inputs must be an object");
  }
  const inputs: TensorMapInputs = {
    instruments: parseInputChannels(inputsRaw.instruments,
      "inputs.instruments"),
    tactile: parseInputChannels(inputsRaw.tactile, "inputs.tactile"),
    goal: parseGoalChannels(inputsRaw.goal, "inputs.goal"),
    phase: parsePhaseInput(inputsRaw.phase, "inputs.phase"),
  };
  const outputs = parseOutputs(raw.outputs);
  const actuator = parseActuator(raw.actuator);
  const banks = parseDeltaBanks(raw.deltaBanks);

  const channelIds = new Set<string>([
    ...inputs.instruments.map((channel) => channel.id),
    ...inputs.tactile.map((channel) => channel.id),
    ...outputs.map((output) => output.id),
  ]);
  const goalIds = new Set(inputs.goal.map((channel) => channel.id));
  const allIds = new Set([...channelIds, ...goalIds, inputs.phase.id]);
  if (allIds.size !== channelIds.size + goalIds.size + 1) {
    throw new TensorMapError("channel ids must be unique");
  }
  for (const goal of inputs.goal) {
    if (!channelIds.has(goal.actual)) {
      throw new TensorMapError(
        `goal ${goal.id} references unknown actual ${goal.actual}`);
    }
  }
  for (const [id, bank] of Object.entries(banks)) {
    for (const term of bank.terms) {
      if (!allIds.has(term.left) || !allIds.has(term.right)) {
        throw new TensorMapError(
          `bank ${id} term ${term.id} references unknown channel`);
      }
      if (bank.group === "goal"
          && !(goalIds.has(term.left) || goalIds.has(term.right))) {
        throw new TensorMapError(
          `goal bank ${id} term ${term.id} must reference a goal channel`);
      }
    }
  }

  const outputsById = new Map(outputs.map((output) => [output.id, output]));
  if (outputsById.size !== outputs.length) {
    throw new TensorMapError("output ids must be unique");
  }
  const tensorsRaw = raw.tensors;
  if (!Array.isArray(tensorsRaw) || tensorsRaw.length === 0) {
    throw new TensorMapError("tensors must be a non-empty array");
  }
  const tensorIds = new Set<string>();
  for (const entry of tensorsRaw) {
    if (!isObject(entry) || typeof entry.id !== "string") {
      throw new TensorMapError("tensor entries need a string id");
    }
    if (tensorIds.has(entry.id)) {
      throw new TensorMapError(`duplicate tensor id ${entry.id}`);
    }
    tensorIds.add(entry.id);
  }
  const nodeIds = new Set<string>([
    ...tensorIds, "instruments", "tactile", "goal", "phase",
    "controls", "outputs",
  ]);
  const tensors: Record<string, TensorMapTensor> = {};
  for (let index = 0; index < tensorsRaw.length; index++) {
    const item = tensorsRaw[index] as Record<string, unknown>;
    const at = `tensors[${index}]`;
    const id = requireString(item, "id", at);
    const role = requireString(item, "role", at);
    if (!["input", "goal", "context", "how", "what", "output", "model"]
      .includes(role)) {
      throw new TensorMapError(`${at}.role is not recognised: ${role}`);
    }
    const rank = requireNumber(item, "rank", at);
    if (!Number.isSafeInteger(rank) || rank < 1) {
      throw new TensorMapError(`${at}.rank must be a positive integer`);
    }
    const axesRaw = item.axes;
    if (!Array.isArray(axesRaw) || axesRaw.length !== rank) {
      throw new TensorMapError(
        `${at}.axes length must equal rank ${rank}`);
    }
    const axisSizes: number[] = [];
    const axes: TensorMapAxisSpec[] = [];
    for (let axisIndex = 0; axisIndex < axesRaw.length; axisIndex++) {
      const axisRaw = axesRaw[axisIndex] as Record<string, unknown>;
      const axisAt = `${at}.axes[${axisIndex}]`;
      if (!isObject(axisRaw)) {
        throw new TensorMapError(`${axisAt} must be an object`);
      }
      const axisId = requireString(axisRaw, "id", axisAt);
      const kind = requireString(axisRaw, "kind", axisAt);
      const channels = optionalString(axisRaw, "channels", axisAt);
      let size = axisRaw.size === undefined
        ? undefined : requireNumber(axisRaw, "size", axisAt);
      if (size !== undefined && (!Number.isSafeInteger(size) || size < 1)) {
        throw new TensorMapError(`${axisAt}.size must be a positive integer`);
      }
      if (channels !== undefined) {
        const expected = channels === "instruments"
          ? inputs.instruments.length
          : channels === "tactile" ? inputs.tactile.length
          : channels === "goal" ? inputs.goal.length
          : channels === "phase" ? inputs.phase.labels.length
          : channels === "outputs" ? outputs.length
          : null;
        if (expected === null) {
          throw new TensorMapError(
            `${axisAt}.channels references unknown input ${channels}`);
        }
        if (size !== undefined && size !== expected) {
          throw new TensorMapError(
            `${axisAt}.size ${size} != ${channels} length ${expected}`);
        }
        size = expected;
      }
      const bankRaw = axisRaw.bank;
      let bank: string | readonly string[] | undefined;
      if (bankRaw !== undefined) {
        if (typeof bankRaw === "string") {
          bank = bankRaw;
        } else if (Array.isArray(bankRaw)
            && bankRaw.every((item) => typeof item === "string")) {
          bank = [...bankRaw];
        } else {
          throw new TensorMapError(`${axisAt}.bank must be string | string[]`);
        }
        const bankIds = typeof bank === "string" ? [bank] : bank;
        let expected = 0;
        for (const bankId of bankIds) {
          const found = banks[bankId];
          if (found === undefined) {
            throw new TensorMapError(
              `${axisAt}.bank references unknown bank ${bankId}`);
          }
          expected += found.terms.length;
        }
        if (size !== undefined && size !== expected) {
          throw new TensorMapError(
            `${axisAt}.size ${size} != bank term count ${expected}`);
        }
        size = expected;
      }
      if (size === undefined) {
        throw new TensorMapError(
          `${axisAt} needs size, channels or bank`);
      }
      axisSizes.push(size);
      axes.push({ id: axisId, kind, channels, bank, size });
    }
    const tensorInputs = stringArray(item, "inputs", at);
    for (const input of tensorInputs) {
      if (!nodeIds.has(input)) {
        throw new TensorMapError(
          `${at}.inputs references unknown node ${input}`);
      }
    }
    const tensorOutputs = item.outputs === undefined
      ? [] : stringArray(item, "outputs", at);
    for (const output of tensorOutputs) {
      if (!outputsById.has(output)) {
        throw new TensorMapError(
          `${at}.outputs references unknown output ${output}`);
      }
    }
    const spec: TensorMapTensorSpec = {
      id, role: role as TensorMapTensorSpec["role"], rank,
      axes, inputs: tensorInputs, outputs: tensorOutputs,
    };
    tensors[id] = { spec, axisSizes };
  }
  const connectionsRaw = raw.connections;
  if (!Array.isArray(connectionsRaw)) {
    throw new TensorMapError("connections must be an array");
  }
  const connections: TensorMapConnectionSpec[] = connectionsRaw.map((entry,
    index) => {
    const item = entry as Record<string, unknown>;
    const at = `connections[${index}]`;
    if (!isObject(item)) {
      throw new TensorMapError(`${at} must be an object`);
    }
    const from = requireString(item, "from", at);
    const to = requireString(item, "to", at);
    if (!nodeIds.has(from) || !nodeIds.has(to)) {
      throw new TensorMapError(
        `${at} references unknown node (${from} -> ${to})`);
    }
    const group = item.group;
    if (group !== undefined && group !== "internal" && group !== "goal") {
      throw new TensorMapError(`${at}.group must be internal | goal`);
    }
    return {
      from, to, kind: requireString(item, "kind", at),
      group: group as DeltaTermGroup | undefined,
    };
  });
  const config: TensorMapConfig = {
    version,
    description: optionalString(raw, "description", "tensor-map"),
    inputs, outputs, actuator, deltaBanks: Object.fromEntries(
      Object.entries(banks).map(([id, bank]) => [id, bank.config])),
    tensors: Object.values(tensors).map((tensor) => tensor.spec),
    connections,
  };
  const map: TensorMap = {
    version, config, inputs, outputs, actuator, banks, tensors, connections,
    bank(id: string): TensorMapBank {
      const found = banks[id];
      if (found === undefined) {
        throw new TensorMapError(`unknown delta bank ${id}`);
      }
      return found;
    },
    termCount(bankIds: string | readonly string[]): number {
      const ids = typeof bankIds === "string" ? [bankIds] : bankIds;
      return ids.reduce((total, id) => total + this.bank(id).terms.length, 0);
    },
  };
  return Object.freeze(map);
}

/** Configuration-as-code entry point (same validator as JSON loading). */
export function defineTensorMap(config: TensorMapConfig): TensorMap {
  return loadTensorMap(config);
}

export const DEFAULT_TENSOR_MAP: TensorMap =
  loadTensorMap(defaultTensorMapJson as unknown);
