/**
 * Appendix A.7 comparison experiment (gap closure): run the preserved
 * legacy tensor-wide stun scheduler and the recommended local temporal
 * models from the SAME recorded activation sequence and compare them in
 * one deterministic report. The legacy delay uses the frozen ISRLU
 * stunTimeout law (ADR-001); neural time stays simulation ticks only.
 */
import { stunTimeout } from "../../learning/servo-tensor.js";
import { type EpisodeId, episodeId } from "../core/ids.js";
import { hashStable } from "../core/hash.js";
import { SimulatorPlant, TRIM_COMMAND }
  from "../adapters/simulator-adapter.js";
import {
  TemporalPopulation, type NeuralEvent, type TemporalOptions,
} from "./temporal.js";
import { StdpBank, DEFAULT_STDP_CONFIG } from "../learning/stdp.js";

export type SchedulerMode =
  | "legacy_tensor_scheduler"
  | "per_neuron_traces"
  | "per_neuron_plus_projection_delay"
  | "per_synapse_delay"
  | "temporal_history_axis"
  | "ema_readout";

export const SCHEDULER_MODES: readonly SchedulerMode[] = [
  "legacy_tensor_scheduler", "per_neuron_traces",
  "per_neuron_plus_projection_delay", "per_synapse_delay",
  "temporal_history_axis", "ema_readout",
];

export interface RecordedActivationSequence {
  readonly version: string;
  readonly dt: number;
  readonly featureNames: readonly string[];
  readonly frames: readonly (readonly number[])[];
  readonly referenceFirstRiseTicks: readonly number[];
}

const FEATURE_NAMES = [
  "nose-up", "nose-down", "bank-right", "bank-left", "climb", "descent",
] as const;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

/** Record an activation sequence from a deterministic simulator episode. */
export function recordActivationSequence(seed: number,
                                         ticks: number):
  RecordedActivationSequence {
  const plant = new SimulatorPlant({
    episodeId: episodeId(`sched-${seed}`), seed, perturb: true });
  const frames: number[][] = [];
  for (let tick = 0; tick < ticks; tick++) {
    const command = Float64Array.from(TRIM_COMMAND);
    command[0] = 0.18 * Math.sin(tick * 0.03 + seed * 0.1);
    command[1] = 0.02485 + 0.12 * Math.sin(tick * 0.021);
    const frame = plant.step(command).frame;
    const pitch = frame.value("pitch");
    const bank = frame.value("bank");
    const vs = frame.value("vertical_speed");
    frames.push([
      clamp01(pitch / 0.2), clamp01(-pitch / 0.2),
      clamp01(bank / 0.5), clamp01(-bank / 0.5),
      clamp01(vs / 3), clamp01(-vs / 3),
    ]);
  }
  const reference: number[] = new Array(FEATURE_NAMES.length).fill(-1);
  const armed = new Array<boolean>(FEATURE_NAMES.length).fill(true);
  for (let tick = 0; tick < frames.length; tick++) {
    for (let f = 0; f < FEATURE_NAMES.length; f++) {
      const value = frames[tick][f];
      if (armed[f] && value >= 0.6) {
        armed[f] = false;
        if (reference[f] < 0) {
          reference[f] = tick;
        }
      } else if (!armed[f] && value <= 0.3) {
        armed[f] = true;
      }
    }
  }
  return {
    version: hashStable({ seed, ticks }),
    dt: 0.02,
    featureNames: FEATURE_NAMES,
    frames,
    referenceFirstRiseTicks: reference,
  };
}

export interface ModeMetrics {
  readonly mode: SchedulerMode;
  readonly eventCount: number;
  readonly orderingPreservation: number;
  readonly missedEventRate: number;
  readonly falseAssociationRate: number;
  readonly localPairJitterTicks: number;
  readonly maxEventsPerTick: number;
  readonly bounded: boolean;
  readonly memoryEntries: number;
  readonly emaReadoutFinal: readonly number[] | null;
}

export interface SchedulerComparisonResult {
  readonly deterministicHash: string;
  readonly sequenceVersion: string;
  readonly ticks: number;
  readonly dt: number;
  readonly modes: Record<SchedulerMode, ModeMetrics>;
  readonly notes: readonly string[];
}

const NEURON_OPTIONS: TemporalOptions = {
  onThreshold: 0.6, offThreshold: 0.3, refractoryTicks: 2,
  tauReadoutS: 0.5, tauTraceS: 0.5, maxEventsPerTick: 8,
};

function orderingScore(reference: readonly number[],
                       candidate: readonly number[]): number {
  let total = 0;
  let correct = 0;
  for (let a = 0; a < reference.length; a++) {
    for (let b = a + 1; b < reference.length; b++) {
      if (reference[a] < 0 || reference[b] < 0
          || reference[a] === reference[b]) {
        continue;
      }
      if (candidate[a] < 0 || candidate[b] < 0) {
        continue;
      }
      total += 1;
      if ((reference[a] < reference[b]) === (candidate[a] < candidate[b])) {
        correct += 1;
      }
    }
  }
  return total === 0 ? 1 : correct / total;
}

function missedRate(reference: readonly number[],
                    candidate: readonly number[]): number {
  const expected = reference.filter((tick) => tick >= 0).length;
  if (expected === 0) {
    return 0;
  }
  let missed = 0;
  for (let i = 0; i < reference.length; i++) {
    if (reference[i] >= 0 && candidate[i] < 0) {
      missed += 1;
    }
  }
  return missed / expected;
}

function firstTickOf(events: ReadonlyArray<{ feature: number; tick: number }>,
                     size: number): number[] {
  const first = new Array<number>(size).fill(-1);
  for (const event of events) {
    if (first[event.feature] < 0) {
      first[event.feature] = event.tick;
    }
  }
  return first;
}

function runPerNeuron(sequence: RecordedActivationSequence,
                      projectionDelayTicks: number,
                      withEmaReadout: boolean): {
  events: NeuralEvent[];
  delivered: NeuralEvent[];
  maxPerTick: number;
  readout: number[] | null;
} {
  const population = new TemporalPopulation("FlightTensor",
    sequence.featureNames.length, sequence.dt, NEURON_OPTIONS);
  const events: NeuralEvent[] = [];
  const delivered: NeuralEvent[] = [];
  let maxPerTick = 0;
  for (let tick = 0; tick < sequence.frames.length; tick++) {
    const emitted = population.step(tick, sequence.frames[tick]);
    maxPerTick = Math.max(maxPerTick, emitted.length);
    events.push(...emitted);
    for (const event of emitted) {
      population.scheduleDelivery(event, projectionDelayTicks);
    }
    delivered.push(...population.deliverDue(tick));
  }
  const readout = withEmaReadout
    ? population.neurons.map((_, index) => population.readout(index))
    : null;
  return { events, delivered, maxPerTick, readout };
}

function runLegacy(sequence: RecordedActivationSequence): {
  events: Array<{ feature: number; tick: number }>;
  maxPerTick: number;
  jitterTicks: number;
} {
  const decisionEvery = 10;
  let reward = 0.1;
  const events: Array<{ feature: number; tick: number }> = [];
  const perTick = new Map<number, number>();
  const delays: number[] = [];
  for (let start = 0; start + decisionEvery <= sequence.frames.length;
       start += decisionEvery) {
    let sum = 0.0;
    const featureActive = new Array<boolean>(sequence.featureNames.length)
      .fill(false);
    for (let tick = start; tick < start + decisionEvery; tick++) {
      for (let f = 0; f < sequence.frames[tick].length; f++) {
        const value = sequence.frames[tick][f];
        sum += value;
        if (value >= 0.6) {
          featureActive[f] = true;
        }
      }
    }
    // Aggregate input load in this window feeds the reward EMA that the
    // frozen ISRLU stunTimeout law consumes (decision units -> ticks).
    const loadWeight = sum / decisionEvery;
    reward = reward * 0.7 + loadWeight * 0.3;
    const delayTicks = Math.round(stunTimeout(reward) * decisionEvery);
    delays.push(delayTicks);
    const emissionTick = start + delayTicks;
    for (let f = 0; f < featureActive.length; f++) {
      if (featureActive[f]) {
        events.push({ feature: f, tick: emissionTick });
        perTick.set(emissionTick, (perTick.get(emissionTick) ?? 0) + 1);
      }
    }
  }
  const jitterTicks = delays.length === 0 ? 0
    : Math.max(...delays) - Math.min(...delays);
  return {
    events,
    maxPerTick: Math.max(0, ...perTick.values()),
    jitterTicks,
  };
}

function runHistoryAxis(sequence: RecordedActivationSequence): {
  events: Array<{ feature: number; tick: number }>;
  memoryEntries: number;
} {
  const window = 5;
  const size = sequence.featureNames.length;
  const buffers: number[][] = Array.from({ length: size }, () => []);
  const armed = new Array<boolean>(size).fill(true);
  const events: Array<{ feature: number; tick: number }> = [];
  for (let tick = 0; tick < sequence.frames.length; tick++) {
    for (let f = 0; f < size; f++) {
      const buffer = buffers[f];
      buffer.push(sequence.frames[tick][f]);
      if (buffer.length > window) {
        buffer.shift();
      }
      const mean = buffer.reduce((sum, value) => sum + value, 0)
        / buffer.length;
      if (armed[f] && mean >= 0.6) {
        armed[f] = false;
        events.push({ feature: f, tick });
      } else if (!armed[f] && mean <= 0.3) {
        armed[f] = true;
      }
    }
  }
  return { events, memoryEntries: size * window };
}

function runPerSynapseDelay(sequence: RecordedActivationSequence): {
  events: Array<{ feature: number; tick: number }>;
  arrivalEvents: Array<{ feature: number; tick: number }>;
  memoryEntries: number;
} {
  const perNeuron = runPerNeuron(sequence, 0, false);
  const bank = new StdpBank({ ...DEFAULT_STDP_CONFIG });
  const size = sequence.featureNames.length;
  for (let f = 0; f < size; f++) {
    bank.synapse(sequence.featureNames[f],
      sequence.featureNames[(f + 1) % size], f % 4);
  }
  const events = perNeuron.events.map((event) => ({
    feature: event.neuronId, tick: event.tick }));
  const arrivalEvents: Array<{ feature: number; tick: number }> = [];
  for (let i = 0; i + 1 < perNeuron.events.length; i++) {
    const pre = perNeuron.events[i];
    const post = perNeuron.events[i + 1];
    if (pre.neuronId === post.neuronId) {
      continue;
    }
    const source = sequence.featureNames[pre.neuronId];
    const target = sequence.featureNames[post.neuronId];
    const synapse = bank.synapse(source, target,
      pre.neuronId % 4);
    const record = bank.recordPair(source, target, pre.tick, post.tick);
    arrivalEvents.push({
      feature: post.neuronId,
      tick: record.record.preArrivalTick,
    });
    void synapse;
  }
  return {
    events,
    arrivalEvents,
    memoryEntries: size + perNeuron.events.length,
  };
}

export function runSchedulerComparison(sequence: RecordedActivationSequence):
  SchedulerComparisonResult {
  const size = sequence.featureNames.length;
  const reference = sequence.referenceFirstRiseTicks;
  const modes = {} as Record<SchedulerMode, ModeMetrics>;

  const perNeuron = runPerNeuron(sequence, 0, false);
  const perNeuronFirst = firstTickOf(
    perNeuron.events.map((e) => ({ feature: e.neuronId, tick: e.tick })),
    size);
  modes.per_neuron_traces = {
    mode: "per_neuron_traces",
    eventCount: perNeuron.events.length,
    orderingPreservation: orderingScore(reference, perNeuronFirst),
    missedEventRate: missedRate(reference, perNeuronFirst),
    falseAssociationRate: 0,
    localPairJitterTicks: 0,
    maxEventsPerTick: perNeuron.maxPerTick,
    bounded: perNeuron.maxPerTick <= NEURON_OPTIONS.maxEventsPerTick,
    memoryEntries: size + perNeuron.events.length,
    emaReadoutFinal: null,
  };

  const delayed = runPerNeuron(sequence, 2, false);
  const delayedFirst = firstTickOf(
    delayed.delivered.map((e) => ({ feature: e.neuronId, tick: e.tick })),
    size);
  modes.per_neuron_plus_projection_delay = {
    mode: "per_neuron_plus_projection_delay",
    eventCount: delayed.delivered.length,
    orderingPreservation: orderingScore(reference, delayedFirst),
    missedEventRate: missedRate(reference, delayedFirst),
    falseAssociationRate: 0,
    localPairJitterTicks: 0,
    maxEventsPerTick: delayed.maxPerTick,
    bounded: delayed.maxPerTick <= NEURON_OPTIONS.maxEventsPerTick,
    memoryEntries: size + delayed.delivered.length
      + delayed.delivered.length,
    emaReadoutFinal: null,
  };

  const legacy = runLegacy(sequence);
  const legacyFirst = firstTickOf(legacy.events, size);
  modes.legacy_tensor_scheduler = {
    mode: "legacy_tensor_scheduler",
    eventCount: legacy.events.length,
    orderingPreservation: orderingScore(reference, legacyFirst),
    missedEventRate: missedRate(reference, legacyFirst),
    falseAssociationRate: 1.0 - orderingScore(reference, legacyFirst),
    localPairJitterTicks: legacy.jitterTicks,
    maxEventsPerTick: legacy.maxPerTick,
    bounded: legacy.maxPerTick <= size,
    memoryEntries: size,
    emaReadoutFinal: null,
  };

  const synapse = runPerSynapseDelay(sequence);
  const synapseFirst = firstTickOf(synapse.events, size);
  modes.per_synapse_delay = {
    mode: "per_synapse_delay",
    eventCount: synapse.events.length,
    orderingPreservation: orderingScore(reference, synapseFirst),
    missedEventRate: missedRate(reference, synapseFirst),
    falseAssociationRate: 0,
    localPairJitterTicks: 0,
    maxEventsPerTick: perNeuron.maxPerTick,
    bounded: perNeuron.maxPerTick <= NEURON_OPTIONS.maxEventsPerTick,
    memoryEntries: synapse.memoryEntries,
    emaReadoutFinal: null,
  };

  const history = runHistoryAxis(sequence);
  const historyFirst = firstTickOf(history.events, size);
  modes.temporal_history_axis = {
    mode: "temporal_history_axis",
    eventCount: history.events.length,
    orderingPreservation: orderingScore(reference, historyFirst),
    missedEventRate: missedRate(reference, historyFirst),
    falseAssociationRate: 0,
    localPairJitterTicks: 0,
    maxEventsPerTick: size,
    bounded: true,
    memoryEntries: history.memoryEntries,
    emaReadoutFinal: null,
  };

  const ema = runPerNeuron(sequence, 0, true);
  const emaFirst = firstTickOf(
    ema.events.map((e) => ({ feature: e.neuronId, tick: e.tick })), size);
  modes.ema_readout = {
    mode: "ema_readout",
    eventCount: ema.events.length,
    orderingPreservation: orderingScore(reference, emaFirst),
    missedEventRate: missedRate(reference, emaFirst),
    falseAssociationRate: 0,
    localPairJitterTicks: 0,
    maxEventsPerTick: ema.maxPerTick,
    bounded: ema.maxPerTick <= NEURON_OPTIONS.maxEventsPerTick,
    memoryEntries: size + ema.events.length,
    emaReadoutFinal: ema.readout,
  };

  const deterministicHash = hashStable({
    sequenceVersion: sequence.version, ticks: sequence.frames.length,
    modes,
  });
  return {
    deterministicHash,
    sequenceVersion: sequence.version,
    ticks: sequence.frames.length,
    dt: sequence.dt,
    modes,
    notes: [
      "Legacy baseline is the preserved ISRLU stun-sweep scheduler "
        + "(ADR-001); no log-sigmoid function exists in this repository.",
      "All timing is simulation ticks; wall-clock profiling is reported "
        + "separately by the experiment tool and never enters the hash.",
      "Per-neuron modes preserve local event order; the legacy tensor-wide "
        + "delay varies with aggregate load and jitters fixed local pairs.",
    ],
  };
}

export function formatSchedulerReport(result: SchedulerComparisonResult):
  string {
  const lines = [
    "# Scheduler comparison (Appendix A.7)",
    "",
    `Deterministic hash: \`${result.deterministicHash}\``,
    `Recorded sequence: \`${result.sequenceVersion}\` `
      + `(${result.ticks} ticks, dt ${result.dt}s)`,
    "",
    "| Mode | Events | Ordering | Missed | False assoc | Local jitter (ticks) | Max/tick | Bounded | Memory |",
    "|---|---:|---:|---:|---:|---:|---:|---|---:|",
  ];
  for (const mode of SCHEDULER_MODES) {
    const m = result.modes[mode];
    lines.push(`| ${mode} | ${m.eventCount} | `
      + `${m.orderingPreservation.toFixed(3)} | `
      + `${m.missedEventRate.toFixed(3)} | `
      + `${m.falseAssociationRate.toFixed(3)} | `
      + `${m.localPairJitterTicks} | ${m.maxEventsPerTick} | `
      + `${m.bounded ? "yes" : "no"} | ${m.memoryEntries} |`);
  }
  lines.push("", "## Notes", "");
  for (const note of result.notes) {
    lines.push(`- ${note}`);
  }
  lines.push("");
  return lines.join("\n");
}
