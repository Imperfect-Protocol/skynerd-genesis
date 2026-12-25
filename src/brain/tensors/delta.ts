/**
 * Deltifying tensor architecture.
 *
 * The brain is trained and acts on DIFFERENCES, not absolute constants.
 * Every feature is a `DeltaTerm`:
 *
 *   left(t) - right(t - lagTicks)
 *
 * which covers the three relational forms:
 *   - cross-channel at one moment:   A(t) - B(t)       (lag 0)
 *   - same-channel over time:        A(t) - A(t - lag)
 *   - cross-channel over time:       A(t) - B(t - lag)
 *
 * A `DeltaRule` is the thresholded implication `when A - B > C then
 * output K`. `DeltaRuleTensor` evaluates a bank of such rules into a
 * regular `TensorFrame`, so the rest of the brain consumes differences
 * through the same named-axis contract as every other tensor.
 *
 * Delta groups separate the two jobs: `goal` deltas (actual - desired)
 * say WHAT still needs to happen; `internal` deltas (system-vs-system
 * and temporal) say HOW the system is moving.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
} from "../core/ids.js";
import { type SimTick, assertTick } from "../core/sim-time.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { assembleFrame, confidenceSpec } from "./common.js";

export type DeltaTermGroup = "internal" | "goal";

export interface DeltaTermSpec {
  /** Stable feature name, e.g. `pitch-bank` or `altitude-altitude@1`. */
  readonly id: string;
  readonly left: string;
  readonly right: string;
  /** Right-hand channel is read from this many ticks earlier (0 = now). */
  readonly lagTicks: number;
  /** Internal system difference vs difference from a desired/goal channel. */
  readonly group?: DeltaTermGroup;
}

export interface DeltaRuleSpec {
  readonly id: string;
  /** Term whose value is compared with the threshold. */
  readonly termId: string;
  /** C in `when A - B > C then output K`. */
  readonly threshold: number;
  /** K: the output class emitted when the rule fires. */
  readonly output: string;
  /** Softness of the activation ramp around C (default 0.05). */
  readonly softness?: number;
}

export type ChannelSnapshot = Readonly<Record<string, number | null | undefined>>;

interface HistoryFrame {
  readonly tick: number;
  readonly channels: ChannelSnapshot;
}

function termIdOf(left: string, right: string, lagTicks: number): string {
  return lagTicks === 0 ? `${left}-${right}` : `${left}-${right}@${lagTicks}`;
}

/** Same-time cross-channel deltas A(t) - B(t), each unordered pair once. */
export function crossChannelTerms(channels: readonly string[]): DeltaTermSpec[] {
  const terms: DeltaTermSpec[] = [];
  for (let left = 0; left < channels.length; left++) {
    for (let right = left + 1; right < channels.length; right++) {
      terms.push({
        id: termIdOf(channels[left], channels[right], 0),
        left: channels[left], right: channels[right], lagTicks: 0,
      });
    }
  }
  return terms;
}

/** Same-channel temporal deltas A(t) - A(t - lagTicks). */
export function temporalTerms(channels: readonly string[],
                               lagTicks: number = 1): DeltaTermSpec[] {
  return channels.map((channel) => ({
    id: termIdOf(channel, channel, lagTicks),
    left: channel, right: channel, lagTicks,
  }));
}

/** Cross-channel temporal deltas A(t) - B(t - lagTicks). */
export function temporalCrossTerms(left: readonly string[],
                                   right: readonly string[],
                                   lagTicks: number = 1): DeltaTermSpec[] {
  const terms: DeltaTermSpec[] = [];
  for (const a of left) {
    for (const b of right) {
      terms.push({
        id: termIdOf(a, b, lagTicks),
        left: a, right: b, lagTicks,
      });
    }
  }
  return terms;
}

/** Explicit cross-time pairs A(t) - B(t - lagTicks). */
export function temporalPairTerms(
  pairs: readonly (readonly [string, string])[],
  lagTicks: number = 1,
): DeltaTermSpec[] {
  return pairs.map(([left, right]) => ({
    id: termIdOf(left, right, lagTicks),
    left, right, lagTicks,
  }));
}

/** Deltas from desired parameters: actual(t) - goal(t). */
export function goalDeltaTerms(
  actual: readonly string[],
  goal: readonly string[],
): DeltaTermSpec[] {
  if (actual.length !== goal.length) {
    throw new Error("delta-terms: actual and goal lists must match");
  }
  return actual.map((left, index) => ({
    id: termIdOf(left, goal[index], 0),
    left, right: goal[index], lagTicks: 0, group: "goal" as const,
  }));
}

/** Temporal changes of the desired parameters themselves. */
export function temporalGoalTerms(
  goalChannels: readonly string[],
  lagTicks: number = 1,
): DeltaTermSpec[] {
  return goalChannels.map((channel) => ({
    id: termIdOf(channel, channel, lagTicks),
    left: channel, right: channel, lagTicks, group: "goal" as const,
  }));
}

function finiteOrNull(value: number | null | undefined): number | null {
  return value === null || value === undefined || !Number.isFinite(value)
    ? null : value;
}

/** One observation of the deltifier: named deltas and rule firings. */
export class DeltaObservation {
  constructor(
    readonly tick: SimTick,
    private readonly values: ReadonlyMap<string, number | null>,
    private readonly rules: readonly DeltaRuleSpec[],
  ) {}

  /** Delta value, or null when either side is missing/invalid. */
  value(termId: string): number | null {
    return this.values.get(termId) ?? null;
  }

  has(termId: string): boolean {
    return this.values.get(termId) !== null
      && this.values.has(termId);
  }

  /** True/false when evidence exists, null when the delta is unknown. */
  fires(rule: DeltaRuleSpec): boolean | null {
    const delta = this.value(rule.termId);
    return delta === null ? null : delta > rule.threshold;
  }

  /** Output K of the first firing rule, else null. */
  output(): string | null {
    for (const rule of this.rules) {
      if (this.fires(rule) === true) {
        return rule.output;
      }
    }
    return null;
  }

  /** Ordered numeric vector; unknown deltas are 0 (validity tracked by has). */
  vector(terms: readonly DeltaTermSpec[]): number[] {
    return terms.map((term) => this.value(term.id) ?? 0.0);
  }
}

/**
 * Maintains a short per-channel history and evaluates every configured
 * delta term on each observation. The same instance must observe every
 * tick in order; a gap makes temporal terms explicitly unknown.
 */
export class Deltifier {
  private history: HistoryFrame[] = [];
  readonly maxLagTicks: number;

  constructor(readonly terms: readonly DeltaTermSpec[],
              readonly rules: readonly DeltaRuleSpec[] = []) {
    this.maxLagTicks = terms.reduce((max, term) =>
      Math.max(max, term.lagTicks), 0);
  }

  reset(): void {
    this.history = [];
  }

  observe(tick: SimTick, channels: ChannelSnapshot): DeltaObservation {
    assertTick(tick);
    const current: HistoryFrame = { tick, channels };
    // Replace a repeated observation of the same tick instead of duplicating.
    if (this.history.length > 0
        && this.history[this.history.length - 1].tick === tick) {
      this.history[this.history.length - 1] = current;
    } else {
      this.history.push(current);
    }
    while (this.history.length > this.maxLagTicks + 1) {
      this.history.shift();
    }
    const at = (lagTicks: number): HistoryFrame | null => {
      const wanted = tick - lagTicks;
      for (let index = this.history.length - 1; index >= 0; index--) {
        if (this.history[index].tick === wanted) {
          return this.history[index];
        }
      }
      return null;
    };
    const values = new Map<string, number | null>();
    for (const term of this.terms) {
      const left = finiteOrNull(current.channels[term.left]);
      const rightFrame = at(term.lagTicks);
      const right = rightFrame === null ? null
        : finiteOrNull(rightFrame.channels[term.right]);
      values.set(term.id, left === null || right === null
        ? null : left - right);
    }
    return new DeltaObservation(tick, values, this.rules);
  }
}

function sigmoid(value: number): number {
  if (value >= 0.0) {
    return 1.0 / (1.0 + Math.exp(-value));
  }
  const exp = Math.exp(value);
  return exp / (1.0 + exp);
}

/**
 * A regular brain tensor whose output axis is a multi-label bank of
 * thresholded delta rules: `A - B > C -> K`. Inputs are raw channel
 * differences (never absolute constants); one activation per rule K.
 */
export class DeltaRuleTensor {
  readonly spec: TensorSpec;
  readonly rulesAxis: AxisSpec;
  readonly confidence: AxisSpec;
  readonly deltifier: Deltifier;

  constructor(
    readonly channels: readonly string[],
    readonly terms: readonly DeltaTermSpec[],
    readonly rules: readonly DeltaRuleSpec[],
    readonly tensorName: string = "TemporalTensor",
  ) {
    const termIds = new Set(terms.map((term) => term.id));
    for (const rule of rules) {
      if (!termIds.has(rule.termId)) {
        throw new Error(`delta-tensor: unknown term ${rule.termId}`);
      }
    }
    this.deltifier = new Deltifier(terms, rules);
    this.rulesAxis = new AxisSpec(axisId("DeltaRules"),
      rules.map((rule) => `${rule.id}:${rule.output}`), "MultiLabel",
      "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(tensorId(this.tensorName),
      channels.map((channel) =>
        new AxisRef(tensorId("SensorFrame"), axisId(channel))),
      [this.rulesAxis, this.confidence],
      "Encoder", modelVersion("delta-rules-v1"));
  }

  observeValues(tick: SimTick, channels: ChannelSnapshot,
                id: FrameId): TensorFrame {
    const observation = this.deltifier.observe(tick, channels);
    const values = new Float64Array(this.rules.length);
    let known = 0;
    for (let index = 0; index < this.rules.length; index++) {
      const rule = this.rules[index];
      const delta = observation.value(rule.termId);
      if (delta !== null) {
        known += 1;
        const softness = rule.softness ?? 0.05;
        values[index] = sigmoid((delta - rule.threshold) / softness);
      }
    }
    const activations = new Map<AxisId, AxisActivation>();
    activations.set(this.rulesAxis.id, AxisActivation.create(
      this.rulesAxis, values, {
        observedAtTick: tick,
        confidence: this.rules.length === 0 ? 0.0
          : known / this.rules.length,
        sourceIds: ["derived:delta-rules"],
      }));
    const confidenceValues = new Float64Array(4);
    const classIndex = known === this.rules.length ? 3
      : known === 0 ? 0 : known * 2 >= this.rules.length ? 2 : 1;
    confidenceValues[classIndex] = 1.0;
    activations.set(this.confidence.id, AxisActivation.create(
      this.confidence, confidenceValues, {
        observedAtTick: tick,
        confidence: this.rules.length === 0 ? 0.0
          : known / this.rules.length,
        sourceIds: ["derived:delta-rules"],
      }));
    return assembleFrame(this.spec, frameId(`${id}:delta`), tick, activations);
  }

  observe(frame: SensorFrame, id: FrameId): TensorFrame {
    const channels: Record<string, number | null> = {};
    for (const name of this.channels) {
      const reading = frame.get(name);
      channels[name] = reading !== undefined && reading.valid
        ? reading.value : null;
    }
    return this.observeValues(frame.tick, channels, id);
  }
}
