/**
 * Axis contracts (M1): AxisSpec declares a semantic axis; AxisActivation
 * is one observed activation over that axis. Validation is total and
 * fail-closed: NaN/Inf, wrong cardinality, out-of-range confidence and
 * unnormalized categorical activations are rejected at construction.
 *
 * Zero activation and unknown/invalid are DIFFERENT things: a valid axis
 * may legitimately carry all-zero activations; an invalid axis carries
 * `valid=false` (ValidityMask policy) or an explicit `unknown` class
 * slot (ExplicitUnknown policy).
 */
import { type AxisId } from "./ids.js";

export type AxisKind = "Categorical" | "MultiLabel" | "Cyclic" | "ScalarBasis";
export type UnknownPolicy = "ExplicitUnknown" | "ValidityMask";

export class AxisSpecError extends Error {
  constructor(axis: AxisId, message: string) {
    super(`axis ${axis}: ${message}`);
  }
}

/** The declared shape and semantics of one output axis. */
export class AxisSpec {
  readonly cardinality: number;

  constructor(
    readonly id: AxisId,
    readonly labels: readonly string[],
    readonly kind: AxisKind,
    readonly unknownPolicy: UnknownPolicy,
    readonly units?: string,
    readonly referenceFrame?: string,
  ) {
    if (labels.length < 1) {
      throw new AxisSpecError(id, "needs at least one class");
    }
    if (new Set(labels).size !== labels.length) {
      throw new AxisSpecError(id, "duplicate class labels");
    }
    this.cardinality = labels.length;
  }

  /** Categorical and cyclic activations are distributions: they sum to 1. */
  get requiresNormalization(): boolean {
    return this.kind === "Categorical" || this.kind === "Cyclic";
  }

  label(index: number): string {
    return this.labels[index];
  }
}

export class AxisActivationError extends Error {
  constructor(axis: AxisId, message: string) {
    super(`axis ${axis}: ${message}`);
  }
}

const CONFIDENCE_TOLERANCE = 1e-6;
const SUM_TOLERANCE = 1e-4;

/**
 * One axis's activation: finite values (normally in [0,1]), a validity
 * flag, a confidence in [0,1] and the tick it was observed at. The only
 * constructor is `create` / `unknown`; both validate.
 */
export class AxisActivation {
  private constructor(
    readonly axisId: AxisId,
    readonly values: Float64Array,
    readonly valid: boolean,
    readonly confidence: number,
    readonly observedAtTick: number,
    readonly sourceIds: readonly string[],
    private readonly explicitUnknown: boolean,
  ) {}

  static create(spec: AxisSpec, values: ArrayLike<number>,
                options: {
    valid?: boolean;
    confidence?: number;
    observedAtTick: number;
    sourceIds?: readonly string[];
    explicitUnknown?: boolean;
  }): AxisActivation {
    const valid = options.valid ?? true;
    const confidence = options.confidence ?? 1.0;
    if (values.length !== spec.cardinality) {
      throw new AxisActivationError(spec.id,
        `wrong cardinality ${values.length}, expected ${spec.cardinality}`);
    }
    if (!Number.isFinite(confidence) || confidence < 0.0
        || confidence > 1.0) {
      throw new AxisActivationError(spec.id,
        `confidence ${confidence} outside [0,1]`);
    }
    const out = new Float64Array(spec.cardinality);
    let sum = 0.0;
    for (let i = 0; i < values.length; i++) {
      const value = values[i];
      if (!Number.isFinite(value)) {
        throw new AxisActivationError(spec.id,
          `non-finite activation at class ${i}`);
      }
      if (value < -CONFIDENCE_TOLERANCE || value > 1.0 + CONFIDENCE_TOLERANCE) {
        throw new AxisActivationError(spec.id,
          `activation ${value} at class ${i} outside [0,1]`);
      }
      out[i] = Math.min(1.0, Math.max(0.0, value));
      sum += out[i];
    }
    if (spec.requiresNormalization && valid
        && Math.abs(sum - 1.0) > SUM_TOLERANCE) {
      throw new AxisActivationError(spec.id,
        `categorical activations sum to ${sum}, expected 1`);
    }
    if (!Number.isSafeInteger(options.observedAtTick)
        || options.observedAtTick < 0) {
      throw new AxisActivationError(spec.id, "invalid observedAtTick");
    }
    return new AxisActivation(spec.id, out, valid, confidence,
      options.observedAtTick, options.sourceIds ?? [],
      options.explicitUnknown ?? false);
  }

  /**
   * The unknown/invalid activation for an axis. Under ValidityMask the
   * values are all zero and `valid=false`; under ExplicitUnknown the
   * declared `unknown` class slot carries the full mass and `valid`
   * stays true (the observation "we do not know" is itself a reading).
   */
  static unknown(spec: AxisSpec, observedAtTick: number,
                  reason: string): AxisActivation {
    const values = new Float64Array(spec.cardinality);
    if (spec.unknownPolicy === "ExplicitUnknown") {
      const slot = spec.labels.indexOf("unknown");
      if (slot < 0) {
        throw new AxisSpecError(spec.id,
          "ExplicitUnknown policy requires an 'unknown' class label");
      }
      values[slot] = 1.0;
      return new AxisActivation(spec.id, values, true, 0.0,
        observedAtTick, [reason], true);
    }
    return new AxisActivation(spec.id, values, false, 0.0,
      observedAtTick, [reason], true);
  }

  /** The dominant class index (argmax); -1 when nothing is active. */
  get dominant(): number {
    let best = -1;
    let bestValue = -1.0;
    for (let i = 0; i < this.values.length; i++) {
      if (this.values[i] > bestValue) {
        bestValue = this.values[i];
        best = i;
      }
    }
    return bestValue <= 0.0 ? -1 : best;
  }

  isUnknown(): boolean {
    return this.explicitUnknown || !this.valid || this.confidence <= 0.0;
  }

  value(index: number): number {
    return this.values[index];
  }
}
