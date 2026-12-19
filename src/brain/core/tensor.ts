/**
 * Tensor contracts (M1): a TensorSpec declares a tensor's named input
 * and output axes, preserving the project's `A x B -> C x D` notation —
 * input axes before the arrow, output axes after it, and the arrow is
 * never an inverse, transpose or flattening. A TensorFrame is one
 * produced observation; it is validated against the spec that produced
 * it and carries the model version that makes replay reproducible.
 */
import { type AxisId, type AxisRefId, type TensorId, type FrameId,
  type ModelVersion, axisRefId } from "./ids.js";
import { AxisSpec, AxisActivation } from "./axis.js";
import { assertTick, type SimTick } from "./sim-time.js";

export type ModelKind = "Encoder" | "FactorisedMap" | "SparseAssociativeMap";

export class TensorSpecError extends Error {
  constructor(tensor: TensorId, message: string) {
    super(`tensor ${tensor}: ${message}`);
  }
}

/** A reference to an input axis of another (or the same) tensor. */
export class AxisRef {
  readonly id: AxisRefId;
  constructor(readonly tensor: TensorId, readonly axis: AxisId) {
    this.id = axisRefId(`${tensor}.${axis}`);
  }
}

/** The declared shape and semantics of one tensor. */
export class TensorSpec {
  constructor(
    readonly tensorId: TensorId,
    readonly inputAxes: readonly AxisRef[],
    readonly outputAxes: readonly AxisSpec[],
    readonly modelKind: ModelKind,
    readonly version: ModelVersion,
    readonly configVersion: string = "",
  ) {
    if (inputAxes.length === 0 && modelKind !== "Encoder") {
      throw new TensorSpecError(tensorId,
        "non-encoder tensors declare at least one input axis");
    }
    if (outputAxes.length === 0) {
      throw new TensorSpecError(tensorId, "needs at least one output axis");
    }
  }

  /** The canonical `A x B -> C x D` notation (named, ordered, unflattened). */
  get shapeNotation(): string {
    const inputs = this.inputAxes.map((ref) => ref.axis).join(" x ");
    const outputs = this.outputAxes.map((spec) => spec.id).join(" x ");
    return `${inputs} -> ${outputs}`;
  }

  outputSpec(axis: AxisId): AxisSpec {
    const spec = this.outputAxes.find((candidate) => candidate.id === axis);
    if (spec === undefined) {
      throw new TensorSpecError(this.tensorId, `undeclared output axis ${axis}`);
    }
    return spec;
  }

  /**
   * Validate that the declared runtime inputs are present in the
   * available input set (ids like `SensorFrame.pitch`). Returns the
   * missing declared inputs.
   */
  missingInputs(available: ReadonlySet<string>): readonly AxisRef[] {
    return this.inputAxes.filter((ref) => !available.has(ref.id));
  }

  /** Whether the frame carries exactly the declared output axes. */
  acceptsFrameAxes(axisIds: readonly AxisId[]): boolean {
    if (axisIds.length !== this.outputAxes.length) {
      return false;
    }
    return this.outputAxes.every((spec, i) => spec.id === axisIds[i]);
  }
}

export class TensorFrameError extends Error {
  constructor(tensor: TensorId, message: string) {
    super(`frame of ${tensor}: ${message}`);
  }
}

/**
 * One tensor's produced observation: ordered axis activations, stamped
 * with the frame id, sim tick, tensor id and model version. Construction
 * validates against the owning spec (axis order, cardinality handled by
 * AxisActivation, tick sanity).
 */
export class TensorFrame {
  readonly axes: ReadonlyMap<AxisId, AxisActivation>;
  readonly axisOrder: readonly AxisId[];

  private constructor(
    readonly spec: TensorSpec,
    readonly frameId: FrameId,
    readonly simTick: SimTick,
    axes: ReadonlyMap<AxisId, AxisActivation>,
  ) {
    assertTick(simTick);
    this.axes = axes;
    this.axisOrder = [...axes.keys()];
    if (!spec.acceptsFrameAxes(this.axisOrder)) {
      throw new TensorFrameError(spec.tensorId,
        `axes ${this.axisOrder.join(",")} do not match declared `
        + `${spec.shapeNotation}`);
    }
    for (const [axisId, activation] of axes) {
      if (activation.axisId !== axisId) {
        throw new TensorFrameError(spec.tensorId,
          `activation of ${axisId} carries axis id ${activation.axisId}`);
      }
      if (activation.observedAtTick > simTick) {
        throw new TensorFrameError(spec.tensorId,
          `axis ${axisId} observed in the future `
          + `(${activation.observedAtTick} > ${simTick})`);
      }
    }
  }

  static create(spec: TensorSpec, frameId: FrameId, simTick: SimTick,
                axes: ReadonlyMap<AxisId, AxisActivation>): TensorFrame {
    return new TensorFrame(spec, frameId, simTick, axes);
  }

  activation(axis: AxisId): AxisActivation {
    const activation = this.axes.get(axis);
    if (activation === undefined) {
      throw new TensorFrameError(this.spec.tensorId, `missing axis ${axis}`);
    }
    return activation;
  }
}
