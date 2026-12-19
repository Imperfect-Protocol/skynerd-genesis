/**
 * Shared tensor-building helpers (M3): confidence axis and ordered frame
 * assembly (axes always land in the declared output order).
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, TensorFrame } from "../core/tensor.js";
import { type AxisId, type FrameId } from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { oneHot, confidenceClass, confidenceValue } from "./encoding.js";

export const CONFIDENCE_LABELS = [
  "unavailable", "low", "medium", "high",
] as const;

export function confidenceSpec(id: AxisId): AxisSpec {
  return new AxisSpec(id, CONFIDENCE_LABELS, "Categorical", "ValidityMask");
}

/** A confidence activation for `validCore` of `totalCore` core channels. */
export function confidenceActivation(spec: AxisSpec, validCore: number,
                                     totalCore: number, tick: SimTick,
                                     sourceIds: readonly string[]): AxisActivation {
  const cls = confidenceClass(validCore, totalCore);
  return AxisActivation.create(spec, oneHot(cls, 4), {
    valid: true,
    confidence: confidenceValue(cls),
    observedAtTick: tick,
    sourceIds,
  });
}

/** Build a frame with its axes in the spec's declared output order. */
export function assembleFrame(spec: TensorSpec, frameId: FrameId,
                              tick: SimTick,
                              activations: ReadonlyMap<AxisId, AxisActivation>): TensorFrame {
  const ordered = new Map<AxisId, AxisActivation>();
  for (const axisSpec of spec.outputAxes) {
    const activation = activations.get(axisSpec.id);
    if (activation === undefined) {
      throw new Error(`tensor ${spec.tensorId}: missing activation for `
        + `${axisSpec.id}`);
    }
    ordered.set(axisSpec.id, activation);
  }
  return TensorFrame.create(spec, frameId, tick, ordered);
}

/** Unknown activation for a spec's output axis, under its policy. */
export function unknownActivation(spec: AxisSpec, tick: SimTick,
                                  reason: string): AxisActivation {
  return AxisActivation.unknown(spec, tick, `unknown:${reason}`);
}
