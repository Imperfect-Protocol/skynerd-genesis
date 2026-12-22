/**
 * Shared executive-target rules for the unified tensor network.
 * Used by offline batch training, pretrain practice, and in-flight Pair
 * learning so the same problem is trained with the same target scaling.
 */
import { type TensorMap, DEFAULT_TENSOR_MAP }
  from "../tensors/tensor-map.js";
import { SURFACE_LIMITS } from "../../physics/surfaces.js";

/** Same cap as the offline unified-network recorder: stall/spin/
 *  comprehensive use 1, other scenarios use 2. */
export function executiveTargetCap(manoeuvreName: string): number {
  return manoeuvreName.includes("stall") || manoeuvreName.includes("spin")
    || manoeuvreName === "comprehensive" || manoeuvreName === "drone_attack"
    ? 1 : 2;
}

/** Normalize raw instructor lever targets to the unified executive
 *  target space, then apply the manoeuvre cap. */
export function unifiedExecutiveTarget(
  rawControls: ArrayLike<number>,
  manoeuvreName: string,
  map: TensorMap = DEFAULT_TENSOR_MAP,
): number[] {
  const cap = executiveTargetCap(manoeuvreName);
  return map.outputs.map((output, channel) => {
    const [low, high] = output.limit ?? SURFACE_LIMITS[channel] ?? [-1, 1];
    const raw = rawControls[channel] ?? 0.0;
    const normalized = 2.0 * (raw - low) / (high - low) - 1.0;
    return Math.max(-cap, Math.min(cap, normalized));
  });
}
