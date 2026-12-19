/**
 * Axis encoding (M3): soft overlapping scalar membership, cyclic sector
 * encoding across the 0/2pi boundary, multi-label scores and confidence.
 * All thresholds/centres come from the profile — nothing physical is
 * hard-coded here.
 */

/**
 * Piecewise-linear triangular membership across ascending class centres:
 * between two neighbours both classes activate proportionally; outside
 * the range the end class carries the full mass (clamp).
 */
export function softScalar(value: number, centres: readonly number[]): Float64Array {
  const n = centres.length;
  const out = new Float64Array(n);
  if (value <= centres[0]) {
    out[0] = 1.0;
    return out;
  }
  if (value >= centres[n - 1]) {
    out[n - 1] = 1.0;
    return out;
  }
  for (let i = 0; i < n - 1; i++) {
    if (value <= centres[i + 1]) {
      const t = (value - centres[i]) / (centres[i + 1] - centres[i]);
      out[i] = 1.0 - t;
      out[i + 1] = t;
      return out;
    }
  }
  out[n - 1] = 1.0;
  return out;
}

/**
 * Soft scalar encoding with an explicit trailing `unknown` slot: the
 * physical classes share all the mass (as softScalar) and the unknown
 * slot stays 0 while evidence is valid.
 */
export function softScalarWithUnknown(value: number, centres: readonly number[],
                                     unknownSlot: number): Float64Array {
  const physical = softScalar(value, centres);
  const out = new Float64Array(physical.length + 1);
  let offset = 0;
  for (let i = 0; i < out.length; i++) {
    if (i === unknownSlot) {
      continue;
    }
    out[i] = physical[offset];
    offset += 1;
  }
  return out;
}

/**
 * Cyclic sector encoding: `count` sectors with centres at i*(2pi/count).
 * Linear interpolation between adjacent sector centres WRAPS across the
 * boundary, so 359 degrees and 1 degree are close neighbours.
 */
export function cyclicSectors(angleRad: number, count: number): Float64Array {
  const width = (2.0 * Math.PI) / count;
  let angle = angleRad % (2.0 * Math.PI);
  if (angle < 0.0) {
    angle += 2.0 * Math.PI;
  }
  const position = angle / width;
  const lower = Math.floor(position) % count;
  const fraction = position - Math.floor(position);
  const out = new Float64Array(count);
  out[lower] = 1.0 - fraction;
  out[(lower + 1) % count] = fraction;
  return out;
}

/** One-hot categorical vector (index clamped into range). */
export function oneHot(index: number, count: number): Float64Array {
  const out = new Float64Array(count);
  if (index >= 0 && index < count) {
    out[index] = 1.0;
  }
  return out;
}

/** Multi-label scores: independent, clamped to [0,1], NOT normalized. */
export function multiLabel(scores: readonly number[]): Float64Array {
  return Float64Array.from(scores,
    (score) => Math.min(1.0, Math.max(0.0, score)));
}

/** Confidence class index (0 unavailable, 1 low, 2 medium, 3 high). */
export function confidenceClass(validCore: number, totalCore: number): number {
  if (totalCore <= 0 || validCore <= 0) {
    return 0;
  }
  const fraction = validCore / totalCore;
  if (fraction >= 1.0) {
    return 3;
  }
  return fraction >= 0.5 ? 2 : 1;
}

/** The scalar confidence in [0,1] accompanying a confidence class. */
export function confidenceValue(cls: number): number {
  return cls === 3 ? 1.0 : cls === 2 ? 0.65 : cls === 1 ? 0.3 : 0.0;
}
