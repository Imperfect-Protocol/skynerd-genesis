/**
 * Flare component records streamed from the Flare Renderer Worker to the
 * GPU. Each component is encoded as 12 IEEE half-floats (24 bytes):
 *   centerX, centerY, radiusX, radiusY,
 *   colorR, colorG, colorB, colorA,
 *   kind, rotation, param1, param2
 * kind: 0 soft disc, 1 hollow disc, 2 ring, 3 streak.
 */
import {
  FLARE_COMPONENT_BYTES, FLARE_COMPONENT_HALVES,
  FLARE_COMPONENT_PAYLOAD_BYTES, FLARE_MAX_COMPONENTS,
} from "../../imperfect-graphics/src/core/flare-texture.js";

export {
  FLARE_COMPONENT_BYTES, FLARE_COMPONENT_HALVES,
  FLARE_COMPONENT_PAYLOAD_BYTES, FLARE_MAX_COMPONENTS,
};

export interface FlareComponent {
  readonly centerX: number;
  readonly centerY: number;
  readonly radiusX: number;
  readonly radiusY: number;
  readonly colorR: number;
  readonly colorG: number;
  readonly colorB: number;
  readonly colorA: number;
  readonly kind: 0 | 1 | 2 | 3;
  readonly rotation: number;
  readonly param1: number;
  readonly param2: number;
}

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

/** Convert a float32 to an IEEE 754 half-float bit pattern. */
export function f32ToHalf(value: number): number {
  _f32[0] = value;
  const x = _u32[0]!;
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) {
      return sign;
    }
    mant = (mant | 0x00800000) >> (1 - exp);
    return sign | ((mant + 0x00001000) >> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  const rounded = mant + 0x00001000;
  if (rounded & 0x00800000) {
    exp += 1;
    if (exp >= 31) {
      return sign | 0x7c00;
    }
    return sign | (exp << 10);
  }
  return sign | (exp << 10) | (rounded >> 13);
}

/** Encode components into the fixed half-float payload; returns count. */
export function encodeFlareComponents(
  components: readonly FlareComponent[],
  out: Uint8Array,
): number {
  const count = Math.min(components.length, FLARE_MAX_COMPONENTS);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < count; i++) {
    const c = components[i]!;
    const base = i * FLARE_COMPONENT_BYTES;
    const values = [
      c.centerX, c.centerY, c.radiusX, c.radiusY,
      c.colorR, c.colorG, c.colorB, c.colorA,
      c.kind, c.rotation, c.param1, c.param2,
    ];
    for (let j = 0; j < values.length; j++) {
      view.setUint16(base + j * 2, f32ToHalf(values[j]!), true);
    }
  }
  return count;
}
