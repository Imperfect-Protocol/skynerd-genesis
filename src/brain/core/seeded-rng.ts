/**
 * Seed derivation for the brain's deterministic streams. The stream
 * itself is the repository's exact PCG64 emulation (`NumpyPcg64`); this
 * helper only expands an integer seed into its (state, inc) pair via a
 * fixed SplitMix64 expansion — deterministic across runs and platforms.
 */
import { NumpyPcg64 } from "../../core/rng.js";

const MASK_64 = (1n << 64n) - 1n;

function splitMix64(state: bigint): [bigint, bigint] {
  const next = (state + 0x9e3779b97f4a7c15n) & MASK_64;
  let z = next;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK_64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK_64;
  z = (z ^ (z >> 31n)) & MASK_64;
  return [next, z];
}

/** A deterministic PCG64 stream derived from an integer seed. */
export function rngFromSeed(seed: number): NumpyPcg64 {
  if (!Number.isSafeInteger(seed)) {
    throw new Error(`seed must be a safe integer, got ${seed}`);
  }
  let cursor = BigInt.asUintN(64, BigInt(seed));
  const [afterLo, lo] = splitMix64(cursor);
  const [afterHi, hi] = splitMix64(afterLo);
  const [, inc] = splitMix64(afterHi);
  const state = (hi << 64n) | lo;
  return new NumpyPcg64(state, inc | 1n);
}
