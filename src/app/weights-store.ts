/**
 * Preloaded unified-network weights store.
 *
 * `weights/unified-tensor-network.csv` is canonical. Node loads it
 * synchronously from the repository (headless tests/tools); the browser
 * preloads it before the boot dialog or Flight School starts.
 */
import {
  parseUnifiedNetworkCsv, type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import { ServoPolicy, type BrainSnapshot } from "../learning/servo-tensor.js";
import { NumpyPcg64 } from "../core/rng.js";
import { RNG0_INC, RNG0_STATE } from "../learning/school.js";

export const UNIFIED_NETWORK_FILE = "unified-tensor-network.csv";

let unifiedCache: UnifiedNetworkSnapshot | null | undefined;
let unifiedLoaded = false;
let baselineCache: BrainSnapshot | null = null;

function readNodeText(relative: string): string | null {
  const proc = (globalThis as unknown as {
    process?: { getBuiltinModule?: (id: string) => unknown };
  }).process;
  if (proc?.getBuiltinModule === undefined) {
    return null;
  }
  try {
    const fs = proc.getBuiltinModule("node:fs") as {
      readFileSync(path: URL, encoding: string): string;
    };
    return fs.readFileSync(new URL(relative, import.meta.url), "utf8");
  } catch {
    return null;
  }
}

export function getUnifiedNetwork(): UnifiedNetworkSnapshot | null {
  if (unifiedLoaded) {
    return unifiedCache ?? null;
  }
  const text = readNodeText(`../../../weights/${UNIFIED_NETWORK_FILE}`);
  if (text === null) {
    return null;
  }
  try {
    unifiedCache = parseUnifiedNetworkCsv(text);
  } catch {
    unifiedCache = null;
  }
  unifiedLoaded = true;
  return unifiedCache;
}

export function setUnifiedNetwork(snapshot: UnifiedNetworkSnapshot | null): void {
  unifiedCache = snapshot;
  unifiedLoaded = true;
  baselineCache = null;
}

/** Deterministic fingerprint of the trained weights file: sampled weights
 *  and metadata mixed into a 32-bit hash. It seeds the AI baseline
 *  ServoPolicy priors so every student starts from a brain derived from
 *  the same trained weights file without touching the CSV. */
function trainedWeightFingerprint(snapshot: UnifiedNetworkSnapshot): number {
  let hash = 2166136261;
  const mix = (value: number): void => {
    const n = Math.round(value * 1e6) | 0;
    hash ^= n & 0xff;
    hash = Math.imul(hash, 16777619);
    hash ^= (n >>> 8) & 0xff;
    hash = Math.imul(hash, 16777619);
    hash ^= (n >>> 16) & 0xff;
    hash = Math.imul(hash, 16777619);
    hash ^= (n >>> 24) & 0xff;
    hash = Math.imul(hash, 16777619);
  };
  mix(snapshot.trainingSeed);
  mix(snapshot.manoeuvreNames.length);
  mix(snapshot.featureCount);
  const firstMission = snapshot.executiveWeights[0] ?? [];
  for (const element of firstMission.slice(0, 4)) {
    if (element === null) {
      continue;
    }
    for (const output of element.slice(0, 4)) {
      for (const value of output.slice(0, 32)) {
        mix(value);
      }
    }
  }
  for (const row of snapshot.interoceptiveWeights.slice(0, 4)) {
    for (const value of row.slice(0, 32)) {
      mix(value);
    }
  }
  for (const row of snapshot.intuitionWeights.slice(0, 4)) {
    for (const value of row.slice(0, 32)) {
      mix(value);
    }
  }
  return hash >>> 0;
}

/** The AI baseline brain used by in-flight `AI` and as every student's
 *  starting weights: a ServoPolicy whose priors are seeded from the
 *  loaded trained-weights checkpoint (file fingerprint + training seed).
 *  Returns a fresh independent policy each call. */
export function getAiBaselinePolicy(): ServoPolicy {
  const unified = getUnifiedNetwork();
  const policy = new ServoPolicy();
  const fingerprint = unified === null ? 0 : trainedWeightFingerprint(unified);
  const seed = RNG0_STATE
    + BigInt(unified?.trainingSeed ?? 0) * 0x9e3779b97f4a7c15n
    + BigInt(fingerprint);
  policy.installPriors(0, new NumpyPcg64(seed, RNG0_INC));
  return policy;
}

export function getAiBaselineSnapshot(): BrainSnapshot {
  if (baselineCache === null) {
    baselineCache = getAiBaselinePolicy().snapshot();
  }
  const policy = new ServoPolicy();
  policy.restore(baselineCache);
  return policy.snapshot();
}

/** Browser/startup preload for the unified network. Safe to repeat. */
export async function preloadUnifiedNetwork(): Promise<void> {
  if (typeof fetch !== "function" || unifiedLoaded) {
    return;
  }
  try {
    const url = new URL(`../../../weights/${UNIFIED_NETWORK_FILE}`,
      import.meta.url).href;
    const response = await fetch(url, { cache: "no-store" });
    if (response.ok) {
      unifiedCache = parseUnifiedNetworkCsv(await response.text());
      unifiedLoaded = true;
      baselineCache = null;
    }
  } catch {
    // Leave unloaded so a later call/attempt can retry.
  }
}
