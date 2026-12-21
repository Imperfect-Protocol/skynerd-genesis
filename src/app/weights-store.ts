/**
 * Preloaded trained weights store.
 *
 * `weights/takeoff-pattern-policy.csv` is the canonical file. Node
 * loads it synchronously from the repository (headless tests/tools);
 * the browser preloads it before the boot dialog or Flight School
 * starts. Boot pretraining restores this snapshot into the takeoff
 * lesson head and continues training on top of it.
 */
import {
  parsePatternPolicyCsv, type PatternPolicyCsvCheckpoint,
} from "../brain/learning/pattern-policy-csv.js";

export type TakeoffWeightsCheckpoint = PatternPolicyCsvCheckpoint;

const WEIGHTS_RELATIVE_PATH = "../../../weights/takeoff-pattern-policy.csv";

let cached: TakeoffWeightsCheckpoint | null = null;
let loaded = false;

export function takeoffWeightsUrl(): string {
  return new URL(WEIGHTS_RELATIVE_PATH, import.meta.url).href;
}

export function parseTakeoffWeightsCsv(
  text: string,
): TakeoffWeightsCheckpoint | null {
  try {
    return parsePatternPolicyCsv(text);
  } catch {
    return null;
  }
}

export function setTakeoffWeights(
  checkpoint: TakeoffWeightsCheckpoint | null,
): void {
  cached = checkpoint;
  loaded = true;
}

function readNodeWeightsText(): string | null {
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
    return fs.readFileSync(
      new URL(WEIGHTS_RELATIVE_PATH, import.meta.url), "utf8");
  } catch {
    return null;
  }
}

/** Synchronous load: Node reads the CSV file; browser returns the
 *  preloaded cache (call preloadTakeoffWeights first). */
export function getTakeoffWeights(): TakeoffWeightsCheckpoint | null {
  if (loaded) {
    return cached;
  }
  const text = readNodeWeightsText();
  if (text === null) {
    return null;
  }
  cached = parseTakeoffWeightsCsv(text);
  loaded = true;
  return cached;
}

/** Browser/startup preload. Safe to call repeatedly. */
export async function preloadTakeoffWeights():
  Promise<TakeoffWeightsCheckpoint | null> {
  const existing = getTakeoffWeights();
  if (existing !== null) {
    return existing;
  }
  if (typeof fetch !== "function") {
    return null;
  }
  try {
    const response = await fetch(takeoffWeightsUrl(), { cache: "no-store" });
    if (!response.ok) {
      return null;
    }
    cached = parseTakeoffWeightsCsv(await response.text());
    loaded = true;
    return cached;
  } catch {
    return null;
  }
}
