/**
 * Preloaded trained weights store.
 *
 * `weights/<lesson>-pattern-policy.csv` files are canonical. Node loads
 * them synchronously from the repository (headless tests/tools); the
 * browser preloads all trained lessons before the boot dialog or Flight
 * School starts. Boot pretraining restores each lesson's snapshot and
 * continues training on top of it.
 */
import {
  parsePatternPolicyCsv, type PatternPolicyCsvCheckpoint,
} from "../brain/learning/pattern-policy-csv.js";
import {
  parseUnifiedNetworkCsv, type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";

export type LessonWeightsCheckpoint = PatternPolicyCsvCheckpoint;

export const TRAINED_LESSON_FILES = {
  takeoff: "takeoff-pattern-policy.csv",
  level_cruise: "level-cruise-pattern-policy.csv",
  climb_to_5000: "climb-to-5000-pattern-policy.csv",
  descend_to_1000: "descend-to-1000-pattern-policy.csv",
  turn_left_180: "turn-left-180-pattern-policy.csv",
  turn_right_180: "turn-right-180-pattern-policy.csv",
  steep_turn_left_180: "steep-turn-left-180-pattern-policy.csv",
  steep_turn_right_180: "steep-turn-right-180-pattern-policy.csv",
  climbing_turn_left_180: "climbing-turn-left-180-pattern-policy.csv",
  climbing_turn_right_180: "climbing-turn-right-180-pattern-policy.csv",
  descending_turn_left_180: "descending-turn-left-180-pattern-policy.csv",
  descending_turn_right_180: "descending-turn-right-180-pattern-policy.csv",
  steep_climbing_turn_left_180:
    "steep-climbing-turn-left-180-pattern-policy.csv",
  steep_climbing_turn_right_180:
    "steep-climbing-turn-right-180-pattern-policy.csv",
  steep_descending_turn_left_180:
    "steep-descending-turn-left-180-pattern-policy.csv",
  steep_descending_turn_right_180:
    "steep-descending-turn-right-180-pattern-policy.csv",
  stall_recovery: "stall-recovery-pattern-policy.csv",
  spin_recovery_left: "spin-recovery-left-pattern-policy.csv",
  spin_recovery_right: "spin-recovery-right-pattern-policy.csv",
  comprehensive: "comprehensive-pattern-policy.csv",
} as const;

export type TrainedLessonName = keyof typeof TRAINED_LESSON_FILES;

export const EXTRA_WEIGHT_FILES = {
  intuition_gate: "spin-left-intuition-gate.csv",
} as const;

export const UNIFIED_NETWORK_FILE = "unified-tensor-network.csv";

const cache = new Map<string, LessonWeightsCheckpoint | null>();
const loaded = new Set<string>();
let unifiedCache: UnifiedNetworkSnapshot | null | undefined;
let unifiedLoaded = false;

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
}

function weightsRelativePath(lessonName: string): string | null {
  const file = (TRAINED_LESSON_FILES as Record<string, string>)[lessonName]
    ?? (EXTRA_WEIGHT_FILES as Record<string, string>)[lessonName];
  return file === undefined ? null : `../../../weights/${file}`;
}

export function lessonWeightsUrl(lessonName: string): string | null {
  const path = weightsRelativePath(lessonName);
  return path === null ? null : new URL(path, import.meta.url).href;
}

export function parseLessonWeightsCsv(
  text: string,
): LessonWeightsCheckpoint | null {
  try {
    return parsePatternPolicyCsv(text);
  } catch {
    return null;
  }
}

export function setLessonWeights(
  lessonName: string,
  checkpoint: LessonWeightsCheckpoint | null,
): void {
  cache.set(lessonName, checkpoint);
  loaded.add(lessonName);
}

function readNodeWeightsText(lessonName: string): string | null {
  const relative = weightsRelativePath(lessonName);
  if (relative === null) {
    return null;
  }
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

/** Synchronous load: Node reads the CSV file; browser returns the
 *  preloaded cache (call preloadLessonWeights first). */
export function getLessonWeights(
  lessonName: string,
): LessonWeightsCheckpoint | null {
  if (loaded.has(lessonName)) {
    return cache.get(lessonName) ?? null;
  }
  const text = readNodeWeightsText(lessonName);
  if (text === null) {
    return null;
  }
  const checkpoint = parseLessonWeightsCsv(text);
  cache.set(lessonName, checkpoint);
  loaded.add(lessonName);
  return checkpoint;
}

export function getTrainedLessonWeights():
  Record<string, LessonWeightsCheckpoint | null> {
  const result: Record<string, LessonWeightsCheckpoint | null> = {};
  for (const lessonName of Object.keys(TRAINED_LESSON_FILES)) {
    result[lessonName] = getLessonWeights(lessonName);
  }
  return result;
}

export function getTakeoffWeights(): LessonWeightsCheckpoint | null {
  return getLessonWeights("takeoff");
}

export function getIntuitionGateWeights(): LessonWeightsCheckpoint | null {
  return getLessonWeights("intuition_gate");
}

/** Browser/startup preload for every trained lesson. Safe to repeat. */
export async function preloadLessonWeights(): Promise<void> {
  if (typeof fetch !== "function") {
    return;
  }
  const names = [...Object.keys(TRAINED_LESSON_FILES),
    ...Object.keys(EXTRA_WEIGHT_FILES)];
  await Promise.all(names.map(async (lesson) => {
    if (loaded.has(lesson)) {
      return;
    }
    const url = lessonWeightsUrl(lesson);
    if (url === null) {
      return;
    }
    try {
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) {
        cache.set(lesson, null);
        loaded.add(lesson);
        return;
      }
      cache.set(lesson, parseLessonWeightsCsv(await response.text()));
      loaded.add(lesson);
    } catch {
      // Leave unloaded so a later call/attempt can retry.
    }
  }));
  if (!unifiedLoaded) {
    try {
      const url = new URL(`../../../weights/${UNIFIED_NETWORK_FILE}`,
        import.meta.url).href;
      const response = await fetch(url, { cache: "no-store" });
      if (response.ok) {
        unifiedCache = parseUnifiedNetworkCsv(await response.text());
        unifiedLoaded = true;
      }
    } catch {
      // Leave unloaded so a later call/attempt can retry.
    }
  }
}

export async function preloadTakeoffWeights():
  Promise<LessonWeightsCheckpoint | null> {
  await preloadLessonWeights();
  return getLessonWeights("takeoff");
}
