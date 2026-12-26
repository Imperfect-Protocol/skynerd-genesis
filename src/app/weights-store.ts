/**
 * Preloaded unified-network weights store.
 *
 * `weights/unified-tensor-network.csv` is canonical. Node loads it
 * synchronously from the repository (headless tests/tools); the browser
 * preloads it before the boot dialog or Flight School starts.
 */
import {
  cloneUnifiedSnapshot, parseUnifiedNetworkCsv,
  type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";

export const UNIFIED_NETWORK_FILE = "unified-tensor-network.csv";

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

/** COPY WHOLE MODEL: the AI baseline is a fresh whole-model deep copy of
 *  the loaded CSV checkpoint (every field, every weight/bias bank). It
 *  is never a fingerprint-derived prior or a different model type. */
export function getAiBaselineSnapshot(): UnifiedNetworkSnapshot | null {
  const loaded = getUnifiedNetwork();
  return loaded === null ? null : cloneUnifiedSnapshot(loaded);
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
    }
  } catch {
    // Leave unloaded so a later call/attempt can retry.
  }
}
