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

/** Browser/startup preload for the unified network. Safe to repeat;
 *  throws a descriptive error when the weights cannot be loaded so boot
 *  can keep the splash up and show the failure explicitly. */
export async function preloadUnifiedNetwork(): Promise<void> {
  if (unifiedLoaded && unifiedCache !== null && unifiedCache !== undefined) {
    return;
  }
  if (typeof fetch !== "function") {
    throw new Error("unified-network: fetch is unavailable");
  }
  const url = new URL(`../../../weights/${UNIFIED_NETWORK_FILE}`,
    import.meta.url).href;
  let response: { ok: boolean; status: number; text(): Promise<string> };
  try {
    response = await fetch(url, { cache: "no-store" });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`unified-network: failed to fetch ${url}: ${detail}`);
  }
  if (!response.ok) {
    throw new Error(`unified-network: HTTP ${response.status} loading ${url}`);
  }
  try {
    unifiedCache = parseUnifiedNetworkCsv(await response.text());
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`unified-network: invalid ${url}: ${detail}`);
  }
  if (unifiedCache === null || unifiedCache === undefined) {
    throw new Error(`unified-network: parsed empty model from ${url}`);
  }
  unifiedLoaded = true;
}
