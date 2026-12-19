/**
 * Deterministic content hashing (shared by config, metrics and reports).
 * FNV-1a 64-bit over a key-order-independent JSON encoding — no crypto
 * dependency, identical across platforms.
 */
export function hashStable(value: unknown): string {
  const text = JSON.stringify(value, (_key, item) => {
    if (item !== null && typeof item === "object" && !Array.isArray(item)) {
      const ordered: Record<string, unknown> = {};
      for (const key of Object.keys(item).sort()) {
        ordered[key] = (item as Record<string, unknown>)[key];
      }
      return ordered;
    }
    return item;
  });
  let hash = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = (1n << 64n) - 1n;
  for (let i = 0; i < text.length; i++) {
    hash ^= BigInt(text.charCodeAt(i));
    hash = (hash * prime) & mask;
  }
  return hash.toString(16).padStart(16, "0");
}
