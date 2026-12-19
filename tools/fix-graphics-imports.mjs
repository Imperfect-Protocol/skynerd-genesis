/**
 * Post-compile fixer: the imperfect-graphics library ships with
 * bundler-style EXTENSIONLESS internal import specifiers. tsc preserves
 * specifier text in its emit, so the compiled library trees under
 * build/ and build-web/ need their relative extensionless imports
 * given explicit `.js` extensions — both for the browser (dev-server
 * serves the build-web tree unbundled; the browser has no loader) and
 * for Node's ESM loader. Idempotent: safe to run after every tsc pass.
 *
 * Runnable as a CLI (node tools/fix-graphics-imports.mjs) and callable
 * as a module (dev-server.mjs calls it after every watch rebuild).
 */
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const HAS_EXTENSION = /\.[cm]?[jt]s$/;
// A relative string specifier without a file extension, on an import line.
const EXTENSIONLESS = /(\bfrom\s+["'])(\.[^"']+?)(["'])/g;

function fixFile(path) {
  const text = readFileSync(path, "utf8");
  const fixed = text.replace(EXTENSIONLESS, (whole, pre, spec, post) =>
    HAS_EXTENSION.test(spec) ? whole : `${pre}${spec}.js${post}`);
  if (fixed !== text) {
    writeFileSync(path, fixed);
    return 1;
  }
  return 0;
}

function walk(dir, fn) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(path, fn);
    } else if (entry.name.endsWith(".js")) {
      fn(path);
    }
  }
}

/** Fix every compiled library tree; returns how many files changed. */
export function fixGraphicsImports(roots = [
  "build/imperfect-graphics", "build-web/imperfect-graphics",
]) {
  let fixed = 0;
  let seen = 0;
  for (const root of roots) {
    try {
      walk(root, (path) => {
        seen += 1;
        fixed += fixFile(path);
      });
    } catch {
      // that build root does not exist yet — nothing to fix
    }
  }
  return { fixed, seen };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const { fixed, seen } = fixGraphicsImports();
  console.log(`fix-graphics-imports: ${fixed}/${seen} compiled library files updated`);
}
