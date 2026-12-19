/**
 * Node ESM resolve hook for the `imperfect-graphics` package.
 *
 * tsc typechecks and compiles the package source through the workspace
 * symlink (tsconfig `paths` + `preserveSymlinks`) into
 * `build/imperfect-graphics/`, but keeps the bare package specifier in
 * emitted JS. Node has no import maps, so this hook resolves
 * `imperfect-graphics` (and its subpaths) to that compiled output for
 * the headless test suite. The browser uses an import map in index.html
 * and Vite uses its alias in vite.config.js.
 */
const builtUrl = new URL("../build/imperfect-graphics/src/", import.meta.url);
const PACKAGE = "imperfect-graphics";
const HAS_EXTENSION = /\.[cm]?[jt]s$/;

export async function resolve(specifier, context, nextResolve) {
  if (specifier === PACKAGE || specifier.startsWith(`${PACKAGE}/`)) {
    let sub = specifier === PACKAGE ? "/index"
      : specifier.slice(PACKAGE.length);
    sub = sub.replace(HAS_EXTENSION, "");
    const target = new URL(builtUrl.href + sub.slice(1) + ".js");
    return { shortCircuit: true, url: target.href };
  }
  return nextResolve(specifier, context);
}
