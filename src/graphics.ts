/**
 * The graphics surface for the whole app: one door to the sibling
 * `imperfect-graphics` workspace library (reached through the repo's
 * `imperfect-graphics` symlink). The app imports THIS module; the
 * compiled `build/imperfect-graphics` tree it points at exists after
 * `tsc`, so both the browser (unbundled dev-server.mjs, which serves
 * `build-web/` directly) and Vite (when bundling) can resolve it.
 */
export * from "../imperfect-graphics/src/index.js";
