/**
 * Test entry: registers the imperfect-graphics package resolve hook
 * BEFORE any test module loads (run.js's static imports would resolve
 * too early), then starts the compiled suite:
 *
 *   node tools/test-run.mjs
 */
import { register } from "node:module";

register("./graphics-loader.mjs", import.meta.url);
await import("../build/test/run.js");
