/** Deterministic tensor-map fuzzing over a headless lesson simulation.
 *  Usage: node tools/fuzz-tensor-map.mjs [candidates] [seed] [lesson] */
import { register } from "node:module";
register("./graphics-loader.mjs", import.meta.url);
const { fuzzTensorMaps } = await import("../build/src/app/tensor-map-fuzz.js");

const candidates = Number(process.argv[2] ?? 8);
const seed = Number(process.argv[3] ?? 1);
const lesson = process.argv[4] ?? "takeoff";
console.log(`fuzzing ${candidates} tensor maps on ${lesson} (seed ${seed})...`);
const report = fuzzTensorMaps({ candidates, seed, lesson });
for (const candidate of report.candidates) {
  const ev = candidate.evaluation;
  console.log(
    `${candidate.id}  min=${(ev.minAccuracy * 100).toFixed(4)}% `
    + `mean=${(ev.meanAccuracy * 100).toFixed(4)}% `
    + `features=${ev.featureCount} `
    + ev.controlLabels.map((label, index) =>
      `${label}=${(ev.controlAccuracy[index] * 100).toFixed(3)}%`).join(" "));
}
if (report.best !== null) {
  console.log(`BEST ${report.best.id}`);
}
