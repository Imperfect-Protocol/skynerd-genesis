/** Build labelled tactile/goal/phase training sets from instructor
 *  demonstrations and pretrain one MlpClassifier per tensor.
 *  Run: node tools/tensor-map-pretrain.mjs [lesson] [ticks] */
import { register } from "node:module";
register("./graphics-loader.mjs", import.meta.url);
const { DEFAULT_TENSOR_MAP } = await import("../build/src/brain/tensors/tensor-map.js");
const { buildTensorMapTrainingSet } = await import("../build/src/app/tensor-map-training.js");
const { MlpClassifier } = await import("../build/src/brain/learning/pretraining.js");

const lesson = process.argv[2] ?? "takeoff";
const ticks = Number(process.argv[3] ?? 4000);
const set = buildTensorMapTrainingSet(DEFAULT_TENSOR_MAP, {
  lessons: [lesson], ticks,
});
for (const task of set.tasks) {
  const train = task.samples.filter((_, i) => i % 5 !== 0);
  const test = task.samples.filter((_, i) => i % 5 === 0);
  const model = new MlpClassifier(
    task.samples[0]?.features.length ?? 0, 10, task.labels,
    { datasetVersion: "lesson-demo/1", labelVersion: task.task + "/1",
      profileVersion: DEFAULT_TENSOR_MAP.version,
      modelVersion: `mlp-${task.task.toLowerCase()}-v1` },
    7);
  model.train(train, { hiddenSize: 10, epochs: 20, learningRate: 0.05, seed: 7 });
  const report = model.evaluate(test);
  console.log(`${task.task} (${task.tensorId}) samples=${task.samples.length} `
    + `features=${task.samples[0]?.features.length ?? 0} `
    + `accuracy=${(report.accuracy * 100).toFixed(2)}% macroF1=${report.macroF1.toFixed(3)}`);
}
