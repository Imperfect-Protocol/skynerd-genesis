/**
 * Stage A pretraining run: build labelled episodes, split by complete
 * episode, train/freeze deterministic MLP checkpoints, write metrics
 * report and checkpoint artifacts (dataset/label/profile/model versions).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { DEFAULT_PROFILE } from "../build/src/brain/config/profile.js";
import {
  buildDataset, splitByEpisode, trainAndFreeze,
} from "../build/src/brain/learning/pretraining.js";
import { hashStable } from "../build/src/brain/core/hash.js";
import { BrainFlight }
  from "../build/src/brain/adapters/brain-flight.js";
import { episodeId } from "../build/src/brain/core/ids.js";

const datasets = {};
const reportLines = ["# Stage A pretraining report", ""];
for (const task of ["PitchClass", "BankClass"]) {
  const dataset = buildDataset({
    task, episodes: 12, ticksPerEpisode: 240, seedBase: 4000,
  }, DEFAULT_PROFILE);
  const split = splitByEpisode(dataset, 8, 2);
  const result = trainAndFreeze(dataset, split, {
    hiddenSize: 12, epochs: 40, learningRate: 0.05, seed: 17,
  });
  const checkpoint = result.model.snapshot();
  const checkpointPath = join("experiments", "checkpoints",
    `pretrain-${task.toLowerCase()}-${checkpoint.metadata.datasetVersion.slice(0, 8)}.json`);
  mkdirSync(join("experiments", "checkpoints"), { recursive: true });
  writeFileSync(checkpointPath, JSON.stringify(checkpoint, null, 2) + "\n");
  datasets[task] = {
    datasetVersion: dataset.version,
    metadata: checkpoint.metadata,
    trainSamples: split.train.length,
    validationSamples: split.validation.length,
    testSamples: split.test.length,
    validationAccuracy: result.validation.accuracy,
    testAccuracy: result.test.accuracy,
    testMacroF1: result.test.macroF1,
    testCalibrationError: result.test.calibrationError,
    classes: result.test.classes,
    confusion: result.test.confusion,
    checkpointPath,
  };
  reportLines.push(`## ${task}`, "",
    `- dataset version: \`${dataset.version}\``,
    `- model version: \`${checkpoint.metadata.modelVersion}\``,
    `- split by episode: train=${split.train.length}, `
      + `validation=${split.validation.length}, test=${split.test.length}`,
    `- validation accuracy: ${result.validation.accuracy.toFixed(3)}`,
    `- test accuracy: ${result.test.accuracy.toFixed(3)}`,
    `- test macro F1: ${result.test.macroF1.toFixed(3)}`,
    `- test calibration error (ECE): `
      + `${result.test.calibrationError.toFixed(3)}`, "",
    "| Class | Precision | Recall | F1 | Support |",
    "|---|---:|---:|---:|---:|");
  for (const cls of result.test.classes) {
    reportLines.push(`| ${cls.label} | ${cls.precision.toFixed(3)} | `
      + `${cls.recall.toFixed(3)} | ${cls.f1.toFixed(3)} | ${cls.support} |`);
  }
  reportLines.push("");
}

// Online Hebbian checkpoint artifact (version metadata included).
const online = new BrainFlight({
  episodeId: episodeId("pretrain-online-demo"), seed: 4040, ticks: 600,
  learningMode: "sim_experiment", record: false,
}).run();
const hebbianSnapshot = online.hebbian !== null
  ? {
    ...online.hebbian.snapshot(),
    metadata: {
      episode: "pretrain-online-demo",
      profileVersion: DEFAULT_PROFILE.version,
      learningMode: "sim_experiment",
      outcomes: online.outcomes.length,
    },
  }
  : null;
if (hebbianSnapshot !== null) {
  writeFileSync(join("experiments", "checkpoints", "hebbian-episode-demo.json"),
    JSON.stringify(hebbianSnapshot, null, 2) + "\n");
}

const summary = { datasets, hebbianCheckpoint: "experiments/checkpoints/hebbian-episode-demo.json" };
const runHash = hashStable(summary);
const outDir = join("experiments", "results", `astra-pretrain-${runHash}`);
mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, "summary.json"), JSON.stringify(summary, null, 2) + "\n");
writeFileSync(join(outDir, "report.md"), reportLines.join("\n"));
console.log(`pretraining artifacts written (${runHash})`);
