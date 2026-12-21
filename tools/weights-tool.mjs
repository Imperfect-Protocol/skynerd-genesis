/** Inspect, verify, back up, and retrain unified tensor weights.
 *
 * Usage:
 *   node tools/weights-tool.mjs inspect
 *   node tools/weights-tool.mjs verify
 *   node tools/weights-tool.mjs energy
 *   node tools/weights-tool.mjs backup
 */
import { register } from "node:module";
import {
  copyFileSync, mkdirSync, readFileSync, writeFileSync,
} from "node:fs";
register("./graphics-loader.mjs", import.meta.url);

const {
  FuzzyFeatureBuilder, parseUnifiedNetworkCsv, serializeUnifiedNetworkCsv,
} = await import("../build/src/brain/learning/unified-network.js");
const { DEFAULT_PROFILE } = await import("../build/src/brain/config/profile.js");
const {
  energyTrainingSamples, trainEnergyWeights,
} = await import("../build/src/brain/learning/energy-training.js");
const { energyInputFeatures } =
  await import("../build/src/brain/tensors/fuzzy.js");

const FILE = "weights/unified-tensor-network.csv";
const command = process.argv[2] ?? "inspect";

function load() {
  return parseUnifiedNetworkCsv(readFileSync(FILE, "utf8"));
}

function energyAccuracy(snapshot) {
  const samples = energyTrainingSamples(DEFAULT_PROFILE);
  const correct = new Array(snapshot.energyOutputCount).fill(0);
  const errorSum = new Array(snapshot.energyOutputCount).fill(0);
  const maxError = new Array(snapshot.energyOutputCount).fill(0);
  for (const sample of samples) {
    for (let output = 0; output < snapshot.energyOutputCount; output++) {
      const row = snapshot.energyWeights[output] ?? [];
      let raw = snapshot.energyBiases[output] ?? 0;
      for (let i = 0; i < sample.features.length; i++) {
        raw += (row[i] ?? 0) * sample.features[i];
      }
      const predicted = Math.max(0, Math.min(1, raw));
      const target = sample.target[output] ?? 0;
      const error = Math.abs(predicted - target);
      errorSum[output] += error;
      maxError[output] = Math.max(maxError[output], error);
      if ((predicted >= 0.5 ? 1 : 0) === (target >= 0.5 ? 1 : 0)) {
        correct[output] += 1;
      }
    }
  }
  return {
    samples: samples.length,
    accuracy: correct.map((count) => +(count / samples.length).toFixed(4)),
    meanAbsError: errorSum.map((sum) =>
      +(sum / samples.length).toFixed(5)),
    maxAbsError: maxError.map((error) => +error.toFixed(5)),
  };
}

if (command === "inspect") {
  const snapshot = load();
  const counts = new Map();
  for (const line of readFileSync(FILE, "utf8").split(/\r?\n/)) {
    if (line.startsWith("#") || line.startsWith("section,") || line.trim() === "") continue;
    const section = line.split(",")[0];
    counts.set(section, (counts.get(section) ?? 0) + 1);
  }
  console.log(JSON.stringify({
    file: FILE,
    version: snapshot.version,
    missionCount: snapshot.missionNames.length,
    elementCount: snapshot.elementNames.length,
    featureCount: snapshot.featureCount,
    outputCount: snapshot.outputCount,
    intuitionInputSize: snapshot.intuitionInputSize,
    energyInputSize: snapshot.energyInputSize,
    energyOutputCount: snapshot.energyOutputCount,
    sections: Object.fromEntries(counts),
    energyFit: energyAccuracy(snapshot),
  }, null, 2));
} else if (command === "verify") {
  const snapshot = load();
  const energyWeights = {
    inputSize: snapshot.energyInputSize,
    outputCount: snapshot.energyOutputCount,
    weights: snapshot.energyWeights,
    biases: snapshot.energyBiases,
  };
  const builder = new FuzzyFeatureBuilder(DEFAULT_PROFILE, energyWeights);
  const expectedEnergyInput = energyInputFeatures(DEFAULT_PROFILE, 0, 0, 0, 0, 0).length;
  const errors = [];
  if (snapshot.energyOutputCount !== 5) errors.push("energyOutputCount must be 5");
  if (snapshot.energyInputSize !== expectedEnergyInput) {
    errors.push(`energyInputSize ${snapshot.energyInputSize} != ${expectedEnergyInput}`);
  }
  if (snapshot.energyWeights.length !== 5
      || snapshot.energyWeights.some((row) => row.length !== snapshot.energyInputSize)) {
    errors.push("energy weight shapes invalid");
  }
  if (snapshot.energyWeights.some((row) => !row.some((v) => Math.abs(v) > 1e-9))) {
    errors.push("energy weights are empty");
  }
  if (snapshot.featureCount !== builder.featureCount) {
    errors.push(`featureCount ${snapshot.featureCount} != builder ${builder.featureCount}`);
  }
  if (snapshot.intuitionInputSize !== builder.intuitionBaseSize + snapshot.elementNames.length + 1) {
    errors.push("intuitionInputSize mismatch");
  }
  if (snapshot.missionNames.length !== snapshot.missionWeights.length) {
    errors.push("mission weight row count mismatch");
  }
  const fit = energyAccuracy(snapshot);
  if (fit.accuracy[2] < 0.95) {
    errors.push(`energy stall fit below 0.95: ${fit.accuracy.join(",")}`);
  }
  const continuous = [0, 1, 3, 4];
  if (continuous.some((index) => fit.meanAbsError[index] > 0.02)) {
    errors.push(`energy continuous fit error: ${fit.meanAbsError.join(",")}`);
  }
  if (errors.length > 0) {
    console.error("weights verify FAILED:\n - " + errors.join("\n - "));
    process.exit(1);
  }
  console.log(JSON.stringify({
    ok: true,
    featureCount: snapshot.featureCount,
    intuitionInputSize: snapshot.intuitionInputSize,
    energyInputSize: snapshot.energyInputSize,
    energyFit: fit,
  }, null, 2));
} else if (command === "energy") {
  const snapshot = load();
  const trained = trainEnergyWeights(DEFAULT_PROFILE);
  const updated = {
    ...snapshot,
    energyInputSize: trained.inputSize,
    energyOutputCount: trained.outputCount,
    energyWeights: trained.weights,
    energyBiases: trained.biases,
  };
  writeFileSync(FILE, serializeUnifiedNetworkCsv(updated));
  console.log(JSON.stringify({
    wrote: FILE,
    energyInputSize: trained.inputSize,
    energyOutputCount: trained.outputCount,
    energyFit: energyAccuracy(updated),
  }, null, 2));
} else if (command === "backup") {
  mkdirSync("weights/backups", { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const target = `weights/backups/unified-tensor-network-${stamp}.csv`;
  copyFileSync(FILE, target);
  console.log(target);
} else {
  console.error(`unknown command ${command}; use inspect|verify|energy|backup`);
  process.exit(1);
}
