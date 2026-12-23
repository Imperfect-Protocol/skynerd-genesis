/** Inspect, verify, back up, and retrain unified tensor weights.
 *
 * Usage:
 *   node tools/weights-tool.mjs inspect
 *   node tools/weights-tool.mjs verify
 *   node tools/weights-tool.mjs interoceptive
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
  interoceptiveTrainingSamples, trainInteroceptiveWeights,
} = await import("../build/src/brain/learning/interoceptive-training.js");
const { interoceptiveInputFeatures } =
  await import("../build/src/brain/tensors/fuzzy.js");
const { ManoeuvreParameterSpace } =
  await import("../build/src/brain/tensors/manoeuvre.js");

const FILE = "weights/unified-tensor-network.csv";
const command = process.argv[2] ?? "inspect";

function load() {
  return parseUnifiedNetworkCsv(readFileSync(FILE, "utf8"));
}

function interoceptiveAccuracy(snapshot) {
  const samples = interoceptiveTrainingSamples(DEFAULT_PROFILE);
  const correct = new Array(snapshot.interoceptiveOutputCount).fill(0);
  const errorSum = new Array(snapshot.interoceptiveOutputCount).fill(0);
  const maxError = new Array(snapshot.interoceptiveOutputCount).fill(0);
  for (const sample of samples) {
    for (let output = 0; output < snapshot.interoceptiveOutputCount; output++) {
      const row = snapshot.interoceptiveWeights[output] ?? [];
      let raw = snapshot.interoceptiveBiases[output] ?? 0;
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
    trainingSeed: snapshot.trainingSeed,
    manoeuvreCount: snapshot.manoeuvreNames.length,
    elementCount: snapshot.elementNames.length,
    featureCount: snapshot.featureCount,
    manoeuvreParameterWidth: snapshot.manoeuvreParameterWidth,
    outputCount: snapshot.outputCount,
    intuitionInputSize: snapshot.intuitionInputSize,
    interoceptiveInputSize: snapshot.interoceptiveInputSize,
    interoceptiveOutputCount: snapshot.interoceptiveOutputCount,
    sections: Object.fromEntries(counts),
    interoceptiveFit: interoceptiveAccuracy(snapshot),
  }, null, 2));
} else if (command === "verify") {
  const snapshot = load();
  const interoceptiveWeights = {
    inputSize: snapshot.interoceptiveInputSize,
    outputCount: snapshot.interoceptiveOutputCount,
    weights: snapshot.interoceptiveWeights,
    biases: snapshot.interoceptiveBiases,
  };
  const builder = new FuzzyFeatureBuilder(DEFAULT_PROFILE, interoceptiveWeights);
  const parameterSpace = new ManoeuvreParameterSpace(DEFAULT_PROFILE,
    snapshot.manoeuvreNames);
  const expectedInteroceptiveInput = interoceptiveInputFeatures(DEFAULT_PROFILE, 0, 0, 0, 0, 0).length;
  const errors = [];
  if (snapshot.interoceptiveOutputCount !== 5) errors.push("interoceptiveOutputCount must be 5");
  if (snapshot.interoceptiveInputSize !== expectedInteroceptiveInput) {
    errors.push(`interoceptiveInputSize ${snapshot.interoceptiveInputSize} != ${expectedInteroceptiveInput}`);
  }
  if (snapshot.interoceptiveWeights.length !== 5
      || snapshot.interoceptiveWeights.some((row) => row.length !== snapshot.interoceptiveInputSize)) {
    errors.push("interoceptive weight shapes invalid");
  }
  if (snapshot.interoceptiveWeights.some((row) => !row.some((v) => Math.abs(v) > 1e-9))) {
    errors.push("interoceptive weights are empty");
  }
  if (snapshot.manoeuvreParameterWidth !== parameterSpace.width) {
    errors.push(`manoeuvreParameterWidth ${snapshot.manoeuvreParameterWidth} != ${parameterSpace.width}`);
  }
  if (snapshot.featureCount
      !== builder.featureCount + snapshot.manoeuvreParameterWidth) {
    errors.push(`featureCount ${snapshot.featureCount} != builder ${builder.featureCount} + parameters ${snapshot.manoeuvreParameterWidth}`);
  }
  if (snapshot.intuitionInputSize !== builder.intuitionBaseSize
      + snapshot.elementNames.length + 1 + snapshot.manoeuvreParameterWidth) {
    errors.push("intuitionInputSize mismatch");
  }
  if (snapshot.intuitionInteroceptiveStart !== builder.intuitionInteroceptiveStart
      || snapshot.intuitionInteroceptiveSize !== builder.intuitionInteroceptiveSize) {
    errors.push("intuition interoceptive layout mismatch");
  }
  if (snapshot.intuitionNavigationStart !== builder.intuitionNavigationStart
      || snapshot.intuitionNavigationSize !== builder.intuitionNavigationSize
      || snapshot.intuitionNavigationAltitudeSize
        !== builder.intuitionNavigationAltitudeSize) {
    errors.push("intuition navigation layout mismatch");
  }
  if (snapshot.interoceptiveIncipientThreshold
        !== DEFAULT_PROFILE.interoceptiveIncipientThreshold
      || snapshot.interoceptiveDevelopedThreshold
        !== DEFAULT_PROFILE.interoceptiveDevelopedThreshold) {
    errors.push("interoceptive thresholds mismatch");
  }
  if (snapshot.manoeuvreNames.length !== snapshot.manoeuvreWeights.length) {
    errors.push("manoeuvre weight row count mismatch");
  }
  if (snapshot.manoeuvreNames.includes("comprehensive")
      || snapshot.manoeuvreNames.includes("drone_attack")) {
    errors.push("deterministic missions must not be trained as manoeuvre rows");
  }
  const fit = interoceptiveAccuracy(snapshot);
  if (fit.accuracy[2] < 0.95) {
    errors.push(`interoceptive stall fit below 0.95: ${fit.accuracy.join(",")}`);
  }
  const continuous = [0, 1, 3, 4];
  if (continuous.some((index) => fit.meanAbsError[index] > 0.02)) {
    errors.push(`interoceptive continuous fit error: ${fit.meanAbsError.join(",")}`);
  }
  if (errors.length > 0) {
    console.error("weights verify FAILED:\n - " + errors.join("\n - "));
    process.exit(1);
  }
  console.log(JSON.stringify({
    ok: true,
    featureCount: snapshot.featureCount,
    manoeuvreParameterWidth: snapshot.manoeuvreParameterWidth,
    intuitionInputSize: snapshot.intuitionInputSize,
    interoceptiveInputSize: snapshot.interoceptiveInputSize,
    interoceptiveFit: fit,
  }, null, 2));
} else if (command === "interoceptive") {
  const snapshot = load();
  const trained = trainInteroceptiveWeights(DEFAULT_PROFILE);
  const updated = {
    ...snapshot,
    interoceptiveInputSize: trained.inputSize,
    interoceptiveOutputCount: trained.outputCount,
    interoceptiveWeights: trained.weights,
    interoceptiveBiases: trained.biases,
  };
  writeFileSync(FILE, serializeUnifiedNetworkCsv(updated));
  console.log(JSON.stringify({
    wrote: FILE,
    interoceptiveInputSize: trained.inputSize,
    interoceptiveOutputCount: trained.outputCount,
    interoceptiveFit: interoceptiveAccuracy(updated),
  }, null, 2));
} else if (command === "backup") {
  mkdirSync("weights/backups", { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const target = `weights/backups/unified-tensor-network-${stamp}.csv`;
  copyFileSync(FILE, target);
  console.log(target);
} else {
  console.error(`unknown command ${command}; use inspect|verify|interoceptive|backup`);
  process.exit(1);
}
