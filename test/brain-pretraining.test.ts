/**
 * Stage A pretraining tests: classification metrics/calibration, episode
 * split, deterministic training, freezing, snapshot round-trip and
 * held-out evaluation.
 */
import { check, section, finish } from "./harness.js";
import { classificationMetrics } from "../src/brain/evaluation/metrics.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import {
  buildDataset, splitByEpisode, trainAndFreeze, MlpClassifier,
  FEATURE_CHANNELS, featuresFromFrame, TASK_LABELS,
} from "../src/brain/learning/pretraining.js";
import { PretrainedBrain } from "../src/brain/learning/pretrained-brain.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { LocationTensor } from "../src/brain/tensors/location.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, sensorId, axisId }
  from "../src/brain/core/ids.js";

section("classification metrics: precision, recall, F1, confusion, ECE");
{
  const labels = ["a", "b", "c"];
  const truth = [0, 0, 1, 1, 2, 2];
  const predicted = [0, 0, 1, 2, 2, 2];
  const confidence = [1, 1, 0.9, 0.6, 0.8, 0.8];
  const report = classificationMetrics(labels, truth, predicted,
    confidence, 5);
  check("confusion matrix counts exact",
    report.confusion[0][0] === 2 && report.confusion[1][1] === 1
    && report.confusion[1][2] === 1 && report.confusion[2][2] === 2);
  check("accuracy exact", Math.abs(report.accuracy - 5 / 6) < 1e-12);
  const classA = report.classes[0];
  check("per-class precision/recall/F1 for class a",
    classA.precision === 1 && classA.recall === 1 && classA.f1 === 1
    && classA.support === 2);
  const classB = report.classes[1];
  check("per-class metrics for class b",
    Math.abs(classB.precision - 1) < 1e-12
    && Math.abs(classB.recall - 0.5) < 1e-12
    && Math.abs(classB.f1 - 2 / 3) < 1e-12);
  check("calibration error finite in [0,1]",
    report.calibrationError >= 0 && report.calibrationError <= 1
    && Number.isFinite(report.calibrationError));
  let threw = false;
  try {
    classificationMetrics(labels, truth, [0]);
  } catch {
    threw = true;
  }
  check("length mismatch rejected", threw);
}

section("episode-level split and no truth leakage");
{
  const dataset = buildDataset({
    task: "PitchClass", episodes: 6, ticksPerEpisode: 60, seedBase: 900,
  }, DEFAULT_PROFILE);
  const split = splitByEpisode(dataset, 4, 1);
  const trainEpisodes = new Set(split.train.map((s) => s.episode));
  const testEpisodes = new Set(split.test.map((s) => s.episode));
  const overlap = [...testEpisodes].some((id) => trainEpisodes.has(id));
  check("split by complete episode with no episode overlap", !overlap);
  check("every split non-empty",
    split.train.length > 0 && split.validation.length > 0
    && split.test.length > 0);
  check("feature vector uses only measured runtime channels",
    split.train[0].features.length === FEATURE_CHANNELS.length
    && !(FEATURE_CHANNELS as readonly string[]).includes("aoa")
    && dataset.samples.every((sample) =>
      sample.features.every((value) => Number.isFinite(value))));
  check("dataset version, label version and profile version recorded",
    dataset.version.length === 16 && dataset.labelVersion.length > 0
    && dataset.profileVersion === DEFAULT_PROFILE.version);
}

section("deterministic training, freezing, checkpoint round-trip");
{
  const dataset = buildDataset({
    task: "PitchClass", episodes: 10, ticksPerEpisode: 100, seedBase: 4200,
  }, DEFAULT_PROFILE);
  const split = splitByEpisode(dataset, 7, 1);
  const config = {
    hiddenSize: 10, epochs: 25, learningRate: 0.05, seed: 3,
  };
  const first = trainAndFreeze(dataset, split, config);
  const second = trainAndFreeze(dataset, split, config);
  check("identical seeds yield identical snapshots",
    JSON.stringify(first.model.snapshot())
    === JSON.stringify(second.model.snapshot()));
  check("model is frozen after training", first.model.isFrozen);
  let threw = false;
  try {
    first.model.train(split.train, config);
  } catch {
    threw = true;
  }
  check("frozen model rejects further training", threw);
  const restored = MlpClassifier.restore(
    JSON.parse(JSON.stringify(first.model.snapshot())));
  check("checkpoint round-trip preserves predictions",
    JSON.stringify(restored.predictProbabilities(split.test[0].features))
    === JSON.stringify(
      first.model.predictProbabilities(split.test[0].features)));
  check("checkpoint metadata versioned",
    restored.metadata.datasetVersion === dataset.version
    && restored.metadata.profileVersion === DEFAULT_PROFILE.version
    && restored.metadata.modelVersion.length > 0);
  check("held-out evaluation report produced with finite metrics",
    Number.isFinite(first.test.accuracy)
    && first.test.classes.length === dataset.labels.length
    && first.test.calibrationError >= 0);
  console.log(`  pretraining held-out PitchClass accuracy: `
    + `${first.test.accuracy.toFixed(3)}, macroF1: `
    + `${first.test.macroF1.toFixed(3)}`);
  check("learns the task above chance on held-out episodes",
    first.test.accuracy > 1 / dataset.labels.length);
}

section("Stage A tasks: altitude band and AoA-labelled stall margin");
{
  const altitude = buildDataset({
    task: "AltitudeBand", episodes: 3, ticksPerEpisode: 30, seedBase: 6100,
  }, DEFAULT_PROFILE);
  check("altitude-band dataset uses the configured 8 bands",
    altitude.labels.length === 8 && altitude.labels === TASK_LABELS.AltitudeBand
    && altitude.samples.every((s) => s.label >= 0 && s.label < 8));
  const stall = buildDataset({
    task: "StallMargin", episodes: 3, ticksPerEpisode: 30, seedBase: 6200,
  }, DEFAULT_PROFILE);
  check("stall-margin dataset uses 6 physical classes and measured-only features",
    stall.labels.length === 6 && stall.labels === TASK_LABELS.StallMargin
    && stall.samples.every((s) => s.label >= 0 && s.label < 6
      && s.features.length === FEATURE_CHANNELS.length)
    && !(FEATURE_CHANNELS as readonly string[]).includes("aoa"));
}

section("frozen pretrained classifiers initialise the Astra tensors");
{
  const dataset = buildDataset({
    task: "PitchClass", episodes: 5, ticksPerEpisode: 40, seedBase: 6300,
  }, DEFAULT_PROFILE);
  const split = splitByEpisode(dataset, 3, 1);
  const trained = trainAndFreeze(dataset, split, {
    hiddenSize: 6, epochs: 4, learningRate: 0.05, seed: 5,
  });
  const brain = new PretrainedBrain([{
    task: "PitchClass", tensorId: "FlightTensor", axisId: "PitchClass",
    snapshot: trained.model.snapshot(),
  }]);
  const restored = PretrainedBrain.fromJSON(
    JSON.parse(JSON.stringify(brain.toJSON())));
  check("pretrained brain round-trips its frozen checkpoints",
    restored.has("PitchClass") && !restored.has("BankClass")
    && restored.model("PitchClass")!.isFrozen);

  const readings = new Map<string, ChannelReading>();
  const values: Record<string, number> = {
    altitude: 1500, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
    pitch: 0.18, bank: 0.2, heading: 0.4, ground_track: 0.4,
    turn_coordinator: 0, roll_rate: 0.1, pitch_rate: 0.05, yaw_rate: 0,
    sideslip: 0, load_factor: 1,
  };
  for (const [name, value] of Object.entries(values)) {
    readings.set(name, { value, valid: true, unit: UNITS.metres,
      frame: FRAMES.world, confidence: 1, source: sensorId("test") });
  }
  const frame = new SensorFrame(episodeId("pretrain-int"), frameId("p0"), 0,
    0.02, readings);
  const flight = new FlightTensor(DEFAULT_PROFILE);
  const withPretrained = flight.observe(frame, frameId("p0"), restored);
  const probabilities = restored.probabilities("PitchClass", frame)!;
  const pitchActivation = withPretrained.activation(flight.pitchClass.id);
  check("pretrained PitchClass activation equals the frozen MLP probabilities",
    pitchActivation.values.length === 7
    && [...pitchActivation.values].every((v, i) =>
      Math.abs(v - probabilities[i]) < 1e-12)
    && pitchActivation.sourceIds[0] === "pretrained:PitchClass");
  check("non-pretrained axes still use the deterministic encoder",
    withPretrained.activation(flight.bankClass.id).sourceIds[0]
      !== "pretrained:BankClass");
  const plain = flight.observe(frame, frameId("p0"));
  check("without pretrained brain the soft encoder is unchanged",
    plain.activation(flight.pitchClass.id).sourceIds[0] === "test"
    && plain.activation(flight.pitchClass.id).sourceIds[0]
      !== "pretrained:PitchClass");

  // Energy StallMargin: pretrained predicts from instruments only (no AoA
  // sensor channel needed at inference).
  const stallData = buildDataset({
    task: "StallMargin", episodes: 3, ticksPerEpisode: 30, seedBase: 6400,
  }, DEFAULT_PROFILE);
  const stallTrained = trainAndFreeze(stallData,
    splitByEpisode(stallData, 2, 1), {
      hiddenSize: 5, epochs: 3, learningRate: 0.05, seed: 2,
    });
  const stallBrain = new PretrainedBrain([{
    task: "StallMargin", tensorId: "EnergyTensor", axisId: "StallMargin",
    snapshot: stallTrained.model.snapshot(),
  }]);
  const noAoa = new SensorFrame(frame.episodeId, frame.frameId, frame.tick,
    frame.dt, new Map([...frame.readings].filter(([name]) => name !== "aoa")));
  const energy = new EnergyTensor(DEFAULT_PROFILE);
  const energyOut = energy.observe(noAoa, frameId("p0"), stallBrain);
  const stallProbabilities = stallBrain.probabilities("StallMargin", noAoa)!;
  const stallActivation = energyOut.activation(energy.stallMargin.id);
  check("pretrained StallMargin works without an AoA sensor channel",
    !stallActivation.isUnknown()
    && stallActivation.sourceIds[0] === "pretrained:StallMargin"
    && Math.abs(stallActivation.value(0) - stallProbabilities[0]) < 1e-12);
  const location = new LocationTensor(DEFAULT_PROFILE);
  const locOut = location.observe(frame, frameId("p0"), {}, restored);
  check("pretrained brain leaves unmatched Location axes to the encoder",
    locOut.activation(location.altitudeBand.id).sourceIds[0]
      !== "pretrained:AltitudeBand");
  void axisId;
  void featuresFromFrame;
}

section("downstream error flows back into a trusted tensor stage");
{
  const model = new MlpClassifier(8, 4, ["a", "b"], {
    datasetVersion: "test/1", labelVersion: "test/1",
    profileVersion: "test/1", modelVersion: "test-mlp/1",
  }, 11);
  const features = [0.2, -0.4, 0.1, 0.3, -0.2, 0.5, -0.1, 0.7];
  const before = JSON.stringify(model.snapshot());
  const dOut = model.outputError(features, 1);
  const dInput = model.inputError(features, dOut);
  check("the outcome error propagates to this module's inputs",
    dOut.length === 2 && dInput.length === 8
    && dInput.every((value) => Number.isFinite(value)));
  model.trainWithOutputError(dOut, 0.01, features);
  check("the downstream gradient updates this module's weights",
    JSON.stringify(model.snapshot()) !== before);
  model.freeze();
  check("frozen checkpoints reject further downstream error",
    (() => {
      try {
        model.trainWithOutputError(dOut, 0.01, features);
        return false;
      } catch {
        return true;
      }
    })());
}

finish("brain-pretraining.test");
