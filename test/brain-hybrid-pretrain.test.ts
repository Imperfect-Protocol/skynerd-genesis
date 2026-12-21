/** Continuous control/perception pretraining and hybrid plasticity tests. */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import { hashStable } from "../src/brain/core/hash.js";
import { DEFAULT_TENSOR_MAP } from "../src/brain/tensors/tensor-map.js";
import { FlightSchool } from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";
import {
  buildLessonDataset, CONTROL_LABELS, DELTA_GOAL_KEYS,
  DYNAMICS_DELTA_TERMS, GOAL_DELTA_TERMS,
  INTERNAL_DYNAMICS_DELTA_TERMS, INTERNAL_PATTERN_DELTA_TERMS,
  normalizedControls, PATTERN_CONTEXT_LENGTH, PATTERN_DELTA_TERMS,
  PERCEPTION_LABELS,
} from "../src/app/lesson-samples.js";
import { HybridMlpRegressor }
  from "../src/brain/learning/hybrid-regressor.js";
import { PatternPolicy }
  from "../src/brain/learning/pattern-policy.js";
import {
  parsePatternPolicyCsv, serializePatternPolicyCsv,
} from "../src/brain/learning/pattern-policy-csv.js";
import {
  getLessonWeights, getTakeoffWeights, TRAINED_LESSON_FILES,
} from "../src/app/weights-store.js";
import {
  buildLessonHead, buildTensorRunners, defaultOptions, makeSchool,
  runLessonExamples, TASKS, taskInputSize, taskOutputSize,
} from "../src/app/boot-curriculum.js";
import { SharedBrainWeights }
  from "../src/brain/learning/shared-weights.js";

section("lesson transitions expose the requested control and perception axes");
{
  check("the primary error has four continuous control targets",
    CONTROL_LABELS.join("|") === "Steering X|Steering Y|Rudder|Throttle"
    && normalizedControls([-0.35, -0.35, -0.35, 0.0])
      .every((value) => value === -1.0)
    && normalizedControls([0.35, 0.35, 0.35, 1.0])
      .every((value) => value === 1.0));
  check("the dynamics target includes seven instruments and three tactile axes",
    PERCEPTION_LABELS.length === 10
    && PERCEPTION_LABELS.slice(0, 7).join("|")
      === "ASI|VSI|ALT|HEAD|PITCH|BANK|RPM"
    && PERCEPTION_LABELS.slice(7).every((label) =>
      label.startsWith("Tactile Feedback")));

  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const dataset = buildLessonDataset(school, "level_cruise", 12);
  check("instructor lessons are recorded at every 20 ms tick",
    dataset.samples.length === 12
    && dataset.samples.every((sample) => sample.controls.length === 4
      && sample.perception.length === 10
      && sample.nextPerception.length === 10
      && sample.features.length === 8
      && sample.pattern.length
        === PATTERN_DELTA_TERMS.length + PATTERN_CONTEXT_LENGTH
      && sample.dynamicsFeatures.length === DYNAMICS_DELTA_TERMS.length));
  check("all recorded transition values are finite",
    dataset.samples.every((sample) =>
      [...sample.controls, ...sample.rawControls, ...sample.perception,
        ...sample.nextPerception, ...sample.pattern,
        ...sample.dynamicsFeatures]
        .every((value) => Number.isFinite(value))));
  check("policy and dynamics inputs are deltas, not absolute readings",
    PATTERN_DELTA_TERMS.every((term) => term.lagTicks === 0
      || term.left === term.right || term.lagTicks === 1)
    && DYNAMICS_DELTA_TERMS.some((term) => term.lagTicks === 1
      && term.left !== term.right)
    && PATTERN_DELTA_TERMS.some((term) => term.lagTicks === 1
      && term.left !== term.right));
  check("internal deltas and goal deltas are both present and separate",
    PATTERN_DELTA_TERMS.length
      === INTERNAL_PATTERN_DELTA_TERMS.length + GOAL_DELTA_TERMS.length
    && DYNAMICS_DELTA_TERMS.length
      === INTERNAL_DYNAMICS_DELTA_TERMS.length + GOAL_DELTA_TERMS.length
    && GOAL_DELTA_TERMS.every((term) => term.group === "goal")
    && INTERNAL_PATTERN_DELTA_TERMS.every((term) =>
      term.group === undefined)
    && dataset.samples.every((sample) =>
      sample.goals.length === DELTA_GOAL_KEYS.length
      && sample.goals.every((value) =>
        value === null || Number.isFinite(value))));
}

section("backprop computes gradients and modulates the Hebbian update");
{
  const samples = [
    { episode: "a", features: [0.0], target: [0.0] },
    { episode: "a", features: [1.0], target: [0.65] },
    { episode: "a", features: [-1.0], target: [-0.65] },
  ];
  const pure = new HybridMlpRegressor(1, 4, 1, 19);
  const hybrid = new HybridMlpRegressor(1, 4, 1, 19);
  const before = hybrid.evaluate(samples).mse;
  pure.train(samples, { learningRate: 0.05, hebbianRate: 0.0, epochs: 60 });
  hybrid.train(samples, { learningRate: 0.05, hebbianRate: 0.005, epochs: 60 });
  check("hybrid training reduces continuous regression error",
    hybrid.evaluate(samples).mse < before);
  check("the Hebbian term changes the learned pathway alongside backprop",
    JSON.stringify(pure.predict([0.4]))
      !== JSON.stringify(hybrid.predict([0.4])));
  const gradient = hybrid.outputError([0.4], [0.2]);
  const inputGradient = hybrid.inputError([0.4], gradient);
  check("gradients flow from output back to the control/perception input",
    gradient.length === 1 && inputGradient.length === 1
    && [...gradient, ...inputGradient].every((value) => Number.isFinite(value)));
}

section("least-squares fit solves the expected-output batch objective");
{
  const policy = new PatternPolicy(2, 1, 2, 7);
  policy.fitLeastSquares([
    { elementId: 0, features: [1.0, 0.0], target: [0.5] },
    { elementId: 0, features: [0.0, 1.0], target: [-0.25] },
    { elementId: 1, features: [1.0, 1.0], target: [0.75] },
  ]);
  check("the fit reproduces the input->expected output relationship",
    Math.abs(policy.predict([1.0, 0.0], 0)[0] - 0.5) < 1e-6
    && Math.abs(policy.predict([0.0, 1.0], 0)[0] + 0.25) < 1e-6
    && Math.abs(policy.predict([1.0, 1.0], 1)[0] - 0.75) < 1e-6);
}

section("element-gated pattern policy learns relational control banks");
{
  const policy = new PatternPolicy(1, 1, 2, 7);
  const entries = [
    { elementId: 0, features: [1.0], target: [0.6] },
    { elementId: 0, features: [-1.0], target: [-0.6] },
    { elementId: 1, features: [1.0], target: [-0.6] },
    { elementId: 1, features: [-1.0], target: [0.6] },
  ];
  const before = policy.outputError([1.0], 0, [0.6])[0];
  policy.trainBatch(entries, {
    learningRate: 0.05, hebbianRate: 0.005, epochs: 40,
    primaryWeight: 1.0,
  });
  const error0 = Math.abs(policy.outputError([1.0], 0, [0.6])[0]);
  const error1 = Math.abs(policy.outputError([1.0], 1, [-0.6])[0]);
  check("the same reading pattern learns opposite laws per maneuver element",
    error0 < Math.abs(before) && error1 < 0.05
    && policy.predict([1.0], 0)[0] > 0.4
    && policy.predict([1.0], 1)[0] < -0.4);
}

section("Hebbian mistake punishment pairs active deltas with the outcome");
{
  const policy = new PatternPolicy(2, 1, 2, 11);
  // Feature 0 is the active delta signal (VSI below goal); feature 1 is
  // dormant (throttle already at its goal). Mode bank 1 is "climb".
  const entries = [
    { elementId: 1, features: [1.0, 0.0], target: [0.5] },
  ];
  const dormantContribution = (): number =>
    policy.predict([0.0, 1.0], 1)[0] - policy.predict([0.0, 0.0], 1)[0];
  const dormantBefore = dormantContribution();
  policy.trainMistakes(entries, {
    learningRate: 0.5, threshold: 0.01, epochs: 20,
  });
  const active = policy.predict([1.0, 0.0], 1)[0];
  const dormantAfter = dormantContribution();
  check("an active delta signal wires to the outcome action",
    active > 0.1);
  check("a dormant channel does not fire",
    Math.abs(dormantAfter - dormantBefore) < 1e-12);
  const beforeError = Math.abs(policy.predict([1.0, 0.0], 1)[0] - 0.5);
  policy.trainMistakes([{ elementId: 1, features: [1.0, 0.0], target: [0.5] }], {
    learningRate: 0.5, threshold: 0.01, epochs: 20,
  });
  check("mistake punishment reduces the control error",
    Math.abs(policy.predict([1.0, 0.0], 1)[0] - 0.5) <= beforeError);
}

section("saved takeoff weights restore as a pretraining checkpoint");
{
  const checkpoint = parsePatternPolicyCsv(readFileSync(
    "weights/takeoff-pattern-policy.csv", "utf8"));
  check("takeoff CSV weights match the loaded tensor map",
    checkpoint.mapHash === undefined
    || checkpoint.mapHash === hashStable(DEFAULT_TENSOR_MAP.config));
  const policy = PatternPolicy.fromSnapshot(checkpoint.snapshot);
  const output = policy.predict(
    new Array(checkpoint.featureCount ?? checkpoint.snapshot.inputSize)
      .fill(0.0), 2);
  check("takeoff CSV checkpoint restores and predicts finite controls",
    checkpoint.snapshot.inputSize === checkpoint.featureCount
    && checkpoint.snapshot.outputSize === 4
    && checkpoint.snapshot.elementCount === 21
    && output.length === 4
    && output.every((value) => Number.isFinite(value)));
  const roundTrip = parsePatternPolicyCsv(serializePatternPolicyCsv(
    checkpoint.snapshot, { name: "round-trip", mapHash: checkpoint.mapHash }));
  check("pattern policy CSV round-trips every weight",
    roundTrip.snapshot.inputSize === checkpoint.snapshot.inputSize
    && roundTrip.snapshot.outputSize === checkpoint.snapshot.outputSize
    && roundTrip.snapshot.elementCount === checkpoint.snapshot.elementCount
    && roundTrip.snapshot.weights.every((bank, element) =>
      bank.every((value, index) =>
        value === checkpoint.snapshot.weights[element][index]))
    && roundTrip.snapshot.biases.every((bank, element) =>
      bank.every((value, index) =>
        value === checkpoint.snapshot.biases[element][index])));
  const preloaded = getTakeoffWeights();
  check("startup weights store preloads the takeoff CSV",
    preloaded !== null
    && preloaded.mapHash === checkpoint.mapHash
    && preloaded.snapshot.inputSize === checkpoint.snapshot.inputSize
    && preloaded.snapshot.weights.every((bank, element) =>
      bank.every((value, index) =>
        value === checkpoint.snapshot.weights[element][index])));

  check("startup weights store preloads every trained lesson",
    Object.keys(TRAINED_LESSON_FILES).every((lesson) => {
      const weights = getLessonWeights(lesson);
      return weights !== null
        && weights.mapHash === hashStable(DEFAULT_TENSOR_MAP.config)
        && weights.snapshot.inputSize === checkpoint.snapshot.inputSize
        && weights.snapshot.outputSize === 4
        && weights.snapshot.elementCount === 21;
    }));

  const options = defaultOptions({ lessonTicks: 20 });
  const shared = new SharedBrainWeights(TASKS.map((spec) => ({
    inputSize: taskInputSize(spec.task, options.tensorMap),
    hiddenSize: options.hiddenSize,
    outputSize: taskOutputSize(spec.task),
  })));
  const runners = buildTensorRunners(options, shared, true);
  const head = buildLessonHead(makeSchool(), "takeoff", runners, options);
  const restored = head.policy.snapshot();
  check("boot pretraining starts from the preloaded CSV weights",
    restored.weights.every((bank, element) =>
      bank.every((value, index) =>
        value === checkpoint.snapshot.weights[element][index])));
  runLessonExamples(head, runners, "takeoff", options);
  const after = head.policy.snapshot();
  check("pretraining continues on top of the preloaded weights",
    after.weights.some((bank, element) =>
      bank.some((value, index) =>
        value !== restored.weights[element][index])));
}

finish("brain-hybrid-pretrain.test");
