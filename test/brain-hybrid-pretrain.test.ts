/** Continuous control/perception pretraining and hybrid plasticity tests. */
import { check, section, finish } from "./harness.js";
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
      [...sample.controls, ...sample.perception, ...sample.nextPerception,
        ...sample.pattern, ...sample.dynamicsFeatures]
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

finish("brain-hybrid-pretrain.test");
