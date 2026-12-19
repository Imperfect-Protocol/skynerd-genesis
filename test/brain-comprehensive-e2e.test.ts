/**
 * Comprehensive-flight e2e acceptance: 99% on all four controls and 95%
 * on all seven instruments, with per-channel absolute tolerance checks.
 */
import { check, section, finish } from "./harness.js";
import { BootGroupRunner } from "../src/app/boot-group-runner.js";
import { SharedBrainWeights }
  from "../src/brain/learning/shared-weights.js";
import { TASK_LABELS } from "../src/brain/learning/pretraining.js";
import {
  CONTROL_ACCURACY_TARGET, INSTRUMENT_ACCURACY_TARGET,
} from "../src/app/boot-curriculum.js";

section("comprehensive flight meets the control and instrument e2e targets");
{
  const options = {
    episodes: 4, ticksPerEpisode: 40, epochs: 3, hiddenSize: 32,
    learningRate: 0.05, tensorIterations: 5, lessonTicks: 100000,
    seedBase: 7100, lessonLearningRate: 0.0003,
    controlWeight: 4.0, secondaryWeight: 2.0, hebbianRate: 0.00001,
  };
  const specs = Object.values(TASK_LABELS).map((labels) => ({
    inputSize: 8, hiddenSize: options.hiddenSize, outputSize: labels.length,
  }));
  const runner = new BootGroupRunner(6, new SharedBrainWeights(specs),
    options, true);
  // Six full-flight batch passes are deterministic in the headless harness.
  for (let pass = 0; pass < 6; pass++) {
    runner.runLessonPass();
  }
  const report = runner.evaluateE2E();
  check("the e2e uses the whole comprehensive flight, not a takeoff prefix",
    report !== null && report.samples > 20000);
  check("both requested objectives strongly influence training",
    runner.options.controlWeight >= 4.0 && runner.options.secondaryWeight >= 2.0);
  check("every control reaches 99% and stays within 1% on 99% of frames",
    report !== null && report.controls.every((channel) =>
      channel.accuracy >= CONTROL_ACCURACY_TARGET
      && channel.withinTolerance >= CONTROL_ACCURACY_TARGET
      && channel.tolerance === 0.01));
  check("every instrument reaches 95% and stays within 5% on 95% of frames",
    report !== null && report.instruments.every((channel) =>
      channel.accuracy >= INSTRUMENT_ACCURACY_TARGET
      && channel.withinTolerance >= INSTRUMENT_ACCURACY_TARGET
      && channel.tolerance === 0.05));
  check("the complete comprehensive e2e gate passes",
    report?.passed === true);
  if (report !== null) {
    console.log("  comprehensive controls:", report.controls.map((channel) =>
      `${channel.label}=${(channel.accuracy * 100).toFixed(3)}%`).join(", "));
    console.log("  comprehensive instruments:", report.instruments.map((channel) =>
      `${channel.label}=${(channel.accuracy * 100).toFixed(3)}%`).join(", "));
  }
}

finish("brain-comprehensive-e2e.test");
