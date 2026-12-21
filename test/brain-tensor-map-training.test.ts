/** Supervised training sets for tactile, goal and phase tensors. */
import { check, section, finish } from "./harness.js";
import { buildTensorMapTrainingSet }
  from "../src/app/tensor-map-training.js";
import { DEFAULT_TENSOR_MAP }
  from "../src/brain/tensors/tensor-map.js";
import { PATTERN_CONTEXT_LENGTH }
  from "../src/app/lesson-samples.js";

section("instructor demonstrations label tactile, goal and phase tensors");
{
  const set = buildTensorMapTrainingSet(DEFAULT_TENSOR_MAP, {
    lessons: ["takeoff"], ticks: 3000,
  });
  const byTask = new Map(set.tasks.map((task) => [task.task, task]));
  const tactile = byTask.get("TactileClass")!;
  const goal = byTask.get("GoalClass")!;
  const phase = byTask.get("PhaseClass")!;
  check("training set builds one task for each configured input tensor",
    set.tasks.length === 3
    && tactile.tensorId === "TactileTensor"
    && goal.tensorId === "GoalTensor"
    && phase.tensorId === "PhaseTensor");
  check("task labels and feature dimensions match the tensor map",
    tactile.labels.length === 19
    && goal.labels.length === 21
    && phase.labels.length === 63
    && tactile.samples.length === 3000
    && goal.samples.length === 3000
    && phase.samples.length === 3000
    && tactile.samples.every((sample) =>
      sample.features.length === 3
      && sample.label >= 0 && sample.label < tactile.labels.length)
    && goal.samples.every((sample) =>
      sample.features.length === 6
      && sample.label >= 0 && sample.label < goal.labels.length)
    && phase.samples.every((sample) =>
      sample.features.length
        === DEFAULT_TENSOR_MAP.bank("pattern_internal").terms.length
          + DEFAULT_TENSOR_MAP.bank("goal").terms.length
          + PATTERN_CONTEXT_LENGTH
      && sample.label >= 0 && sample.label < phase.labels.length));
  check("labels reflect the takeoff trajectory (roll/rotate phases and goal regimes)",
    new Set(phase.samples.map((sample) => sample.label)).size >= 2
    && new Set(goal.samples.map((sample) => sample.label)).size >= 1
    && tactile.samples.every((sample) => Number.isFinite(sample.features[0])));
}

finish("brain-tensor-map-training.test");
