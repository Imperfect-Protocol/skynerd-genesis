/**
 * Boot dialog Stage A pretraining tests: seven independent group
 * threads, SHARED tensor weights, racing without locks or Atomics;
 * lesson servo outputs backprop through trusted tensor outputs and the
 * bar is the mean of all row accuracies (uncomputed rows count 0).
 */
import { check, section, finish } from "./harness.js";
import {
  BootPretrainer, totalAccuracyOf,
  type BootWorkerFactory, type BootWorkerHandle, type BootWorkerInit,
  type BootWorkerProgress,
} from "../src/app/boot-pretrain.js";
import { BootGroupRunner } from "../src/app/boot-group-runner.js";
import { PRETRAIN_GROUPS } from "../src/app/boot-groups.js";
import {
  TASKS as BOOT_TASKS, initialGroupRows as groupRows,
  taskInputSize, taskOutputSize,
} from "../src/app/boot-curriculum.js";
import {
  PERCEPTION_LABELS, SECONDARY_PERCEPTION_COUNT,
} from "../src/app/lesson-samples.js";
import { SharedBrainWeights }
  from "../src/brain/learning/shared-weights.js";
import {
  FEATURE_CHANNELS, TASK_LABELS, MlpClassifier,
} from "../src/brain/learning/pretraining.js";
import { AstraMonitor } from "../src/app/astra-monitor.js";
import { FlightSchool } from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { SimulatorPlant } from "../src/brain/adapters/simulator-adapter.js";
import { episodeId } from "../src/brain/core/ids.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import { DEFAULT_TENSOR_MAP }
  from "../src/brain/tensors/tensor-map.js";

const BOOT_TENSOR_COUNT = DEFAULT_TENSOR_MAP.config.tensors.length;

const SMALL = {
  episodes: 4, ticksPerEpisode: 40, epochs: 3, hiddenSize: 4,
  learningRate: 0.05, tensorIterations: 5, lessonTicks: 30,
  seedBase: 7100,
};
const TASKS = ["PitchClass", "BankClass", "AltitudeBand", "StallMargin",
  "TactileClass", "GoalClass", "PhaseClass"];

section("the curriculum groups cover every Flight School lesson");
{
  const school = new FlightSchool(new FlightInstruments(80.0));
  const all = [...school.lessons.keys()];
  const grouped = PRETRAIN_GROUPS.flatMap((group) => group.lessons);
  check("every lesson belongs to exactly one group",
    all.length === grouped.length
    && all.every((name) => grouped.filter((value) => value === name).length
      === 1));
  check("the first group is the bare deterministic tensors",
    PRETRAIN_GROUPS[0].lessons.length === 0
    && PRETRAIN_GROUPS[0].label === "DETERMINISTIC TENSORS");
  check("lessons appear in progression order",
    PRETRAIN_GROUPS.findIndex((group) => group.id === "takeoff")
    < PRETRAIN_GROUPS.findIndex((group) => group.id === "steep")
    && PRETRAIN_GROUPS.findIndex((group) => group.id === "stall")
    < PRETRAIN_GROUPS.findIndex((group) => group.id === "spin"));
}

section("all group threads write the same tensor weights");
{
  const spec = {
    inputSize: FEATURE_CHANNELS.length, hiddenSize: SMALL.hiddenSize,
    outputSize: TASK_LABELS.PitchClass.length,
  };
  const shared = new SharedBrainWeights([spec]);
  const metadata = {
    datasetVersion: "test/1", labelVersion: "test/1",
    profileVersion: "test/1", modelVersion: "test-mlp/1",
  };
  const first = new MlpClassifier(spec.inputSize, spec.hiddenSize,
    TASK_LABELS.PitchClass, metadata, 1, shared.view(0, spec), true);
  const second = new MlpClassifier(spec.inputSize, spec.hiddenSize,
    TASK_LABELS.PitchClass, metadata, 1, shared.view(0, spec), false);
  const before = JSON.stringify(second.snapshot());
  first.train([{ episode: "race", features: [0.2, -0.1, 0.3, 0.1,
    -0.2, 0.4, -0.3, 0.5], label: 3 }], {
    hiddenSize: spec.hiddenSize, epochs: 1, learningRate: 0.05, seed: 0,
  });
  check("a backprop step in one thread is visible to another",
    JSON.stringify(second.snapshot()) !== before);
}

section("headless group loops race without an active group");
{
  const trainer = new BootPretrainer(SMALL);
  const first = await trainer.runChunk(0);
  check("every group trains from the first paint",
    !first.done && first.rows.length === BOOT_TENSOR_COUNT + PRETRAIN_GROUPS
      .reduce((sum, group) => sum + group.lessons.length, 0)
    && first.rows.every((row) => row.status === "training")
    && Object.keys(first.activity).length === BOOT_TENSOR_COUNT);
  check("the briefing sheet shows every tensor then every lesson",
    first.rows.slice(0, BOOT_TENSOR_COUNT).every((row) =>
      row.kind === "tensor" && typeof row.detail === "string"
      && row.detail.includes("rank"))
    && first.rows.slice(BOOT_TENSOR_COUNT)
      .every((row) => row.kind === "lesson")
    && new Set(first.rows.map((row) => row.group)).size
      === PRETRAIN_GROUPS.length);

  const endless = new BootPretrainer(SMALL);
  endless.runEpochs(12);
  let progress = endless.snapshot();
  check("Stage A classifiers train on configured instrument/tactile/goal/phase tensors",
    progress.rows.filter((row) => row.accuracy !== null).length === 4
    && progress.rows.filter((row) => row.kind === "tensor")
      .slice(0, BOOT_TENSOR_COUNT).every((row) => row.iteration <= 4));
  endless.runEpochs(40);
  progress = endless.snapshot();
  check("training continues past the scheduled epochs — only DONE stops",
    !endless.done
    && progress.rows.filter((row) => row.kind === "tensor"
      && row.accuracy !== null)
      .every((row) => row.iteration >= SMALL.epochs)
    && Object.values(progress.activity).every((v) => v >= 0 && v <= 1));

  endless.finishNow();
  progress = endless.snapshot();
  check("DONE ends the classroom and freezes every checkpoint",
    progress.done && progress.totalAccuracy === totalAccuracyOf(progress.rows)
    && progress.rows.every((row) => row.status === "done"));
  const brain = endless.graduate();
  check("graduate carries frozen checkpoints for every Stage A task",
    brain.tasks().length === TASKS.length
    && TASKS.every((task) => brain.has(task) && brain.model(task)!.isFrozen));
  const reports = endless.taskReports();
  check("per-task validation and held-out test metrics recorded",
    reports.length === TASKS.length && reports.every((report) =>
      Number.isFinite(report.validation.accuracy)
      && Number.isFinite(report.test.macroF1)
      && report.test.classes.length > 0));
  check("pretrained models cannot be trained further (frozen)",
    (() => {
      try {
        brain.model("PitchClass")!.train([], {
          hiddenSize: 4, epochs: 1, learningRate: 0.05, seed: 1,
        });
        return false;
      } catch {
        return true;
      }
    })());
}

section("lesson error is continuous control plus secondary perception");
{
  const trainer = new BootPretrainer({ ...SMALL, lessonInitialWeights: {} });
  trainer.runLessonPasses(1);
  const firstReport = trainer.lessonEvaluation("climbing_turn_left_180");
  trainer.runLessonPasses(1);
  const progress = trainer.snapshot();
  const lessonRows = progress.rows.filter((row) => row.kind === "lesson");
  check("every lesson group advances; tensor rows have no active group",
    lessonRows.every((row) => row.iteration === 2
      && row.accuracy !== null)
    && progress.lessonIterations
      === PRETRAIN_GROUPS.slice(1).length * 2);
  const report = trainer.lessonEvaluation("climbing_turn_left_180");
  check("lesson accuracy is driven by control and perception errors",
    report !== null && report.samples > 0
    && Number.isFinite(report.controlError)
    && Number.isFinite(report.perceptionError)
    && Number.isFinite(report.totalError)
    && report.totalError === 4.0 * report.controlError
      + 2.0 * report.perceptionError
    && report.accuracy === lessonRows.find((row) =>
      row.label === "Climbing turn left 180")!.accuracy);
  check("repeated hybrid passes reduce the combined lesson error",
    firstReport !== null && report !== null
    && report.totalError < firstReport.totalError);
  check("the secondary constraint is exactly the seven instrument axes",
    SECONDARY_PERCEPTION_COUNT === 7
    && PERCEPTION_LABELS.slice(0, 7).join("|")
      === "ASI|VSI|ALT|HEAD|PITCH|BANK|RPM"
    && PERCEPTION_LABELS.slice(7).join("|")
      === "Tactile Feedback Steering X|Tactile Feedback Steering Y|Tactile Feedback Rudder");

  const specs = BOOT_TASKS.map((spec) => ({
    inputSize: taskInputSize(spec.task, DEFAULT_TENSOR_MAP),
    hiddenSize: SMALL.hiddenSize,
    outputSize: taskOutputSize(spec.task),
  }));
  const group = new BootGroupRunner(1, new SharedBrainWeights(specs), SMALL,
    false);
  group.runTensorIterations(SMALL.tensorIterations);
  group.runLessonPass();
  check("one lesson cycle costs `tensorIterations` tensor backprop steps",
    group.tensorSteps === SMALL.tensorIterations);
}

section("the briefing table reports throttled sample progress");
{
  const trainer = new BootPretrainer(SMALL);
  const first = await trainer.runChunk(0);
  const tensorRows = first.rows.filter((row) => row.kind === "tensor");
  check("the first headless paint advances tensor samples immediately",
    tensorRows.some((row) => row.samples > 0 && row.sample > 0)
    && tensorRows.every((row) => row.sample <= row.samples));
  trainer.runLessonPasses(1);
  const rows = trainer.snapshot().rows;
  const lessonRows = rows.filter((row) => row.kind === "lesson");
  check("lesson rows expose current sample / total samples",
    lessonRows.every((row) => row.samples > 0
      && row.sample === row.samples)
    && lessonRows.some((row) => row.samples >= 10));
}

section("the browser gives one worker per group and one shared buffer");
{
  const inits: BootWorkerInit[] = [];
  const handles: (BootWorkerHandle & { terminated: boolean })[] = [];
  const factory: BootWorkerFactory = (url) => {
    check("worker script is the compiled group worker",
      url.endsWith("/boot-group-worker.js"));
    const handle: BootWorkerHandle & { terminated: boolean } = {
      onmessage: null,
      terminated: false,
      postMessage(message) {
        if (message.type === "init") {
          inits.push(message);
        }
      },
      terminate() { this.terminated = true; },
    };
    handles.push(handle);
    return handle;
  };
  const trainer = new BootPretrainer(SMALL, factory);
  check("seven group workers share the same SharedArrayBuffer",
    inits.length === PRETRAIN_GROUPS.length
    && inits.every((message) => message.buffer === inits[0].buffer)
    && inits.every((message, index) => message.group === index));
  const progressMessage: BootWorkerProgress = {
    type: "progress",
    snapshot: {
      group: 1, rows: groupRows(1, 1, "training"),
      lessonIterations: 3, evaluations: {},
    },
  };
  handles[1].onmessage!({ data: progressMessage });
  check("worker progress messages feed the broadcast briefing table",
    trainer.snapshot().lessonIterations === 3);
  trainer.finishNow();
  check("DONE stops every worker thread",
    handles.every((handle) => handle.terminated));
}

section("the progress bar is the total of all scenario accuracies");
{
  check("one vote per row; uncomputed values count as zero",
    totalAccuracyOf([{ accuracy: 1.0 }, { accuracy: 1.0 }]) === 1.0
    && totalAccuracyOf([{ accuracy: 1.0 }, { accuracy: null }]) === 0.5
    && totalAccuracyOf([{ accuracy: 0.5 }, { accuracy: 1.0 }]) === 0.75
    && totalAccuracyOf([{ accuracy: null }]) === 0.0
    && totalAccuracyOf([]) === 0.0);
  const trainer = new BootPretrainer(SMALL);
  trainer.runEpochs(8);
  const progress = trainer.snapshot();
  const expected = progress.rows.reduce((sum, row) =>
    sum + (row.accuracy ?? 0.0), 0.0) / progress.rows.length;
  check("the bar and cube baseline both follow that total",
    progress.rows.some((row) => row.accuracy === null)
    && progress.totalAccuracy === expected
    && progress.fraction === expected);
}

section("boot pretraining is deterministic in the headless harness");
{
  const runAll = (): string => {
    const trainer = new BootPretrainer(SMALL);
    trainer.runEpochs(24);
    trainer.runLessonPasses(1);
    trainer.finishNow();
    return JSON.stringify(trainer.graduate().toJSON());
  };
  check("same seeds and schedule yield byte-identical checkpoints",
    runAll() === runAll());

  const early = new BootPretrainer(SMALL);
  early.runEpochs(2);
  early.finishNow();
  check("DONE stops early, freezing whatever trained so far",
    early.done
    && early.snapshot().fraction === early.snapshot().totalAccuracy
    && early.graduate().tasks().length === TASKS.length
    && early.snapshot().rows.find((row) => row.kind === "tensor"
      && row.accuracy !== null)!.iteration === 1);
  const epochOf = (): number => early.snapshot().rows.find((row) =>
    row.kind === "tensor" && row.accuracy !== null)!.iteration;
  const before = epochOf();
  await early.runChunk(1000);
  early.runEpochs(100);
  early.runLessonPasses(100);
  check("DONE is idempotent (training does not advance afterwards)",
    epochOf() === before);
}

section("frozen pretrained brain feeds the live Astra monitor");
{
  const trainer = new BootPretrainer(SMALL);
  trainer.runEpochs(8);
  trainer.finishNow();
  const brain = trainer.graduate();
  const plant = new SimulatorPlant({
    episodeId: episodeId("boot-pretrain-live"), seed: 7 });
  const monitor = new AstraMonitor(DEFAULT_PROFILE, undefined, brain);
  let snapshot = null;
  for (let tick = 0; tick <= 20; tick++) {
    if (tick > 0) {
      plant.step([0, 0.02485, 0, 0.8]);
    }
    snapshot = monitor.update(plant.aircraft, tick);
  }
  check("monitor reports the frozen pretrained tasks",
    snapshot !== null && snapshot.pretrainedTasks.length === TASKS.length
    && snapshot.pretrainedTasks.includes("PitchClass"));
  const flight = snapshot!.tensors.find((t) => t.id === "FlightTensor")!;
  check("FlightTensor rows show unified fuzzy channels live",
    flight.lines.some((line) => line.startsWith("ASI:"))
    && flight.lines.some((line) => line.startsWith("BANK:"))
    && snapshot!.tensors.length === 9);
}

finish("brain-boot-pretrain.test");
