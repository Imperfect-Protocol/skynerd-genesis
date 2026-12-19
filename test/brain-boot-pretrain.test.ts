/**
 * Boot dialog Stage A pretraining tests: the endless grouped Flight
 * School curriculum — deterministic tensor classifications, then lesson
 * groups whose SERVO OUTPUTS backprop through trusted tensor outputs
 * and into the tensors themselves — freezes at DONE. The bar reports
 * the total accuracy measured at each scenario's own output.
 */
import { check, section, finish } from "./harness.js";
import { BootPretrainer, totalAccuracyOf }
  from "../src/app/boot-pretrain.js";
import { SERVO_LABELS } from "../src/app/lesson-samples.js";
import { PRETRAIN_GROUPS } from "../src/app/boot-groups.js";
import { AstraMonitor } from "../src/app/astra-monitor.js";
import { FlightSchool } from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { SimulatorPlant } from "../src/brain/adapters/simulator-adapter.js";
import { episodeId } from "../src/brain/core/ids.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";

const SMALL = {
  episodes: 4, ticksPerEpisode: 40, epochs: 3, hiddenSize: 4,
  learningRate: 0.05, tensorIterations: 5, lessonTicks: 30,
  seedBase: 7100,
};
const TASKS = ["PitchClass", "BankClass", "AltitudeBand", "StallMargin"];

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

section("boot dialog backtrains endlessly until DONE");
{
  const trainer = new BootPretrainer(SMALL);
  const first = trainer.runChunk(0);
  check("chunked work paints progress without ending the classroom",
    !first.done && first.fraction >= 0 && first.fraction <= 1
    && first.fraction === first.totalAccuracy
    && Object.keys(first.activity).length === 10);
  check("the briefing sheet shows every tensor then every lesson",
    first.rows.length === 10 + PRETRAIN_GROUPS
      .reduce((sum, group) => sum + group.lessons.length, 0)
    && first.rows.slice(0, 10).every((row) => row.kind === "tensor")
    && first.rows.slice(10).every((row) => row.kind === "lesson")
    && new Set(first.rows.map((row) => row.group)).size
      === PRETRAIN_GROUPS.length);

  const endless = new BootPretrainer(SMALL);
  endless.runEpochs(12);
  let progress = endless.snapshot();
  check("all four Stage A tensors train round-robin",
    progress.rows.filter((row) => row.accuracy !== null).length === 3
    && progress.rows.filter((row) => row.kind === "tensor")
      .slice(0, 10).every((row) => row.iteration <= 4));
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
  check("graduate carries four frozen backprop checkpoints",
    brain.tasks().length === 4
    && TASKS.every((task) => brain.has(task) && brain.model(task)!.isFrozen));
  const reports = endless.taskReports();
  check("per-task validation and held-out test metrics recorded",
    reports.length === 4 && reports.every((report) =>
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

section("the lesson groups train through trusted tensor outputs");
{
  const trainer = new BootPretrainer(SMALL);
  trainer.runEpochs(12);
  check("the curriculum starts on the deterministic tensors",
    trainer.activeGroupIndex === 0);
  trainer.nextGroup();
  check("NEXT GROUP selects the basic lessons",
    trainer.activeGroupIndex === 1);
  trainer.setGroup(4);
  trainer.nextGroup();
  check("a group TRAIN button can switch groups directly",
    trainer.activeGroupIndex === 5);
  trainer.setGroup(PRETRAIN_GROUPS.length - 1);
  trainer.nextGroup();
  check("NEXT GROUP on the last group cycles back to the first",
    trainer.activeGroupIndex === 0);

  trainer.setGroup(1);
  trainer.runLessonPasses(2);
  const progress = trainer.snapshot();
  const lessonRows = progress.rows.filter((row) => row.kind === "lesson");
  check("lesson iterations advance only in the active group",
    lessonRows.filter((row) => row.group === 1)
      .every((row) => row.iteration === 2 && row.accuracy !== null)
    && lessonRows.filter((row) => row.group !== 1)
      .every((row) => row.iteration === 0 && row.accuracy === null)
    && progress.lessonIterations === 2);
  const report = trainer.lessonEvaluation("level_cruise");
  check("lesson accuracy is measured at the servo output",
    report !== null
    && report.classes.length === SERVO_LABELS.length
    && SERVO_LABELS.every((label, index) =>
      report.classes[index].label === label)
    && report.accuracy === progress.rows.find((row) =>
      row.kind === "lesson" && row.group === 1)!.accuracy);
  const trainedRow = (): number => trainer.snapshot().rows
    .find((row) => row.kind === "tensor" && row.accuracy !== null)!.iteration;
  const before = trainedRow();
  trainer.runEpochs(SMALL.tensorIterations * 4);
  check("a lesson cycle costs `tensorIterations` tensor backprop steps",
    trainedRow() === before + SMALL.tensorIterations);
}

section("boot pretraining is deterministic and stoppable");
{
  const runAll = (): string => {
    const trainer = new BootPretrainer(SMALL);
    trainer.runEpochs(24);
    trainer.setGroup(1);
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
    && early.graduate().tasks().length === 4
    && early.snapshot().rows.find((row) => row.kind === "tensor"
      && row.accuracy !== null)!.iteration === 1);
  check("DONE is idempotent (training does not advance afterwards)",
    (() => {
      const epochOf = (): number => early.snapshot().rows.find((row) =>
        row.kind === "tensor" && row.accuracy !== null)!.iteration;
      const before = epochOf();
      early.runChunk(1000);
      early.runEpochs(100);
      early.runLessonPasses(100);
      return epochOf() === before;
    })());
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
    snapshot !== null && snapshot.pretrainedTasks.length === 4
    && snapshot.pretrainedTasks.includes("PitchClass"));
  const flight = snapshot!.tensors.find((t) => t.id === "FlightTensor")!;
  check("FlightTensor rows show pretrained classifiers active",
    flight.axes.some((axis) => axis.axis === "PitchClass")
    && flight.axes.some((axis) => axis.axis === "BankClass"));
}

finish("brain-boot-pretrain.test");
