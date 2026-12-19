/**
 * Boot dialog Stage A pretraining tests: the initial Flight School
 * screen is the endless classroom — four Astra perception encoders train
 * with supervised backpropagation round-robin until the person's DONE,
 * then freeze into the live Astra monitor. Progress/activity drive the
 * ten cubes deterministically.
 */
import { check, section, finish } from "./harness.js";
import { BootPretrainer } from "../src/app/boot-pretrain.js";
import { AstraMonitor } from "../src/app/astra-monitor.js";
import { SimulatorPlant } from "../src/brain/adapters/simulator-adapter.js";
import { episodeId } from "../src/brain/core/ids.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";

const SMALL = {
  episodes: 4, ticksPerEpisode: 40, epochs: 3, hiddenSize: 4,
  learningRate: 0.05, seedBase: 7100,
};
const TASKS = ["PitchClass", "BankClass", "AltitudeBand", "StallMargin"];

section("boot dialog backtrains endlessly until DONE");
{
  const trainer = new BootPretrainer(SMALL);
  const first = trainer.runChunk(0);
  check("chunked work paints progress without ending the classroom",
    !first.done && first.fraction > 0 && first.fraction < 1
    && Object.keys(first.activity).length === 10);
  const endless = new BootPretrainer(SMALL);
  endless.runEpochs(12);
  let progress = endless.snapshot();
  check("all four Stage A tasks train round-robin",
    progress.rows.length === 4
    && progress.rows.every((row) => row.epoch === SMALL.epochs
      && row.accuracy !== null && Number.isFinite(row.accuracy)
      && row.status === "training"));
  endless.runEpochs(40);
  progress = endless.snapshot();
  check("training continues past the scheduled epochs — only DONE stops",
    !endless.done
    && progress.rows.every((row) => row.epoch > SMALL.epochs
      && row.status === "training")
    && progress.fraction === 1
    && Object.values(progress.activity).every((v) => v >= 0 && v <= 1));

  endless.finishNow();
  progress = endless.snapshot();
  check("DONE ends the classroom and freezes every checkpoint",
    progress.done && progress.fraction === 1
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

section("boot pretraining is deterministic and stoppable");
{
  const runAll = (): string => {
    const trainer = new BootPretrainer(SMALL);
    trainer.runEpochs(24);
    trainer.finishNow();
    return JSON.stringify(trainer.graduate().toJSON());
  };
  check("same seeds and epoch count yield byte-identical checkpoints",
    runAll() === runAll());

  const early = new BootPretrainer(SMALL);
  early.runEpochs(2);
  early.finishNow();
  check("DONE stops early, freezing whatever trained so far",
    early.done && early.snapshot().fraction === 1
    && early.graduate().tasks().length === 4
    && early.snapshot().rows[0].epoch === 1);
  check("DONE is idempotent (epochs do not advance afterwards)",
    (() => {
      const before = early.snapshot().rows[0].epoch;
      early.runChunk(1000);
      early.runEpochs(100);
      return early.snapshot().rows[0].epoch === before;
    })());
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
