/**
 * Boot dialog Stage A pretraining tests: the initial Flight School
 * dialog trains the Astra perception encoders with supervised
 * backpropagation (not Hebbian), freezes the checkpoints, and reports
 * deterministic progress/activity for the ten cubes.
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

section("boot dialog pretrains Astra encoders with backprop and freezes");
{
  const trainer = new BootPretrainer(SMALL);
  let progress = trainer.runChunk(1000);
  let guard = 0;
  while (!progress.done && guard < 200) {
    progress = trainer.runChunk(1000);
    guard += 1;
  }
  check("all four Stage A tasks complete",
    progress.done && progress.rows.length === 4
    && progress.rows.every((row) => row.status === "done"
      && row.epoch === SMALL.epochs
      && row.accuracy !== null && Number.isFinite(row.accuracy)));
  check("progress fraction reaches 1 and cube activity is bounded",
    progress.fraction === 1
    && Object.keys(progress.activity).length === 10
    && Object.values(progress.activity).every((v) => v >= 0 && v <= 1));
  const brain = trainer.graduate();
  check("graduate carries four frozen backprop checkpoints",
    brain.tasks().length === 4
    && ["PitchClass", "BankClass", "AltitudeBand", "StallMargin"]
      .every((task) => brain.has(task))
    && ["PitchClass", "BankClass", "AltitudeBand", "StallMargin"]
      .every((task) => brain.model(task)!.isFrozen));
  const reports = trainer.taskReports();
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
    let progress = trainer.runChunk(1000);
    let guard = 0;
    while (!progress.done && guard < 200) {
      progress = trainer.runChunk(1000);
      guard += 1;
    }
    return JSON.stringify(trainer.graduate().toJSON());
  };
  check("same seeds yield byte-identical pretrained checkpoints",
    runAll() === runAll());

  const early = new BootPretrainer(SMALL);
  early.runChunk(0);
  early.finishNow();
  const stopped = early.runChunk(1000);
  check("DONE stops early, freezing whatever trained so far",
    stopped.done && stopped.fraction === 1
    && early.graduate().tasks().length >= 1);
}

section("frozen pretrained brain feeds the live Astra monitor");
{
  const trainer = new BootPretrainer(SMALL);
  let progress = trainer.runChunk(1000);
  let guard = 0;
  while (!progress.done && guard < 200) {
    progress = trainer.runChunk(1000);
    guard += 1;
  }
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
