/**
 * One group's Stage A training thread. The host gives it a view of the
 * SHARED tensor buffer; it never owns those weights and uses no locks.
 * Its lesson heads are private to this group.
 */
import { SharedBrainWeights }
  from "../brain/learning/shared-weights.js";
import { BootGroupRunner } from "./boot-group-runner.js";
import { TASKS, taskInputSize, taskOutputSize }
  from "./boot-curriculum.js";
import { loadTensorMap } from "../brain/tensors/tensor-map.js";
import {
  type BootWorkerInit, type BootWorkerProgress, type BootWorkerStop,
} from "./boot-pretrain.js";

type Incoming = BootWorkerInit | BootWorkerStop;

let runner: BootGroupRunner | null = null;
let lastProgressAt = 0.0;

function postProgress(force: boolean = false): void {
  if (runner === null) {
    return;
  }
  const now = performance.now();
  if (!force && now - lastProgressAt < 50.0) {
    return;
  }
  lastProgressAt = now;
  const message: BootWorkerProgress = {
    type: "progress", snapshot: runner.snapshot(),
  };
  self.postMessage(message);
}

function loop(): void {
  if (runner === null || runner.done) {
    return;
  }
  const report = (): void => { postProgress(); };
  if (runner.group === 0) {
    runner.runTensorIterations(1, report);
  } else {
    runner.runTensorIterations(runner.options.tensorIterations, report);
    runner.runLessonPass(report);
  }
  postProgress(true);
  setTimeout(loop, 0);
}

self.onmessage = (event: MessageEvent<Incoming>): void => {
  const message = event.data;
  if (message.type === "init") {
    const options = {
      ...message.options,
      tensorMap: loadTensorMap(message.options.tensorMap),
    };
    const shared = new SharedBrainWeights(TASKS.map((spec) => ({
      inputSize: taskInputSize(spec.task, options.tensorMap),
      hiddenSize: options.hiddenSize,
      outputSize: taskOutputSize(spec.task),
    })), message.buffer);
    runner = new BootGroupRunner(message.group, shared, options, false);
    postProgress(true);
    loop();
    return;
  }
  if (runner !== null) {
    runner.stop();
  }
  self.close();
};
