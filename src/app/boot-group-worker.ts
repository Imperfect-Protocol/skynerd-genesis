/**
 * One group's Stage A training thread. The host gives it a view of the
 * SHARED tensor buffer; it never owns those weights and uses no locks.
 * Its lesson heads are private to this group.
 */
import { FEATURE_CHANNELS, TASK_LABELS }
  from "../brain/learning/pretraining.js";
import { SharedBrainWeights }
  from "../brain/learning/shared-weights.js";
import { BootGroupRunner } from "./boot-group-runner.js";
import { TASKS } from "./boot-curriculum.js";
import {
  type BootWorkerInit, type BootWorkerProgress, type BootWorkerStop,
} from "./boot-pretrain.js";

type Incoming = BootWorkerInit | BootWorkerStop;

let runner: BootGroupRunner | null = null;

function loop(): void {
  if (runner === null || runner.done) {
    return;
  }
  if (runner.group === 0) {
    runner.runTensorIterations(1);
  } else {
    runner.runTensorIterations(runner.options.tensorIterations);
    runner.runLessonPass();
  }
  const message: BootWorkerProgress = {
    type: "progress", snapshot: runner.snapshot(),
  };
  self.postMessage(message);
  setTimeout(loop, 0);
}

self.onmessage = (event: MessageEvent<Incoming>): void => {
  const message = event.data;
  if (message.type === "init") {
    const shared = new SharedBrainWeights(TASKS.map((spec) => ({
      inputSize: FEATURE_CHANNELS.length,
      hiddenSize: message.options.hiddenSize,
      outputSize: TASK_LABELS[spec.task].length,
    })), message.buffer);
    runner = new BootGroupRunner(message.group, shared, message.options,
      false);
    loop();
    return;
  }
  if (runner !== null) {
    runner.stop();
  }
  self.close();
};
