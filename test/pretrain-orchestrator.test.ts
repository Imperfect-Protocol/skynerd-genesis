/**
 * THE PRE-TRAINING ORCHESTRATOR — the class loop (one class = the
 * whole pool of students), the mix-and-match GA between classes (a
 * fresh random sample budget per class; elites survive, the rest are
 * rebred), and the boot table's aggregate numbers. Fully synchronous:
 * the fake workers answer inside postMessage, so no test awaits.
 */
import { check, section, finish } from "./harness.js";
import {
  PretrainOrchestrator, PRETRAIN_STUDENTS, PRETRAIN_ELITES,
  CLASS_BUDGET_MIN, CLASS_BUDGET_MAX,
} from "../src/app/pretrain-orchestrator.js";
import { ServoPolicy } from "../src/learning/servo-tensor.js";
import type { BrainSnapshot } from "../src/learning/servo-tensor.js";

/** A stand-in worker: records what the host sends, lets the test
 *  deliver the worker's answers. No real threads (Node tests). */
class FakeWorker {
  sent: Array<Record<string, unknown>> = [];
  onmessage: ((event: MessageEvent) => void) | null = null;
  postMessage(data: Record<string, unknown>): void {
    this.sent.push(data);
  }
  receive(data: unknown): void {
    this.onmessage?.({ data } as MessageEvent);
  }
  terminate(): void { /* nothing */ }
}

const lessonOf = (_id: number): string => "level_cruise";

section("orchestrator: class loop + GA between classes");
{
  const workers = [0, 1, 2, 3].map(() => new FakeWorker());
  const trainer = new PretrainOrchestrator({
    lessons: ["level_cruise"],
    seed: 12345678901234567n,
    workerFactory: (index) => workers[index] as unknown as Worker,
  });
  trainer.start();
  // init: every worker got its student slice, the pool covers 1..N.
  const initIds = workers.map((worker) =>
    (worker.sent.find((m) => m.type === "init") as {
      students: { id: number }[] }).students.map((s) => s.id));
  const all = initIds.flat().sort((a, b) => a - b);
  check("four workers split the whole pool of students",
    initIds.length === 4 && all.length === PRETRAIN_STUDENTS
    && all.every((id, index) => id === index + 1));

  // The first class: every worker gets the same drawn budget.
  const firstClass = workers.map((worker) =>
    worker.sent.find((m) => m.type === "class") as
      { type: string; budget: number } | undefined);
  check("the class dispatches to every worker",
    firstClass.every((message) => message !== undefined));
  check("the class budget is a fresh draw inside the mix-and-match range",
    firstClass[0] !== undefined
    && firstClass[0].budget >= CLASS_BUDGET_MIN
    && firstClass[0].budget <= CLASS_BUDGET_MAX
    && firstClass.every((message) =>
      message!.budget === firstClass[0]!.budget));

  // Every worker reports its students' class results: fitness = id
  // (so students 6..10 are the elites, 1..5 get rebred).
  const answer = (worker: FakeWorker): void => {
    const init = worker.sent.find((m) => m.type === "init") as {
      students: { id: number }[];
    };
    worker.receive({
      type: "classDone",
      results: init.students.map((student) => ({
        id: student.id,
        fitness: student.id,
        best: [[lessonOf(student.id), student.id]],
        classSamples: 100,
      })),
    });
  };
  for (const worker of workers) {
    answer(worker);
  }

  const progress = trainer.snapshot();
  check("one full class of the pool counts as one iteration",
    progress.iterations === 1 && progress.currentClass === 2);
  check("fitness lands on the right students (the rebred half resets)",
    progress.students.every((student) =>
      student.id <= PRETRAIN_STUDENTS - PRETRAIN_ELITES
        ? student.fitness === 0.0
        : student.fitness === student.id));

  // Breeding shipped setStudents ONLY for the non-elites.
  const updates = workers.flatMap((worker) =>
    worker.sent.filter((m) => m.type === "setStudents") as {
      students: { id: number }[];
    }[]);
  const updatedIds = updates.flatMap((update) =>
    update.students.map((student) => student.id))
    .sort((a, b) => a - b);
  check("the GA rebreds exactly the N-k non-elites",
    JSON.stringify(updatedIds) ===
      JSON.stringify([1, 2, 3, 4, 5]));
  check("the elites' count matches k",
    PRETRAIN_STUDENTS - updatedIds.length === PRETRAIN_ELITES);

  // Done: the ranking is synchronous — by best fitness, k best first.
  const snapshots = workers.flatMap((worker) => {
    const init = worker.sent.find((m) => m.type === "init") as {
      students: { id: number }[];
    };
    return init.students.map((student) => ({
      id: student.id,
      snapshot: new ServoPolicy().snapshot() as BrainSnapshot,
    }));
  });
  const survivors = trainer.rankSurvivors(snapshots);
  check("Done freezes the k best, ranked by best fitness",
    survivors.length === PRETRAIN_ELITES
    && survivors.every((policy) => policy instanceof ServoPolicy));
}

section("orchestrator: the boot table's aggregate numbers");
{
  const workers = [0, 1, 2, 3].map(() => new FakeWorker());
  const trainer = new PretrainOrchestrator({
    lessons: ["level_cruise", "takeoff"],
    seed: 42n,
    workerFactory: (index) => workers[index] as unknown as Worker,
  });
  trainer.start();
  let reported = 0;
  for (const worker of workers) {
    const init = worker.sent.find((m) => m.type === "init") as {
      students: { id: number }[];
    };
    worker.receive({
      type: "progress",
      students: init.students.map((student) => ({
        id: student.id, lesson: "level_cruise", classSamples: 10,
        lessons: [
          { name: "level_cruise", total: 100 * student.id, current: 10 },
          { name: "takeoff", total: 50 * student.id, current: 5 },
        ],
      })),
      gpu: { backend: "cpu", jobsEnqueued: 1, jobsCompleted: 1,
        flushes: 1, samples: 4 },
      tensorFires: {
        total: [1, 2, 3, 4, 5, 6, 7, 8].map((v) => v * (reported + 1)),
        classFires: [1, 1, 1, 1, 1, 1, 1, 1],
      },
    });
    reported += 1;
  }
  const progress = trainer.snapshot();
  // Lesson totals SUM across the whole pool (not per-worker max).
  const cruise = progress.lessons.find((lesson) =>
    lesson.name === "level_cruise");
  const sum = (n: number): number => n * (n + 1) / 2;
  check("per-lesson totals sum every student of the pool",
    cruise !== undefined
    && cruise.total === 100 * sum(PRETRAIN_STUDENTS));
  const cruiseCurrent = progress.lessons.find((lesson) =>
    lesson.name === "level_cruise")?.current ?? 0;
  check("current-class samples sum every student",
    cruiseCurrent === 10 * PRETRAIN_STUDENTS);
  check("tensor fire reports sum across the four workers",
    progress.tensorFires.total[0] === 1 + 2 + 3 + 4
    && progress.tensorFires.classFires[0] === 4);
  check("the GPU schedule backends are reported",
    progress.gpu.length === 4
    && progress.gpu.every((gpu) => gpu.backend === "cpu"));
  check("the class's fill bar moves with the pool's samples",
    progress.fraction > 0.0 && progress.fraction <= 1.0
    && progress.currentClass >= 1);
}

finish("pretrain orchestrator");
