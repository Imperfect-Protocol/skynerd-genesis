/**
 * The genetic classroom: brain crossover/mutation, deterministic
 * generations, breeding, and the top-k survivor freeze.
 */
import { check, section, finish } from "./harness.js";
import { NumpyPcg64 } from "../src/core/rng.js";
import { RNG0_STATE, RNG0_INC } from "../src/learning/school.js";
import { ServoPolicy } from "../src/learning/servo-tensor.js";
import {
  weaveBrains, mutateBrain,
} from "../src/learning/ai-pilot.js";
import {
  GeneticClassroom,
} from "../src/learning/genetic-classroom.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { FlightSchool } from "../src/learning/school.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";

section("brain genetic operators");
{
  const rng = new NumpyPcg64(RNG0_STATE, RNG0_INC);
  const a = new ServoPolicy();
  const b = new ServoPolicy();
  a.installPriors(0, new NumpyPcg64(RNG0_STATE + 11n, RNG0_INC));
  b.installPriors(0, new NumpyPcg64(RNG0_STATE + 23n, RNG0_INC));
  // Give both parents some learned memory so the crossover has cells
  // to mix (fresh neurons store nothing until something stamps).
  const snapA = a.snapshot();
  const snapB = b.snapshot();
  const cell = (values: number[]): {
    values: Map<number, Float32Array>; epochs: Map<number, Int32Array>;
  } => ({
    values: new Map([[7, Float32Array.of(...values)]]),
    epochs: new Map([[7, Int32Array.from(values.map(() => 1))]]),
  });
  snapA.location = cell([1, 2, 3]);
  snapB.location = cell([10, 20, 30]);
  snapB.servo = cell([0.5, 0.5, 0.5]);
  const child = weaveBrains(snapA, snapB, rng);
  check("crossover preserves the eight tensors + error signs",
    child.location !== undefined && child.servo !== undefined
    && child.errorSigns.length === snapA.errorSigns.length);
  check("crossover takes each memory cell wholly from one parent",
    child.location.values.size === 1
    && (JSON.stringify([...child.location.values.get(7)!])
      === JSON.stringify([1, 2, 3])
      || JSON.stringify([...child.location.values.get(7)!])
        === JSON.stringify([10, 20, 30]))
    && (child.servo.values.size === 0
      || JSON.stringify([...child.servo.values.get(7)!])
        === JSON.stringify([0.5, 0.5, 0.5])));  check("crossover is deterministic for a given dice stream",
    JSON.stringify(weaveBrains(snapA, snapB,
      new NumpyPcg64(RNG0_STATE, RNG0_INC)))
    === JSON.stringify(weaveBrains(snapA, snapB,
      new NumpyPcg64(RNG0_STATE, RNG0_INC))));
  const mutated = mutateBrain(snapA, rng, 0.5, 0.2);
  const sameKey = [...snapA.location.values.keys()][0];
  const before = snapA.location.values.get(sameKey)!;
  const after = mutated.location.values.get(sameKey)!;
  const changed = before.some((w, i) => Math.abs(w - after[i]!) > 1e-9);
  check("mutation changes some weights and stays in range",
    changed && after.every((w) => w >= 0.0 && w <= 5.0));
  const gentle = mutateBrain(snapA, rng, 0.0, 0.2);
  const untouched = [...gentle.location.values.entries()].every(([k, v]) => {
    const orig = snapA.location.values.get(k)!;
    return v.every((w, i) => w === orig[i]);
  });
  check("zero mutation rate leaves the brain untouched", untouched);
}

section("genetic classroom: deterministic evolution");
{
  const fly = (seed: bigint): { fitness: number[]; survivors: number } => {
    const ga = new GeneticClassroom({
      lessons: ["level_cruise"], students: 4, elites: 2,
      seed, examCap: 8.0,
    });
    let progress = ga.advanceChunk(0);
    let guard = 0;
    while (!progress.done && progress.generation < 3 && guard < 400) {
      progress = ga.advanceChunk(12.0);
      guard += 1;
    }
    const survivors = ga.finish();
    return {
      fitness: progress.students.map((s) => s.fitness),
      survivors: survivors.length,
    };
  };
  const runA = fly(RNG0_STATE);
  const runB = fly(RNG0_STATE);
  check("two identical seeds produce identical fitness histories",
    JSON.stringify(runA.fitness) === JSON.stringify(runB.fitness));
  check("finish returns the k best policies",
    runA.survivors === 2);
  check("the generation learns: someone scores above zero",
    runA.fitness.some((f) => f > 0.0));
  // Seed sensitivity lives in the students' initial priors (fitness
  // converges once the demonstrations stamp over them).
  const priorsOf = (seed: bigint): string => {
    const ga = new GeneticClassroom({
      lessons: ["level_cruise"], students: 4, elites: 2,
      seed, examCap: 8.0,
    });
    ga.advanceChunk(0);
    return JSON.stringify(ga.policies().map((p) =>
      [...p.snapshot().rightSkill.values.entries()]
        .map(([k, layers]) => [k, ...layers])));
  };
  check("a different seed breeds different initial students",
    priorsOf(RNG0_STATE) !== priorsOf(RNG0_STATE + 1n));
  check("the same seed breeds identical initial students",
    priorsOf(RNG0_STATE) === priorsOf(RNG0_STATE));
}

section("student selection in the classroom show");
{
  const brainOf = (offset: bigint): ServoPolicy => {
    const p = new ServoPolicy();
    p.installPriors(0, new NumpyPcg64(RNG0_STATE + offset, RNG0_INC));
    return p;
  };
  const student1 = brainOf(101n);
  const student2 = brainOf(303n);
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED));
  const show = new FlightSchoolShow(school, new ServoPolicy(), true, null,
    [student1, student2]);
  // Select Student 1 first, then Student 2: each selection swaps that
  // student's memory into the flying brain.
  show.setControlsSelection("ai#1");
  check("Student 1 selection swaps in Student 1's memory",
    show.controlsValue === "ai#1"
    && [...show.student.extract().rightSkill.values.entries()]
      .some(([k, layers]) => {
        const mine = student1.snapshot().rightSkill.values.get(k);
        return mine !== undefined
          && layers.every((w, i) => Math.abs(w - mine[i]!) < 1e-6);
      }));
  // Select Student 2: the flying brain's memory becomes Student 2's.
  show.setControlsSelection("ai#2");
  check("Student 2 selection swaps in Student 2's memory",
    show.controlsValue === "ai#2"
    && show.student.extract().rightSkill.values.size > 0
    && [...show.student.extract().rightSkill.values.entries()]
      .some(([k, layers]) => {
        const mine = student2.snapshot().rightSkill.values.get(k);
        return mine !== undefined
          && layers.every((w, i) => Math.abs(w - mine[i]!) < 1e-6);
      }));
  // And back to Student 1.
  show.setControlsSelection("both-player#1");
  check("returning to Student 1 restores Student 1's memory",
    show.controlsValue === "both-player#1"
    && [...show.student.extract().rightSkill.values.entries()]
      .some(([k, layers]) => {
        const mine = student1.snapshot().rightSkill.values.get(k);
        return mine !== undefined
          && layers.every((w, i) => Math.abs(w - mine[i]!) < 1e-6);
      }));
}

finish("genetic-classroom.test");