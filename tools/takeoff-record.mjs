/** Train and self-test the deltified takeoff policy.
 *
 * The instructor's flight supplies (inputs -> expected raw control action)
 * samples. The policy is then run ON ITS OWN (Solo:AI) with its rate-limited
 * force servo; its applied Steering Y is compared against the instructor
 * twin at the same 10 ms ticks. If the own-flight error is not close enough,
 * the own-flight states are added with the instructor's expected raw
 * actions and training repeats.
 *
 * Usage:
 *   node tools/takeoff-record.mjs [iterations=8] [thresholdRad=0.001]
 *     [successFraction=0.03] [successMaxRad=0.015]
 *     [successMeanRad=0.001] [demoWeight=1] [ridge=1e-8]
 */
import { register } from "node:module";
import { mkdirSync, writeFileSync } from "node:fs";
register("./graphics-loader.mjs", import.meta.url);
const { DEFAULT_TENSOR_MAP } = await import("../build/src/brain/tensors/tensor-map.js");
const { hashStable } = await import("../build/src/brain/core/hash.js");
const {
  buildLessonDataset, normalizedControls, normalizedRawControls,
  CONTROL_LABELS, LiveLessonPatternBrain, observeLessonFrameFor,
} = await import("../build/src/app/lesson-samples.js");
const { makeSchool } = await import("../build/src/app/boot-curriculum.js");
const { PatternPolicy } = await import("../build/src/brain/learning/pattern-policy.js");
const { serializePatternPolicyCsv } =
  await import("../build/src/brain/learning/pattern-policy-csv.js");
const {
  ELEMENT_VOCABULARY, InstructorTwin, PhaseCursor, startCommandsFor,
  stepMachine, SCHOOL_DT,
} = await import("../build/src/learning/school.js");
const { Aircraft } = await import("../build/src/physics/aircraft.js");

const maxIterations = Number(process.argv[2] ?? 8);
const errorThresholdRad = Number(process.argv[3] ?? 0.001);
const successFraction = Number(process.argv[4] ?? 0.03);
const successMaxRad = Number(process.argv[5] ?? 0.015);
const successMeanRad = Number(process.argv[6] ?? 0.001);
const demoWeight = Math.max(1, Math.floor(Number(process.argv[7] ?? 1)));
const ridge = Number(process.argv[8] ?? 1e-8);

const map = DEFAULT_TENSOR_MAP;
const school = makeSchool();
const lesson = school.lessons.get("takeoff") ?? school.lessons.get("takeoff");
console.time("simulate");
const dataset = buildLessonDataset(school, "takeoff",
  Number.MAX_SAFE_INTEGER, map);
console.timeEnd("simulate");
const samples = dataset.samples;
const labels = map.outputs.map((output) => output.label);
const featureCount = samples[0]?.pattern.length ?? 0;
const elementCount = ELEMENT_VOCABULARY.length;
const limits = map.outputs.map((output) => output.limit);
const toPhysical = (channel, value) =>
  limits[channel][0] + (value + 1) / 2 * (limits[channel][1] - limits[channel][0]);
const toNormalized = (channel, value) =>
  Math.max(-1, Math.min(1,
    2 * (value - limits[channel][0]) / (limits[channel][1] - limits[channel][0]) - 1));
const rates = map.outputs.map((output) => {
  const [low, high] = output.limit;
  const rate = output.channel === "throttle"
    ? map.actuator.maxThrottleRatePerS : map.actuator.maxSurfaceRateRadS;
  return rate * SCHOOL_DT * 2 / (high - low);
});

// The instructor's expected outputs are its raw control decisions from the
// inputs at each tick (before the hand rate limiter).
const demoEntries = samples.map((sample) => ({
  features: sample.pattern,
  elementId: sample.elementId,
  target: normalizedRawControls(sample.rawControls, map),
}));
const policy = new PatternPolicy(featureCount, map.outputs.length,
  elementCount, 5031);

function train(entries) {
  const t0 = Date.now();
  // Exact batch solution of the same input->expected-output backprop
  // objective; Hebbian mistake correction remains in PatternPolicy for
  // residual mistake events.
  policy.fitLeastSquares(entries, ridge);
  return Date.now() - t0;
}

/** Run the policy alone with the force-input servo; compare applied
 *  Steering Y with the instructor twin at the same ticks. */
function selfRun() {
  const aircraft = new Aircraft(lesson.spawn());
  const cursor = new PhaseCursor(lesson.phases, aircraft.body);
  const twin = new InstructorTwin(lesson);
  const live = new LiveLessonPatternBrain(map, policy);
  live.reset(startCommandsFor(lesson.startKind));
  let commands = Float64Array.from(startCommandsFor(lesson.startKind));
  const collected = [];
  const rows = [];
  let ticks = 0, errorSamples = 0, sumError = 0, maxError = 0;
  let twinTicks = 0, alive = true, twinAlive = true;
  while (alive && twinAlive && ticks < 30000) {
    const raw = cursor.phaseTargets(aircraft.body, false);
    const frame = observeLessonFrameFor(aircraft, school.world,
      "live", ticks, SCHOOL_DT);
    const observation = live.observe(ticks, frame, cursor,
      aircraft.body, commands);
    collected.push({
      features: observation.pattern,
      elementId: observation.elementId,
      target: normalizedRawControls(raw, map),
    });
    const prediction = live.predictObserved(observation, commands, SCHOOL_DT);
    const next = Float64Array.from(prediction.controls);
    twin.observe();
    twinAlive = twin.step(school);
    if (twinAlive) {
      const errorRad = next[1] - twin.hand.commands[1];
      sumError += Math.abs(errorRad);
      if (Math.abs(errorRad) > maxError) maxError = Math.abs(errorRad);
      if (Math.abs(errorRad) > errorThresholdRad) errorSamples += 1;
      twinTicks += 1;
      rows.push({
        tick: ticks,
        time_s: +(ticks * 0.01).toFixed(3),
        element: ELEMENT_VOCABULARY[observation.elementId]
          ?? String(observation.elementId),
        phase_index: cursor.index,
        altitude_ft: +(aircraft.body.position.z * 3.28084).toFixed(1),
        instructor_y_rad: +twin.hand.commands[1].toFixed(6),
        ai_y_rad: +next[1].toFixed(6),
        error_y_rad: +errorRad.toFixed(6),
        error_sample: Math.abs(errorRad) > errorThresholdRad ? 1 : 0,
        instructor_y_norm: +toNormalized(1, twin.hand.commands[1]).toFixed(6),
        ai_y_norm: +toNormalized(1, next[1]).toFixed(6),
      });
    }
    commands = next;
    alive = stepMachine(school, aircraft, cursor, commands);
    ticks += 1;
  }
  let peaks = 0, inPeak = false;
  for (const row of rows) {
    if (row.error_sample === 1 && !inPeak) { peaks += 1; inPeak = true; }
    else if (row.error_sample !== 1) inPeak = false;
  }
  const errorFraction = twinTicks === 0 ? 1 : errorSamples / twinTicks;
  const crashed = !alive && !cursor.finished;
  return {
    ticks, twinTicks, alive, twinAlive, finished: cursor.finished,
    crashed,
    lastElement: cursor.current.name,
    lastAltitudeFt: +(aircraft.body.position.z * 3.28084).toFixed(1),
    errorSamples, errorFraction, peaks,
    meanAbsErrorRad: sumError / Math.max(1, twinTicks),
    maxAbsErrorRad: maxError,
    closeEnough: !crashed && cursor.finished
      && errorFraction <= successFraction
      && maxError <= successMaxRad
      && sumError / Math.max(1, twinTicks) <= successMeanRad,
    collected, rows,
  };
}

/** Open-loop Pair:Instructor trajectory check: run the predicted raw
 *  targets through the same rate limiter on the instructor samples. */
function openLoop() {
  let state = normalizedControls(samples[0]?.previousControls ?? [], map);
  let errorSamples = 0, sumError = 0, maxError = 0;
  for (const sample of samples) {
    const predicted = policy.predict(sample.pattern, sample.elementId);
    const next = state.slice();
    for (let channel = 0; channel < 4; channel++) {
      const desired = Math.max(-1, Math.min(1, predicted[channel]));
      const delta = Math.max(-rates[channel],
        Math.min(rates[channel], desired - state[channel]));
      next[channel] = Math.max(-1, Math.min(1, state[channel] + delta));
    }
    state = next;
    const errorRad = Math.abs(toPhysical(1, state[1]) - sample.controls[1]);
    sumError += errorRad;
    if (errorRad > maxError) maxError = errorRad;
    if (errorRad > errorThresholdRad) errorSamples += 1;
  }
  return {
    samples: samples.length,
    errorSamples,
    errorFraction: errorSamples / samples.length,
    meanAbsErrorRad: sumError / samples.length,
    maxAbsErrorRad: maxError,
  };
}

function metricScore(metrics) {
  return (metrics.finished ? 0 : 100)
    + (metrics.crashed ? 100 : 0)
    + metrics.errorFraction * 10 + metrics.maxAbsErrorRad;
}

const history = [];
let trainMs = train(demoEntries);
let current = selfRun();
let best = { snapshot: policy.snapshot(), metrics: current };
history.push({
  iteration: 0, trainMs, demoEntries: demoEntries.length,
  studentEntries: 0, ...metricsSummary(current),
});
console.log("initial", JSON.stringify(metricsSummary(current)));

for (let iteration = 1; iteration <= maxIterations; iteration++) {
  if (best.metrics.closeEnough) {
    break;
  }
  const studentEntries = current.collected;
  const entries = [];
  for (let weight = 0; weight < demoWeight; weight++) {
    entries.push(...demoEntries);
  }
  entries.push(...studentEntries);
  trainMs = train(entries);
  current = selfRun();
  if (metricScore(current) < metricScore(best.metrics)) {
    best = { snapshot: policy.snapshot(), metrics: current };
  }
  history.push({
    iteration, trainMs, demoEntries: demoEntries.length * demoWeight,
    studentEntries: studentEntries.length, ...metricsSummary(current),
  });
  console.log(`iteration ${iteration}`, JSON.stringify(metricsSummary(current)));
  if (current.closeEnough) {
    break;
  }
}

// Restore and report the best self-run checkpoint.
policy.restore(best.snapshot);
const finalRun = best.metrics;
const finalOpenLoop = openLoop();

const snapshot = policy.snapshot();
const weightsPath = "weights/takeoff-pattern-policy.csv";
mkdirSync("weights", { recursive: true });
mkdirSync("experiments/results", { recursive: true });
writeFileSync(weightsPath, serializePatternPolicyCsv(snapshot, {
  name: "takeoff-initial",
  mapVersion: map.version,
  mapHash: hashStable(map.config),
  featureCount,
}));

const absError = new Array(limits.length).fill(0);
const maxError = new Array(limits.length).fill(0);
let climb1000Tick = null;
for (let index = 0; index < samples.length; index++) {
  const sample = samples[index];
  const predicted = policy.predict(sample.pattern, sample.elementId);
  const target = normalizedRawControls(sample.rawControls, map);
  for (let channel = 0; channel < limits.length; channel++) {
    const error = Math.abs(predicted[channel] - target[channel]);
    absError[channel] += error / 2 / samples.length;
    if (error > maxError[channel]) maxError[channel] = error;
  }
  if (climb1000Tick === null
      && ELEMENT_VOCABULARY[sample.elementId] === "level off") {
    climb1000Tick = index;
  }
}
const accuracy = absError.map((error) => Math.max(0, 1 - error));

const csv = [
  "tick,time_s,element,phase_index,altitude_ft,instructor_y_rad,ai_y_rad,error_y_rad,error_sample,instructor_y_norm,ai_y_norm",
  ...finalRun.rows.map((row) => [
    row.tick, row.time_s, row.element, row.phase_index, row.altitude_ft,
    row.instructor_y_rad, row.ai_y_rad, row.error_y_rad, row.error_sample,
    row.instructor_y_norm, row.ai_y_norm,
  ].join(",")),
].join("\n") + "\n";
writeFileSync("experiments/results/takeoff-steering-y.csv", csv);

const report = {
  lesson: "takeoff",
  samples: samples.length,
  climb1000Tick,
  duration_s: +(samples.length * 0.01).toFixed(3),
  training: {
    solver: "least-squares backprop objective + on-policy self-run rounds",
    iterations: history.length - 1, demoWeight, ridge,
    successFraction, successMaxRad, successMeanRad,
    seed: 5031, sampleIntervalMs: 10,
  },
  channels: labels.map((label, index) => ({
    label,
    accuracy: accuracy[index],
    maxNormalizedError: maxError[index],
  })),
  steeringY: {
    accuracy: accuracy[1],
    maxNormalizedError: maxError[1],
    meanAbsoluteErrorRad: finalRun.meanAbsErrorRad,
  },
  errorThresholdRad,
  errorSamples: finalRun.errorSamples,
  errorFraction: finalRun.errorFraction,
  peakCount: finalRun.peaks,
  selfRun: metricsSummary(finalRun),
  openLoop: finalOpenLoop,
  closeEnough: finalRun.closeEnough,
  history,
  checkpoint: weightsPath,
  trace: "experiments/results/takeoff-steering-y.csv",
};
writeFileSync("experiments/results/takeoff-instructor-vs-ai-report.json",
  JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify({
  closeEnough: finalRun.closeEnough,
  selfRun: metricsSummary(finalRun),
  openLoop: finalOpenLoop,
  weights: weightsPath,
}, null, 2));

function metricsSummary(metrics) {
  return {
    ticks: metrics.ticks,
    twinTicks: metrics.twinTicks,
    alive: metrics.alive,
    twinAlive: metrics.twinAlive,
    finished: metrics.finished,
    crashed: metrics.crashed,
    lastElement: metrics.lastElement,
    lastAltitudeFt: metrics.lastAltitudeFt,
    errorSamples: metrics.errorSamples,
    errorFraction: +metrics.errorFraction.toFixed(5),
    peaks: metrics.peaks,
    meanAbsErrorRad: +metrics.meanAbsErrorRad.toFixed(6),
    maxAbsErrorRad: +metrics.maxAbsErrorRad.toFixed(6),
    closeEnough: metrics.closeEnough,
  };
}
