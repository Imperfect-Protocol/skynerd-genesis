/** Takeoff design trials: compare absolute policy, direct impulse target,
 *  and raw-target demand + rate-limited force servo on the instructor
 *  takeoff trajectory. Run: node tools/takeoff-design-trials.mjs */
import { register } from "node:module";
register("./graphics-loader.mjs", import.meta.url);
const { buildLessonDataset, normalizedControls } = await import("../build/src/app/lesson-samples.js");
const { makeSchool } = await import("../build/src/app/boot-curriculum.js");
const { InstructorTwin } = await import("../build/src/learning/school.js");
const { PatternPolicy } = await import("../build/src/brain/learning/pattern-policy.js");

const school = makeSchool();
const ds = buildLessonDataset(school, "takeoff", Number.MAX_SAFE_INTEGER);
const lesson = school.lessons.get("takeoff");
const twin = new InstructorTwin(lesson);
const raws = [];
while (twin.flying) {
  twin.observe();
  raws.push(Array.from(twin.lastRaw));
  twin.step(school);
}
const samples = ds.samples;
const controls = samples.map((s) => normalizedControls(s.controls));
const prevs = samples.map((s) => normalizedControls(s.previousControls));
const rawNs = raws.map((r) => normalizedControls(r));
const rateN = [
  0.25 / 200 * 2 / 0.7, 0.25 / 200 * 2 / 0.7,
  0.25 / 200 * 2 / 0.7, 0.25 / 200 * 2 / 1.0,
];

function report(label, predFn) {
  const errs = [0, 0, 0, 0];
  const max = [0, 0, 0, 0];
  for (let i = 0; i < samples.length; i++) {
    const pred = predFn(i);
    const target = controls[i];
    for (let c = 0; c < 4; c++) {
      const e = Math.abs(pred[c] - target[c]) / 2;
      errs[c] += e / samples.length;
      if (e > max[c]) max[c] = e;
    }
  }
  console.log(label, "acc", errs.map((e) => (1 - e).toFixed(6)),
    "max", max.map((e) => e.toFixed(5)));
}
function train(features, targets) {
  const policy = new PatternPolicy(features[0].length, 4, 25, 5031);
  const entries = samples.map((s, i) => ({
    features: features[i], elementId: s.elementId, target: targets[i],
  }));
  for (let p = 0; p < 12; p++) {
    policy.trainBatch(entries, {
      learningRate: 0.02, hebbianRate: 0.001, epochs: 20,
      primaryWeight: 4.0,
    });
  }
  return policy;
}
const baseFeat = samples.map((s) => s.pattern);
const featPrev = samples.map((s, i) => [...s.pattern, ...prevs[i]]);
const deltas = controls.map((t, i) => t.map((v, c) => v - prevs[i][c]));

const pA = train(baseFeat, controls);
report("A absolute pattern", (i) => pA.predict(baseFeat[i], samples[i].elementId));

const pB = train(featPrev, deltas);
let uB = prevs[0].slice();
const predB = [];
for (let i = 0; i < samples.length; i++) {
  const d = pB.predict(featPrev[i], samples[i].elementId);
  for (let c = 0; c < 4; c++) {
    uB[c] = Math.max(-1, Math.min(1,
      uB[c] + Math.max(-rateN[c], Math.min(rateN[c], d[c]))));
  }
  predB.push(uB.slice());
}
report("B impulse target integrated", (i) => predB[i]);

const demand = rawNs.map((r, i) => r.map((v, c) => v - prevs[i][c]));
const pC = train(featPrev, demand);
let uC = prevs[0].slice();
const predC = [];
for (let i = 0; i < samples.length; i++) {
  const d = pC.predict(featPrev[i], samples[i].elementId);
  for (let c = 0; c < 4; c++) {
    uC[c] = Math.max(-1, Math.min(1,
      uC[c] + Math.max(-rateN[c], Math.min(rateN[c], d[c]))));
  }
  predC.push(uC.slice());
}
report("C raw demand integrated", (i) => predC[i]);

const pD = train(featPrev, rawNs);
let uD = prevs[0].slice();
const predD = [];
for (let i = 0; i < samples.length; i++) {
  const raw = pD.predict(featPrev[i], samples[i].elementId);
  for (let c = 0; c < 4; c++) {
    const d = raw[c] - uD[c];
    uD[c] = Math.max(-1, Math.min(1,
      uD[c] + Math.max(-rateN[c], Math.min(rateN[c], d))));
  }
  predD.push(uD.slice());
}
report("D raw absolute + servo", (i) => predD[i]);

const pE = train(baseFeat, rawNs);
let uE = prevs[0].slice();
const predE = [];
for (let i = 0; i < samples.length; i++) {
  const raw = pE.predict(baseFeat[i], samples[i].elementId);
  for (let c = 0; c < 4; c++) {
    const d = raw[c] - uE[c];
    uE[c] = Math.max(-1, Math.min(1,
      uE[c] + Math.max(-rateN[c], Math.min(rateN[c], d))));
  }
  predE.push(uE.slice());
}
report("E raw absolute pattern only + servo", (i) => predE[i]);

const pF = train(baseFeat, deltas);
let uF = prevs[0].slice();
const predF = [];
for (let i = 0; i < samples.length; i++) {
  const d = pF.predict(baseFeat[i], samples[i].elementId);
  for (let c = 0; c < 4; c++) {
    uF[c] = Math.max(-1, Math.min(1,
      uF[c] + Math.max(-rateN[c], Math.min(rateN[c], d[c]))));
  }
  predF.push(uF.slice());
}
report("F impulse delta pattern only", (i) => predF[i]);
