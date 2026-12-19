/**
 * M9 tests: eligibility traces in simulation time, reward-modulated
 * Hebbian updates, mode invariants (off/shadow/sim_experiment),
 * anti-Hebbian group scope, and checkpoint save/load.
 */
import { check, section, finish } from "./harness.js";
import {
  RewardModulatedHebbian, type HebbianConfig,
} from "../src/brain/learning/reward-modulated-hebbian.js";
import {
  AntiHebbianCompetition,
} from "../src/brain/learning/anti-hebbian.js";
import { EligibilityTrace }
  from "../src/brain/learning/eligibility-trace.js";
import { BrainFlight } from "../src/brain/adapters/brain-flight.js";
import { EpisodeReplay } from "../src/brain/adapters/recorder.js";
import { episodeId } from "../src/brain/core/ids.js";

const dt = 0.02;
const baseConfig: HebbianConfig = {
  learningRate: 0.1,
  eligibility: { shortTauS: 0.5, longTauS: 2.0 },
  bounds: { minWeight: -5.0, maxWeight: 5.0, initialWeight: 0.0 },
  dt,
  tauSelect: "short",
};

section("simulation-time trace decay matches the analytic exponential");
{
  const trace = new EligibilityTrace({ shortTauS: 0.5, longTauS: 2.0 }, dt);
  trace.increment("a->b", 0, 1.0);
  const at50 = trace.value("a->b", 50);
  const expectedShort = Math.exp(-(50 * dt) / 0.5);
  const expectedLong = Math.exp(-(50 * dt) / 2.0);
  check("short trace matches exp(-dt/tau_short)",
    Math.abs(at50.short - expectedShort) < 1e-12);
  check("long trace matches exp(-dt/tau_long)",
    Math.abs(at50.long - expectedLong) < 1e-12);
  check("decay depends only on tick difference (sim time)",
    Math.abs(trace.value("a->b", 100).short
      - Math.exp(-(100 * dt) / 0.5)) < 1e-12);
}

section("co-activity creates trace but not weight; modulators update");
{
  const hebbian = new RewardModulatedHebbian(baseConfig, "sim_experiment");
  const key = hebbian.coactivate("P.x", "Q.y", 0, 1.0);
  check("co-activity leaves weight unchanged",
    hebbian.store.get(key) === 0.0
    && hebbian.trace.value(key, 0).short === 1.0);
  check("zero modulator leaves weight unchanged",
    hebbian.applyModulator(0.0, 0).length === 0
    && hebbian.store.get(key) === 0.0);
  const positive = hebbian.applyModulator(1.0, 0);
  check("positive modulator increases eligible weight",
    positive.length === 1 && hebbian.store.get(key) > 0.0
    && hebbian.store.get(key) <= baseConfig.bounds.maxWeight);
  const negative = hebbian.applyModulator(-1.0, 0);
  check("negative modulator decreases eligible weight",
    negative.length === 1
    && negative[0].after < negative[0].before);
  // Bounds hold under repeated large updates.
  for (let i = 0; i < 200; i++) {
    hebbian.trace.increment(key, 0, 1.0);
    hebbian.applyModulator(5.0, 0);
  }
  check("weights stay inside configured bounds",
    hebbian.store.get(key) === baseConfig.bounds.maxWeight);
}

section("delayed reward updates only traces still eligible");
{
  const hebbian = new RewardModulatedHebbian(baseConfig, "sim_experiment");
  const key = hebbian.coactivate("P.x", "Q.y", 0, 1.0);
  // Much later in sim time: trace has decayed toward zero.
  const updates = hebbian.applyModulator(1.0, 500);
  check("delayed reward still applies but only the decayed trace",
    updates.length === 1
    && updates[0].eligibility < 1e-3
    && Math.abs(hebbian.store.get(key) - 0.1 * updates[0].eligibility) < 1e-12);
  // After pruning, vanished traces no longer update.
  hebbian.trace.prune(2000);
  check("vanished traces update nothing",
    hebbian.applyModulator(1.0, 2000).length === 0);
}

section("anti-Hebbian changes only explicitly designated groups");
{
  const competition = new AntiHebbianCompetition([
    { name: "heading-sectors", members: ["h.0->x", "h.1->x", "h.2->x"] },
  ], 0.5, true);
  const hebbian = new RewardModulatedHebbian(baseConfig, "sim_experiment");
  hebbian.store.set("h.0->x", 4.0);
  hebbian.store.set("h.1->x", 4.0);
  hebbian.store.set("h.2->x", 4.0);
  hebbian.store.set("unrelated->x", 4.0);
  const updates = competition.compete("h.0->x", 10, hebbian.store);
  check("only group members other than the winner change",
    updates.length === 2
    && updates.every((u) => u.key === "h.1->x" || u.key === "h.2->x")
    && hebbian.store.get("unrelated->x") === 4.0
    && hebbian.store.get("h.0->x") === 4.0);
  check("group members move toward baseline, not below",
    hebbian.store.get("h.1->x") < 4.0 && hebbian.store.get("h.1->x") >= 0.0);
  const disabled = new AntiHebbianCompetition(
    [{ name: "g", members: ["a", "b"] }], 0.5, false);
  check("disabled competition changes nothing",
    disabled.compete("a", 10, hebbian.store).length === 0);
  check("keys outside groups are never touched",
    competition.compete("unrelated->x", 10, hebbian.store).length === 0);
}

section("learning mode off has no trace or weight change");
{
  const off = new RewardModulatedHebbian(baseConfig, "off");
  const key = off.coactivate("P.x", "Q.y", 0, 1.0);
  check("off creates no trace", off.trace.value(key, 0).short === 0.0);
  check("off applies no updates", off.applyModulator(1.0, 0).length === 0
    && off.store.get(key) === 0.0 && off.updates.length === 0
    && off.proposed.length === 0);
}

section("checkpoint save/load preserves exact weights, traces, version");
{
  const hebbian = new RewardModulatedHebbian(baseConfig, "sim_experiment");
  hebbian.coactivate("P.x", "Q.y", 0, 1.0);
  hebbian.applyModulator(0.8, 10);
  const snapshot = hebbian.snapshot();
  const json = JSON.stringify(snapshot);
  const restored = new RewardModulatedHebbian(baseConfig, "sim_experiment");
  restored.restore(JSON.parse(json));
  check("weights preserved exactly",
    restored.store.get("P.x->Q.y") === hebbian.store.get("P.x->Q.y"));
  check("traces preserved exactly",
    restored.trace.value("P.x->Q.y", 10).short
    === hebbian.trace.value("P.x->Q.y", 10).short
    && restored.trace.value("P.x->Q.y", 10).long
    === hebbian.trace.value("P.x->Q.y", 10).long);
  check("version preserved", restored.store.version === hebbian.store.version);
}

section("shadow replay is control-output-identical to learning-off");
{
  const off = new BrainFlight({
    episodeId: episodeId("m9-replay"), seed: 55, ticks: 400,
    learningMode: "off" }).run();
  const shadow = new BrainFlight({
    episodeId: episodeId("m9-replay"), seed: 55, ticks: 400,
    learningMode: "shadow" }).run();
  const offReplay = new EpisodeReplay(off.recorder.toJSONL());
  const shadowReplay = new EpisodeReplay(shadow.recorder.toJSONL());
  let framesIdentical = offReplay.frames.length === shadowReplay.frames.length;
  for (let i = 0; i < offReplay.frames.length && framesIdentical; i++) {
    if (JSON.stringify(offReplay.frames[i].toJSON())
        !== JSON.stringify(shadowReplay.frames[i].toJSON())) {
      framesIdentical = false;
    }
  }
  check("shadow replay frames are byte-identical to learning-off",
    framesIdentical);
  const servosIdentical = JSON.stringify(
    off.servos.map((s) => [...s.leverTargets]))
    === JSON.stringify(shadow.servos.map((s) => [...s.leverTargets]));
  check("shadow control outputs are identical to learning-off",
    servosIdentical);
  check("shadow records traces/proposals but never mutates weights",
    shadow.hebbian !== null
    && shadow.hebbian!.trace.keys().length > 0
    && shadow.hebbian!.proposed.length > 0
    && shadow.hebbian!.updates.length === 0
    && shadow.hebbian!.store.keys().length === 0);
  // Direct shadow-mode check: proposal logged, weight untouched.
  const shadowUnit = new RewardModulatedHebbian(baseConfig, "shadow");
  shadowUnit.coactivate("P.x", "Q.y", 0, 1.0);
  shadowUnit.applyModulator(1.0, 0);
  check("shadow proposal recorded without mutating the weight store",
    shadowUnit.proposed.length === 1
    && shadowUnit.updates.length === 0
    && shadowUnit.store.get("P.x->Q.y") === 0.0);
  check("off run has no learning object or outcomes modulation",
    off.hebbian === null);
  const applied = new BrainFlight({
    episodeId: episodeId("m9-experiment"), seed: 55, ticks: 400,
    learningMode: "sim_experiment" }).run();
  check("sim_experiment applies bounded weight updates",
    applied.hebbian !== null
    && applied.hebbian!.updates.length > 0
    && applied.hebbian!.updates.every((u) =>
      u.after >= -5.0 && u.after <= 5.0));
}

finish("brain-learning.test");
