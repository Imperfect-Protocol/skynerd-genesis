/**
 * Gap-closure experiment tests: differential-Hebbian baseline,
 * conjunction/context gating, Appendix A.7 scheduler comparison and
 * Appendix B.13 STDP sweeps.
 */
import { check, section, finish } from "./harness.js";
import { DifferentialHebbian }
  from "../src/brain/learning/differential-hebbian.js";
import { ConjunctionGate }
  from "../src/brain/learning/conjunction.js";
import {
  recordActivationSequence, runSchedulerComparison, SCHEDULER_MODES,
  formatSchedulerReport,
} from "../src/brain/temporal/scheduler-comparison.js";
import {
  runTraceTimingSweep, runDelayRobustness, formatSweepReport,
} from "../src/brain/evaluation/stdp-sweeps.js";
import { LearnedServoMap }
  from "../src/brain/learning/servo-map.js";
import { RewardModulatedHebbian }
  from "../src/brain/learning/reward-modulated-hebbian.js";
import { ServoTensor } from "../src/brain/tensors/servo.js";
import { FlightTensor } from "../src/brain/tensors/flight.js";
import { EnergyTensor } from "../src/brain/tensors/energy.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import { SensorFrame, UNITS, FRAMES, type ChannelReading }
  from "../src/brain/adapters/sensor-frame.js";
import { episodeId, frameId, sensorId, decisionId }
  from "../src/brain/core/ids.js";

section("continuous differential-Hebbian baseline (STDP-06)");
{
  const config = {
    learningRate: 0.2, minWeight: -5, maxWeight: 5, traceTauS: 0.5,
    dt: 0.02,
  };
  const causal = new DifferentialHebbian(config);
  causal.update("P->Q", 0.0, 0.0, 0);
  causal.update("P->Q", 1.0, 0.0, 1);
  causal.update("P->Q", 1.0, 1.0, 2);
  check("causal order (x rises before y) yields positive weight",
    causal.weight("P->Q") > 0);
  const anti = new DifferentialHebbian(config);
  anti.update("P->Q", 0.0, 0.0, 0);
  anti.update("P->Q", 0.0, 1.0, 1);
  anti.update("P->Q", 1.0, 1.0, 2);
  check("anti-causal order yields negative weight", anti.weight("P->Q") < 0);
  const coincident = new DifferentialHebbian(config);
  coincident.update("P->Q", 0.0, 0.0, 0);
  coincident.update("P->Q", 1.0, 1.0, 1);
  check("simultaneous change yields zero update",
    coincident.weight("P->Q") === 0);
  const bounded = new DifferentialHebbian(config);
  for (let i = 0; i < 200; i++) {
    bounded.update("P->Q", i % 2, 0, i);
    bounded.update("P->Q", i % 2, 1, i);
  }
  check("differential-Hebbian weights stay bounded",
    Math.abs(bounded.weight("P->Q")) <= 5);
  const restored = new DifferentialHebbian(config);
  restored.restore(JSON.parse(JSON.stringify(causal.snapshot())));
  check("snapshot round-trip preserves weight",
    restored.weight("P->Q") === causal.weight("P->Q"));
}

section("conjunction/context gating (STDP-05)");
{
  const gate = new ConjunctionGate([
    { name: "stall-risk", constituents: ["pitch-up", "low-energy-margin"],
      target: "stall-risk" },
  ], 0.5);
  const onlyPitch = new Map([["pitch-up", 0.9], ["low-energy-margin", 0.1]]);
  const onlyEnergy = new Map([["pitch-up", 0.1],
    ["low-energy-margin", 0.9]]);
  const both = new Map([["pitch-up", 0.9], ["low-energy-margin", 0.8]]);
  check("single constituent alone never activates the conjunction",
    gate.active(onlyPitch).length === 0
    && gate.active(onlyEnergy).length === 0);
  const active = gate.active(both);
  check("joint activation produces the gated context feature",
    active.length === 1
    && active[0].key === "AND(pitch-up,low-energy-margin)->stall-risk"
    && active[0].score > 0.5);
}

section("Appendix A.7: legacy scheduler vs local temporal models");
{
  const sequence = recordActivationSequence(51, 240);
  const first = runSchedulerComparison(sequence);
  const second = runSchedulerComparison(sequence);
  check("all six modes run from the same recorded episode",
    SCHEDULER_MODES.every((mode) => first.modes[mode] !== undefined));
  check("comparison is deterministic for the same sequence",
    first.deterministicHash === second.deterministicHash
    && JSON.stringify(first.modes) === JSON.stringify(second.modes));
  check("per-neuron preserves ordering and misses no scripted event",
    first.modes.per_neuron_traces.orderingPreservation === 1
    && first.modes.per_neuron_traces.missedEventRate === 0
    && first.modes.per_neuron_traces.localPairJitterTicks === 0);
  check("legacy tensor-wide delay varies with aggregate load",
    first.modes.legacy_tensor_scheduler.localPairJitterTicks > 0
    && first.modes.legacy_tensor_scheduler.bounded);
  check("projection-delay mode reports delayed arrivals",
    first.modes.per_neuron_plus_projection_delay.eventCount > 0
    && first.modes.per_neuron_plus_projection_delay.orderingPreservation
      === 1);
  check("history-axis and EMA-readout modes report readouts",
    first.modes.temporal_history_axis.eventCount > 0
    && first.modes.ema_readout.emaReadoutFinal !== null
    && first.modes.ema_readout.eventCount
      === first.modes.per_neuron_traces.eventCount);
  const report = formatSchedulerReport(first);
  check("single comparison report includes both baseline and local models",
    report.includes("legacy_tensor_scheduler")
    && report.includes("per_neuron_traces")
    && report.includes(first.deterministicHash));
}

section("Appendix B.13: timing and delay sweeps");
{
  const timing = runTraceTimingSweep();
  const again = runTraceTimingSweep();
  check("timing sweep covers grid and is deterministic",
    timing.rows.length === 9 && timing.hash === again.hash
    && timing.best.score === 5);
  const delay = runDelayRobustness(7);
  const delayAgain = runDelayRobustness(7);
  check("delay robustness sweep is deterministic",
    delay.hash === delayAgain.hash && delay.rows.length === 15);
  const zeroDelay = delay.rows.find((row) =>
    row.delayTicks === 0 && row.jitterTicks === 0)!;
  const depressionDelay = delay.rows.find((row) =>
    row.delayTicks === 10 && row.jitterTicks === 0)!;
  const outsideDelay = delay.rows.find((row) =>
    row.delayTicks === 20 && row.jitterTicks === 0)!;
  check("delay sweep shows LTP, LTD and outside-window zero regimes",
    zeroDelay.positiveRate === 1
    && depressionDelay.negativeRate === 1
    && outsideDelay.zeroRate === 1);
  const report = formatSweepReport(timing, delay);
  check("sweep report includes both sweeps and hashes",
    report.includes(timing.hash) && report.includes(delay.hash)
    && report.includes("Delay robustness"));
}

section("guarded learned servo bias: sim_experiment only, bounded");
{
  const config = {
    learningRate: 0.5,
    eligibility: { shortTauS: 0.5, longTauS: 2.0 },
    bounds: { minWeight: -5.0, maxWeight: 5.0, initialWeight: 0.0 },
    dt: 0.02, tauSelect: "long" as const,
  };
  const values: Record<string, number> = {
    altitude: 1500, airspeed: 38, vertical_speed: 0, throttle_position: 0.8,
    aoa: 0.05, sideslip: 0, roll_rate: 0, yaw_rate: 0, load_factor: 1,
    pitch: 0, bank: 0, heading: 0, ground_track: 0, turn_coordinator: 0,
  };
  const readings = new Map<string, ChannelReading>();
  for (const [name, value] of Object.entries(values)) {
    readings.set(name, { value, valid: true, unit: UNITS.metres,
      frame: FRAMES.world, confidence: 1, source: sensorId("test") });
  }
  const frame = new SensorFrame(episodeId("servo-map"), frameId("s0"), 0,
    0.02, readings);
  const flight = new FlightTensor(DEFAULT_PROFILE)
    .observe(frame, frameId("s0"));
  const energy = new EnergyTensor(DEFAULT_PROFILE)
    .observe(frame, frameId("s0"));
  const reference = {
    decisionId: decisionId("d0"), simTick: 0, source: "mission" as const,
    mode: "navigate", desiredTrackRad: 0, desiredAltitudeDeltaM: 0,
    desiredSpeedRegime: 3, recoveryProfile: null, constraintsApplied: [],
    reason: "MISSION_ACCEPTED" as const, missionProposalId: "m",
    intuitionProposalId: "i", agreement: "agree" as const, rejected: [],
    learningAllowed: true,
  };
  const contextKeys = ["EnergyTensor.StallMargin.0",
    "FlightTensor.PitchClass.3"];
  const learnedStore = new RewardModulatedHebbian(config, "sim_experiment");
  // Strong positive association from context to idle power (class 0).
  for (const source of contextKeys) {
    const key = learnedStore.coactivate(source, "ServoTensor.PowerDemand.0",
      0, 1.0);
    learnedStore.trace.increment(key, 0, 9.0);
    learnedStore.applyModulator(1.0, 0);
  }
  const baseServo = new ServoTensor(DEFAULT_PROFILE);
  const baseline = baseServo.step({ tick: 0, reference, flight,
    energy }, frameId("s1"), 0.2);
  const experimentServo = new ServoTensor(DEFAULT_PROFILE);
  const experiment = experimentServo.step({
    tick: 0, reference, flight, energy,
    learned: {
      map: new LearnedServoMap(learnedStore.store, "sim_experiment",
        { gain: 0.25, maxAbsDelta: 0.2 }),
      contextKeys,
    },
  }, frameId("s2"), 0.2);
  check("sim_experiment learned bias changes power demand within bounds",
    experiment.powerDemand < baseline.powerDemand
    && Math.abs(experiment.powerDemand - baseline.powerDemand) <= 0.2 + 1e-9
    && experiment.powerDemand >= 0 && experiment.powerDemand <= 1);
  const shadowServo = new ServoTensor(DEFAULT_PROFILE);
  const shadow = shadowServo.step({
    tick: 0, reference, flight, energy,
    learned: {
      map: new LearnedServoMap(learnedStore.store, "shadow",
        { gain: 0.25, maxAbsDelta: 0.2 }),
      contextKeys,
    },
  }, frameId("s3"), 0.2);
  check("shadow mode never alters control outputs",
    shadow.powerDemand === baseline.powerDemand
    && JSON.stringify([...shadow.leverTargets])
      === JSON.stringify([...baseline.leverTargets]));
  check("learned bias never bypasses output bounds/rate limits",
    [...experiment.leverTargets].every((value, channel) =>
      value >= -0.35 - 1e-12 && value <= (channel === 3 ? 1.0 : 0.35) + 1e-12));
}

finish("brain-gap-experiments.test");
