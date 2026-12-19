/**
 * M11 tests: deterministic fault injection, force polarity/calibration
 * faults, robustness campaign, out-of-distribution detection and
 * extended-adaptation weight drift bounds.
 */
import { check, section, finish } from "./harness.js";
import {
  SensorFaultInjector, ActuatorFaultInjector,
} from "../src/brain/adapters/fault-injection.js";
import { SimulatorPlant } from "../src/brain/adapters/simulator-adapter.js";
import { withSyntheticForces }
  from "../src/brain/adapters/synthetic-force.js";
import { ControlsTensor }
  from "../src/brain/tensors/controls.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import {
  runRobustnessCampaign, ROBUSTNESS_CASES, detectOutOfDistribution,
} from "../src/brain/evaluation/robustness.js";
import { BrainFlight } from "../src/brain/adapters/brain-flight.js";
import { episodeId, frameId } from "../src/brain/core/ids.js";

const plant = new SimulatorPlant({ episodeId: episodeId("m11"), seed: 3 });
const frames = [plant.observe()];
for (let i = 0; i < 10; i++) {
  frames.push(plant.step([0, 0.02485, 0, 0.8]).frame);
}

section("sensor fault injection is deterministic and explicit");
{
  const noiseA = new SensorFaultInjector({ seed: 9, noiseSigma: 0.05 });
  const noiseB = new SensorFaultInjector({ seed: 9, noiseSigma: 0.05 });
  const a = noiseA.apply(frames[0]);
  const b = noiseB.apply(frames[0]);
  check("noise is reproducible from its seed",
    a.value("pitch") === b.value("pitch")
    && a.value("pitch") !== frames[0].value("pitch"));
  const delayed = new SensorFaultInjector({ seed: 1, delayTicks: 3 });
  delayed.apply(frames[0]);
  delayed.apply(frames[1]);
  delayed.apply(frames[2]);
  const out = delayed.apply(frames[3]);
  check("delay returns the frame from delayTicks earlier",
    out.tick === 0 && out.value("altitude") === frames[0].value("altitude"));
  const dropout = new SensorFaultInjector({ seed: 5,
    dropoutProbability: 1.0 });
  const dropped = dropout.apply(frames[0]);
  check("dropout marks channels invalid with zero confidence",
    [...dropped.readings.values()].every((r) => !r.valid
      && r.confidence === 0));
  const bias = new SensorFaultInjector({ seed: 1,
    bias: { pitch: 0.05 } });
  check("bias shifts the channel value",
    Math.abs(bias.apply(frames[0]).value("pitch")
      - (frames[0].value("pitch") + 0.05)) < 1e-12);
  const stuck = new SensorFaultInjector({ seed: 1,
    stuckChannels: ["pitch"] });
  const first = stuck.apply(frames[0]).value("pitch");
  for (let i = 1; i <= 5; i++) {
    stuck.apply(frames[i]);
  }
  check("stuck channel freezes at its first observed value",
    stuck.apply(frames[6]).value("pitch") === first);
}

section("actuator fault injection: lag, saturation, stuck, reversed");
{
  const lag = new ActuatorFaultInjector({ lagAlpha: 0.5 });
  const first = lag.apply([0, 0, 0, 0.8]);
  const second = lag.apply([0.2, 0, 0, 0.8]);
  check("lag smooths command changes",
    Math.abs(second[0] - 0.1) < 1e-12 && first[0] === 0);
  const sat = new ActuatorFaultInjector({ maxCommandFraction: 0.4 });
  const capped = sat.apply([0.35, -0.35, 0.35, 1.0]);
  check("saturation caps surface and throttle commands",
    Math.abs(capped[0] - 0.14) < 1e-12
    && Math.abs(capped[1] + 0.14) < 1e-12 && capped[3] === 0.4);
  const stuck = new ActuatorFaultInjector({ stuckChannels: [1] });
  stuck.apply([0, 0.1, 0, 0.8]);
  check("stuck actuator channel ignores later commands",
    stuck.apply([0, 0.3, 0, 0.8])[1] === 0.1 && stuck.isFault);
  const reversed = new ActuatorFaultInjector({ reversedChannels: [0] });
  check("reversed channel flips sign",
    reversed.apply([0.2, 0, 0, 0.8])[0] === -0.2);
}

section("force-sensor polarity and calibration faults");
{
  const controls = new ControlsTensor(DEFAULT_PROFILE);
  const base = frames[0];
  const normal = withSyntheticForces(base, {
    pitchForceN: 120, rollForceN: 80, rudderForceN: 100 });
  const inverted = withSyntheticForces(base, {
    pitchForceN: -120, rollForceN: -80, rudderForceN: -100 });
  const normalOut = controls.observe(normal, frameId("fn"));
  const invertedOut = controls.observe(inverted, frameId("fi"));
  check("polarity inversion flips pitch/roll/rudder classes",
    normalOut.activation(controls.pitchLoad.id).dominant === 6
    && invertedOut.activation(controls.pitchLoad.id).dominant === 0
    && normalOut.activation(controls.rollLoad.id).dominant === 6
    && invertedOut.activation(controls.rollLoad.id).dominant === 0);
  const offset = withSyntheticForces(base, {
    pitchForceN: 120 - 95, rollForceN: 80 - 65, rudderForceN: 100 - 100 });
  const offsetOut = controls.observe(offset, frameId("fo"));
  check("calibration offset shifts the classified force",
    offsetOut.activation(controls.pitchLoad.id).dominant
    !== normalOut.activation(controls.pitchLoad.id).dominant);
}

section("robustness campaign: all fault cases run and are reproducible");
{
  const report = runRobustnessCampaign([7, 8], 160);
  const again = runRobustnessCampaign([7, 8], 160);
  check("campaign covers every configured fault case",
    ROBUSTNESS_CASES.every((faultCase) =>
      report.cases[faultCase.name]?.episodes === 2));
  check("campaign is deterministic for the same seeds",
    report.hash === again.hash
    && JSON.stringify(report.cases) === JSON.stringify(again.cases));
  check("campaign reports outcomes and bounded weight drift",
    Object.values(report.cases).every((summary) =>
      Object.values(summary.outcomes).reduce((a, b) => a + b, 0) === 2)
    && report.weightDrift.bounded
    && Number.isFinite(report.weightDrift.meanAbsWeight));
  check("forgetting probe: unrelated activity retains weight, delayed negative modulation forgets",
    report.weightDrift.forgettingProbe.unrelatedRetention === 1
    && report.weightDrift.forgettingProbe.learnedWeight > 0
    && report.weightDrift.forgettingProbe.forgettingRatio > 0
    && report.weightDrift.forgettingProbe.forgettingRatio < 1);
  check("limitations recorded (no real-aircraft safety claim)",
    report.limitations.some((line) => line.includes("real-aircraft")));
  for (const faultCase of ROBUSTNESS_NAMES(report)) {
    const summary = report.cases[faultCase];
    const outcomes = Object.entries(summary.outcomes)
      .map(([k, v]) => `${k}=${v}`).join(",");
    console.log(`  robustness ${faultCase}: ${outcomes} `
      + `fallbackRate=${summary.fallbackRate.mean.toFixed(2)} `
      + `bank=${summary.meanAbsBank.mean.toFixed(3)}`);
  }
  // Actuator fault in closed loop -> configured fallback + frozen learning.
  const faulted = new BrainFlight({
    episodeId: episodeId("m11-act-fault"), seed: 4, ticks: 60,
    learningMode: "sim_experiment",
    actuatorFaults: { stuckChannels: [1] }, record: false }).run();
  check("actuator fault selects configured fallback and freezes learning",
    faulted.decisions.length > 0
    && faulted.decisions.every((d) =>
      d.reason === "FALLBACK_ACTUATOR_FAULT" && !d.learningAllowed)
    && faulted.hebbian!.updates.length === 0);
}

function ROBUSTNESS_NAMES(report: ReturnType<typeof runRobustnessCampaign>):
  string[] {
  return Object.keys(report.cases);
}

section("out-of-distribution detection");
{
  const normal = detectOutOfDistribution(frames[0], DEFAULT_PROFILE);
  check("nominal frame is not out-of-distribution", !normal.ood);
  const extremePlant = new SimulatorPlant({
    episodeId: episodeId("m11-ood"), seed: 1 });
  const extreme = extremePlant.step([0.35, 0, 0, 0.8]).frame;
  const readings = new Map(extreme.readings);
  readings.set("bank", { ...readings.get("bank")!, value: 1.4 });
  readings.set("airspeed", { ...readings.get("airspeed")!, value: 5.0 });
  const { SensorFrame } = requireSensorFrame();
  const oodFrame = new SensorFrame(extreme.episodeId, extreme.frameId,
    extreme.tick, extreme.dt, readings, extreme.truth);
  const ood = detectOutOfDistribution(oodFrame, DEFAULT_PROFILE);
  check("out-of-envelope state flagged with explicit reasons",
    ood.ood && ood.reasons.includes("bank-outside-envelope")
    && ood.reasons.includes("airspeed-outside-envelope"));
}

function requireSensorFrame() {
  return { SensorFrame: SensorFrameCtor };
}

import { SensorFrame as SensorFrameCtor }
  from "../src/brain/adapters/sensor-frame.js";

finish("brain-robustness.test");
