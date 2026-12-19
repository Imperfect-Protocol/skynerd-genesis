/**
 * Robustness, fault and generalisation campaign (M11): runs fault cases
 * on paired seeds, measures extended-adaptation weight drift/forgetting,
 * and reports out-of-distribution detection. Simulator-only research
 * evidence; never a safety or certification claim.
 */
import { type EpisodeId, episodeId } from "../core/ids.js";
import { type AircraftProfile } from "../config/profile.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { BrainFlight, defaultMissionRequest }
  from "../adapters/brain-flight.js";
import { type SensorFaultConfig, type ActuatorFaultConfig }
  from "../adapters/fault-injection.js";
import { type MetricSummary, summarize, hashStable }
  from "./metrics.js";
import { RewardModulatedHebbian }
  from "../learning/reward-modulated-hebbian.js";

export interface RobustnessCase {
  readonly name: string;
  readonly description: string;
  readonly sensorFaults?: (seed: number) => SensorFaultConfig;
  readonly actuatorFaults?: ActuatorFaultConfig;
}

export const ROBUSTNESS_CASES: readonly RobustnessCase[] = [
  { name: "nominal", description: "no injected fault" },
  { name: "sensor_noise", description: "gaussian sensor noise",
    sensorFaults: (seed) => ({ seed, noiseSigma: 0.02 }) },
  { name: "sensor_delay", description: "5-tick sensor delay",
    sensorFaults: (seed) => ({ seed, delayTicks: 5 }) },
  { name: "sensor_dropout", description: "15% per-channel dropout",
    sensorFaults: (seed) => ({ seed, dropoutProbability: 0.15 }) },
  { name: "sensor_bias", description: "pitch/bank calibration bias",
    sensorFaults: (seed) => ({ seed, bias: { pitch: 0.03, bank: -0.03 } }) },
  { name: "sensor_stuck", description: "pitch and airspeed stuck",
    sensorFaults: (seed) => ({ seed,
      stuckChannels: ["pitch", "airspeed"] }) },
  { name: "actuator_lag", description: "first-order actuator lag",
    actuatorFaults: { lagAlpha: 0.35 } },
  { name: "actuator_saturation", description: "commands capped at 40%",
    actuatorFaults: { maxCommandFraction: 0.4 } },
  { name: "actuator_stuck", description: "elevator stuck",
    actuatorFaults: { stuckChannels: [1] } },
  { name: "actuator_reversed", description: "aileron reversed",
    actuatorFaults: { reversedChannels: [0] } },
  { name: "compound", description: "noise + delay + actuator lag",
    sensorFaults: (seed) => ({ seed, noiseSigma: 0.02, delayTicks: 3 }),
    actuatorFaults: { lagAlpha: 0.4 } },
];

export interface RobustnessCaseSummary {
  readonly episodes: number;
  readonly outcomes: Record<string, number>;
  readonly meanAbsBank: MetricSummary;
  readonly meanAbsPitch: MetricSummary;
  readonly meanControlEffort: MetricSummary;
  readonly fallbackRate: MetricSummary;
}

export interface RobustnessReport {
  readonly hash: string;
  readonly seeds: readonly number[];
  readonly ticks: number;
  readonly cases: Record<string, RobustnessCaseSummary>;
  readonly weightDrift: {
    readonly maxAbsWeight: number;
    readonly meanAbsWeight: number;
    readonly saturatedCount: number;
    readonly updates: number;
    readonly bounded: boolean;
    readonly forgettingProbe: {
      readonly learnedWeight: number;
      readonly unrelatedRetention: number;
      readonly forgettingRatio: number;
    };
  };
  readonly limitations: readonly string[];
}

export function runRobustnessCampaign(seeds: readonly number[],
                                     ticks: number): RobustnessReport {
  const cases: Record<string, RobustnessCaseSummary> = {};
  for (const faultCase of ROBUSTNESS_CASES) {
    const outcomes: Record<string, number> = {};
    const banks: number[] = [];
    const pitches: number[] = [];
    const efforts: number[] = [];
    const fallbackRates: number[] = [];
    for (const seed of seeds) {
      const run = new BrainFlight({
        episodeId: episodeId(`m11-${faultCase.name}-${seed}`),
        seed, ticks, request: defaultMissionRequest(),
        perturb: true, record: false, learningMode: "off",
        sensorFaults: faultCase.sensorFaults?.(seed + 100000),
        actuatorFaults: faultCase.actuatorFaults,
      }).run();
      outcomes[run.metrics.outcome] = (outcomes[run.metrics.outcome] ?? 0) + 1;
      banks.push(run.metrics.meanAbsBank);
      pitches.push(run.metrics.meanAbsPitch);
      efforts.push(run.metrics.meanControlEffort);
      const fallback = run.servos.filter((s) => s.fallbackApplied).length;
      fallbackRates.push(run.servos.length === 0 ? 0
        : fallback / run.servos.length);
    }
    cases[faultCase.name] = {
      episodes: seeds.length,
      outcomes,
      meanAbsBank: summarize(banks, 1),
      meanAbsPitch: summarize(pitches, 1),
      meanControlEffort: summarize(efforts, 1),
      fallbackRate: summarize(fallbackRates, 1),
    };
  }

  // Extended adaptation: long episode in sim_experiment mode, bounded
  // weights, no NaN; reports drift/saturation honestly.
  const longRun = new BrainFlight({
    episodeId: episodeId("m11-drift"),
    seed: seeds[0] ?? 1,
    ticks: Math.max(ticks, 2000),
    learningMode: "sim_experiment",
    record: false,
  }).run();
  let maxAbsWeight = 0.0;
  let sumAbsWeight = 0.0;
  let saturatedCount = 0;
  let bounded = true;
  let updates = 0;
  if (longRun.hebbian !== null) {
    updates = longRun.hebbian.updates.length;
    for (const key of longRun.hebbian.store.keys()) {
      const weight = longRun.hebbian.store.get(key);
      maxAbsWeight = Math.max(maxAbsWeight, Math.abs(weight));
      sumAbsWeight += Math.abs(weight);
      if (Math.abs(weight) >= 4.999) {
        saturatedCount += 1;
      }
      if (!Number.isFinite(weight) || weight < -5.0 || weight > 5.0) {
        bounded = false;
      }
    }
  }
  const weightCount = longRun.hebbian === null ? 0
    : longRun.hebbian.store.keys().length;
  const meanAbsWeight = weightCount === 0 ? 0 : sumAbsWeight / weightCount;

  // Forgetting probe: unrelated activity must not erase a stored weight;
  // delayed negative modulation of the decayed trace reduces it.
  const probe = new RewardModulatedHebbian({
    learningRate: 0.1,
    eligibility: { shortTauS: 0.5, longTauS: 2.0 },
    bounds: { minWeight: -5.0, maxWeight: 5.0, initialWeight: 0.0 },
    dt: 0.02,
    tauSelect: "long",
  }, "sim_experiment");
  const probeKey = probe.coactivate("Probe.P", "Probe.Q", 0, 1.0);
  probe.applyModulator(1.0, 0);
  const learnedWeight = probe.store.get(probeKey);
  for (let tick = 1; tick <= 200; tick++) {
    probe.coactivate("Other.X", "Other.Y", tick, 1.0);
    probe.applyModulator(0.2, tick, ["Other.X->Other.Y"]);
  }
  const afterUnrelated = probe.store.get(probeKey);
  probe.applyModulator(-0.5, 200, [probeKey]);
  const afterForgetting = probe.store.get(probeKey);
  const forgettingProbe = {
    learnedWeight,
    unrelatedRetention: learnedWeight === 0 ? 1
      : afterUnrelated / learnedWeight,
    forgettingRatio: learnedWeight === 0 ? 1
      : afterForgetting / learnedWeight,
  };

  const summaryBody = { seeds, ticks, cases };
  return {
    hash: hashStable(summaryBody),
    seeds, ticks, cases,
    weightDrift: {
      maxAbsWeight, meanAbsWeight, saturatedCount, updates, bounded,
      forgettingProbe,
    },
    limitations: [
      "Simulator-only synthetic battle-C172 model; no result is "
      + "evidence of real-aircraft safety or certification.",
      "Simulator does not support mass/CG/environment variations; "
      + "held-out mass/CG generalisation is unsupported and untested.",
      "Zero observed critical events in a finite campaign do not bound "
      + "real-world failure probability.",
    ],
  };
}

/** Out-of-distribution check against the configured profile envelope. */
export function detectOutOfDistribution(frame: SensorFrame,
                                        profile: AircraftProfile):
  { ood: boolean; reasons: string[] } {
  const reasons: string[] = [];
  const env = profile.envelope;
  if (frame.isValid("bank")
      && Math.abs(frame.value("bank")) > env.maxBankRad) {
    reasons.push("bank-outside-envelope");
  }
  if (frame.isValid("pitch")
      && (frame.value("pitch") < env.minPitchRad
          || frame.value("pitch") > env.maxPitchRad)) {
    reasons.push("pitch-outside-envelope");
  }
  if (frame.isValid("airspeed")
      && (frame.value("airspeed") < env.minSpeedMps * 0.5
          || frame.value("airspeed") > env.maxSpeedMps * 1.2)) {
    reasons.push("airspeed-outside-envelope");
  }
  if (frame.isValid("altitude") && frame.value("altitude") < 0) {
    reasons.push("altitude-below-datum");
  }
  if (!frame.isValid("pitch") || !frame.isValid("bank")) {
    reasons.push("core-attitude-missing");
  }
  return { ood: reasons.length > 0, reasons };
}
