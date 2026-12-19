/**
 * Paired-seed experiment runner (M10). Runs fixed baseline and learning
 * variants on identical scenario definitions and seeds, computes
 * metrics with bootstrap CIs, and returns a machine-readable summary
 * keyed by the configuration hash. Negative results are retained.
 */
import { Vec3 } from "../../core/vec.js";
import { type EpisodeId, episodeId } from "../core/ids.js";
import { BrainFlight, type BrainFlightOptions }
  from "../adapters/brain-flight.js";
import { SimulatorPlant } from "../adapters/simulator-adapter.js";
import { stabilizeTargets } from "../../learning/guardian.js";
import { DEFAULT_PROFILE } from "../config/profile.js";
import { type MetricSummary, summarize, hashStable }
  from "./metrics.js";

export interface ExperimentConfig {
  readonly id: string;
  readonly seeds: readonly number[];
  readonly ticks: number;
  readonly scenarios: readonly string[];
  readonly variants: readonly string[];
}

export interface VariantSummary {
  readonly episodes: number;
  readonly outcomes: Record<string, number>;
  readonly metrics: Record<string, MetricSummary>;
  readonly learningUpdates: MetricSummary;
}

export interface ExperimentResult {
  readonly configHash: string;
  readonly config: ExperimentConfig;
  readonly results: Record<string, Record<string, VariantSummary>>;
  readonly notes: readonly string[];
}

const METRIC_KEYS = [
  "meanAbsVerticalSpeed", "meanAbsBank", "meanAbsPitch",
  "meanControlEffort", "maxSurfaceExcursion", "fallbackRate",
  "criticalEnvelopeRate", "proposalRejectionRate", "updateMagnitudeMean",
] as const;

export const SCENARIO_IDS = ["nominal_climb", "descent", "disturbed"] as const;
export const VARIANT_IDS = [
  "B0", "B1", "H1", "H2", "H3", "A1", "A2", "A3", "A4",
] as const;

interface ScenarioSpec {
  readonly perturb: boolean;
  readonly targetAltitudeM: number;
  readonly startPosition?: Vec3;
}

export function scenarioSpec(id: string): ScenarioSpec {
  switch (id) {
    case "nominal_climb":
      return { perturb: false, targetAltitudeM: 1500 };
    case "descent":
      return { perturb: true, targetAltitudeM: 800,
        startPosition: new Vec3(0, 0, 1500) };
    case "disturbed":
      return { perturb: true, targetAltitudeM: 1500 };
    default:
      throw new Error(`unknown scenario ${id}`);
  }
}

function requestFor(scenarioId: string, targetAltitudeM: number) {
  return {
    requestId: `exp-${scenarioId}`,
    intent: "navigate" as const,
    target: { waypointId: "wp", coordinateFrame: "world" as const },
    targetAltitude: { value: targetAltitudeM, unit: "m" as const,
      datum: "msl" as const },
    targetTrack: { value: 0, unit: "rad" as const, reference: "true" as const },
    targetSpeed: { value: 40, unit: "m/s" as const, speedType: "ias" as const },
    routeConstraints: [],
    allowedModes: ["navigate"],
    priority: "normal" as const,
    validFrom: 0, expiresAt: 1_000_000,
    issuer: "operator", operatorApproval: "approved" as const,
  };
}

function flightOptions(variant: string, scenarioId: string, seed: number,
                       ticks: number, id: string): BrainFlightOptions {
  const spec = scenarioSpec(scenarioId);
  const common = {
    episodeId: episodeId(id),
    seed,
    ticks,
    request: requestFor(scenarioId, spec.targetAltitudeM),
    perturb: spec.perturb,
    startPosition: spec.startPosition,
    record: false,
  };
  switch (variant) {
    case "B1": return { ...common, learningMode: "off" };
    case "H1": return { ...common, learningMode: "sim_experiment" };
    case "H2": return { ...common, learningMode: "sim_experiment",
      antiHebbian: true };
    case "H3": return { ...common, learningMode: "sim_experiment",
      antiHebbian: true, contextAssociations: true };
    case "A1": return { ...common, learningMode: "off",
      ablations: { intuition: true } };
    case "A2": return { ...common, learningMode: "off",
      ablations: { energy: true } };
    case "A3": return { ...common, learningMode: "off",
      ablations: { controls: true } };
    case "A4": return { ...common, learningMode: "off",
      ablations: { maneuver: true } };
    default:
      throw new Error(`unknown variant ${variant}`);
  }
}

interface EpisodeMetrics {
  readonly outcome: string;
  readonly values: Record<(typeof METRIC_KEYS)[number], number>;
  readonly learningUpdates: number;
}

/** B0: the existing deterministic baseline controller, no tensors. */
function runBaseline(scenarioId: string, seed: number,
                     ticks: number): EpisodeMetrics {
  const spec = scenarioSpec(scenarioId);
  const plant = new SimulatorPlant({
    episodeId: episodeId(`B0-${scenarioId}-${seed}`),
    seed, perturb: spec.perturb,
    startPosition: spec.startPosition,
  });
  const capturedAlt = plant.aircraft.body.position.z;
  let sumAbsVs = 0.0;
  let sumAbsBank = 0.0;
  let sumAbsPitch = 0.0;
  let sumEffort = 0.0;
  let maxExcursion = 0.0;
  let outcome = "alive";
  let envelopeExcursions = 0;
  const env = DEFAULT_PROFILE.envelope;
  for (let tick = 0; tick < ticks; tick++) {
    const targets = stabilizeTargets(capturedAlt, plant.aircraft.body);
    const result = plant.step(targets);
    const body = plant.aircraft.body;
    sumAbsVs += Math.abs(body.velocity.z);
    sumAbsBank += Math.abs(body.bank);
    sumAbsPitch += Math.abs(body.deckPitch);
    if (Math.abs(body.bank) > env.maxBankRad
        || body.deckPitch < env.minPitchRad
        || body.deckPitch > env.maxPitchRad
        || body.velocity.length() < env.minSpeedMps
        || body.velocity.length() > env.maxSpeedMps) {
      envelopeExcursions += 1;
    }
    for (let channel = 0; channel < 4; channel++) {
      const position = result.measuredActuators[channel];
      sumEffort += Math.abs(position);
      maxExcursion = Math.max(maxExcursion, Math.abs(position));
    }
    const ground = plant.world.terrainHeight(body.position.x,
      body.position.y);
    if (body.position.z <= ground + 1.0) {
      outcome = "crashed";
      break;
    }
    if (!plant.world.isInsideBounds(body.position)) {
      outcome = "out_of_bounds";
      break;
    }
  }
  const elapsed = Math.max(1, ticks);
  return {
    outcome,
    values: {
      meanAbsVerticalSpeed: sumAbsVs / elapsed,
      meanAbsBank: sumAbsBank / elapsed,
      meanAbsPitch: sumAbsPitch / elapsed,
      meanControlEffort: sumEffort / elapsed,
      maxSurfaceExcursion: maxExcursion,
      fallbackRate: 0,
      criticalEnvelopeRate: envelopeExcursions / elapsed,
      proposalRejectionRate: 0,
      updateMagnitudeMean: 0,
    },
    learningUpdates: 0,
  };
}

function summarizeVariant(episodes: readonly EpisodeMetrics[]):
  VariantSummary {
  const outcomes: Record<string, number> = {};
  for (const episode of episodes) {
    outcomes[episode.outcome] = (outcomes[episode.outcome] ?? 0) + 1;
  }
  const metrics: Record<string, MetricSummary> = {};
  for (const key of METRIC_KEYS) {
    metrics[key] = summarize(episodes.map((episode) => episode.values[key]), 1);
  }
  return {
    episodes: episodes.length,
    outcomes,
    metrics,
    learningUpdates: summarize(episodes.map((ep) => ep.learningUpdates), 1),
  };
}

export function runExperiment(config: ExperimentConfig): ExperimentResult {
  const results: Record<string, Record<string, VariantSummary>> = {};
  for (const scenario of config.scenarios) {
    results[scenario] = {};
    for (const variant of config.variants) {
      const episodes: EpisodeMetrics[] = [];
      for (const seed of config.seeds) {
        if (variant === "B0") {
          episodes.push(runBaseline(scenario, seed, config.ticks));
          continue;
        }
        const run = new BrainFlight(flightOptions(variant, scenario, seed,
          config.ticks, `${variant}-${scenario}-${seed}`)).run();
        const updates = run.hebbian === null ? [] : run.hebbian.updates;
        const fallback = run.servos.filter((s) => s.fallbackApplied).length;
        const rejected = run.decisions.filter((d) =>
          d.source === "abstain" || d.source === "fallback").length;
        const critical = run.outcomes.filter((o) =>
          o.outcomeVector.criticalEnvelopeEvent).length;
        episodes.push({
          outcome: run.metrics.outcome,
          values: {
            meanAbsVerticalSpeed: run.metrics.meanAbsVerticalSpeed,
            meanAbsBank: run.metrics.meanAbsBank,
            meanAbsPitch: run.metrics.meanAbsPitch,
            meanControlEffort: run.metrics.meanControlEffort,
            maxSurfaceExcursion: run.metrics.maxSurfaceExcursion,
            fallbackRate: run.servos.length === 0 ? 0
              : fallback / run.servos.length,
            criticalEnvelopeRate: run.outcomes.length === 0 ? 0
              : critical / run.outcomes.length,
            proposalRejectionRate: run.decisions.length === 0 ? 0
              : rejected / run.decisions.length,
            updateMagnitudeMean: updates.length === 0 ? 0
              : updates.reduce((sum, u) => sum + Math.abs(u.delta), 0)
                / updates.length,
          },
          learningUpdates: updates.length,
        });
      }
      results[scenario][variant] = summarizeVariant(episodes);
    }
  }
  const notes = [
    "All results are simulator-only on the synthetic battle-C172 model; "
    + "they do not establish real-aircraft safety or certification.",
    "H1/H2/H3 adapt the sparse weight store in sim_experiment mode and "
    + "the guarded LearnedServoMap may bias the power demand within its "
    + "bounds; any metric difference or parity versus B1 is reported "
    + "honestly, including negative results.",
    "A zero-event finite simulator test is not a guarantee of safety.",
  ];
  return {
    configHash: hashStable(config),
    config,
    results,
    notes,
  };
}

export function formatReport(result: ExperimentResult): string {
  const lines: string[] = [];
  lines.push(`# Experiment ${result.config.id}`);
  lines.push("");
  lines.push(`Configuration hash: \`${result.configHash}\``);
  lines.push(`Seeds: ${result.config.seeds.join(", ")}`);
  lines.push(`Ticks: ${result.config.ticks}`);
  lines.push("");
  for (const scenario of result.config.scenarios) {
    lines.push(`## Scenario: ${scenario}`);
    lines.push("");
    lines.push("| Variant | Episodes | Outcomes | Mean VS (m/s) | Mean bank (rad) | "
      + "Mean pitch (rad) | Effort | Fallback | Critical env | Learning updates |");
    lines.push("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    for (const variant of result.config.variants) {
      const summary = result.results[scenario][variant];
      const outcomeText = Object.entries(summary.outcomes)
        .map(([name, count]) => `${name}=${count}`).join(", ");
      const metric = (key: string): string =>
        summary.metrics[key].mean.toFixed(3);
      lines.push(`| ${variant} | ${summary.episodes} | ${outcomeText} | `
        + `${metric("meanAbsVerticalSpeed")} | ${metric("meanAbsBank")} | `
        + `${metric("meanAbsPitch")} | ${metric("meanControlEffort")} | `
        + `${metric("fallbackRate")} | ${metric("criticalEnvelopeRate")} | `
        + `${summary.learningUpdates.mean.toFixed(2)} |`);
    }
    lines.push("");
  }
  lines.push("## Notes and limitations");
  lines.push("");
  for (const note of result.notes) {
    lines.push(`- ${note}`);
  }
  lines.push("");
  return lines.join("\n");
}

export function makeExperimentConfig(overrides:
  Partial<ExperimentConfig> = {}): ExperimentConfig {
  return {
    id: overrides.id ?? "astra-v01-default",
    seeds: overrides.seeds ?? Array.from({ length: 20 },
      (_, i) => 1000 + i),
    ticks: overrides.ticks ?? 400,
    scenarios: overrides.scenarios ?? [...SCENARIO_IDS],
    variants: overrides.variants ?? [...VARIANT_IDS],
  };
}


