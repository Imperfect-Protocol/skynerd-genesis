/**
 * M10 tests: experiment configuration hashing, paired-seed runner
 * reproducibility, metrics/CI summary and ablation variant coverage.
 */
import { check, section, finish } from "./harness.js";
import {
  makeExperimentConfig, runExperiment, formatReport,
} from "../src/brain/evaluation/experiment-runner.js";
import { summarize, hashStable }
  from "../src/brain/evaluation/metrics.js";

section("metrics and bootstrap intervals");
{
  const summary = summarize([1, 2, 3, 4, 5], 7);
  check("mean and median correct",
    summary.mean === 3 && summary.median === 3 && summary.n === 5);
  check("bootstrap CI brackets the mean",
    summary.ciLow <= summary.mean && summary.ciHigh >= summary.mean);
  check("summarize is deterministic for a fixed seed",
    JSON.stringify(summarize([1, 2, 3, 4, 5], 7))
    === JSON.stringify(summarize([1, 2, 3, 4, 5], 7)));
  check("config hash is stable and key-order independent",
    hashStable({ a: 1, b: 2 }) === hashStable({ b: 2, a: 1 })
    && hashStable({ a: 1 }) !== hashStable({ a: 2 }));
}

section("paired-seed experiment runner is reproducible");
let firstText = "";
{
  const config = makeExperimentConfig({
    id: "test-experiment",
    seeds: [11, 12],
    ticks: 120,
    scenarios: ["nominal_climb"],
    variants: ["B0", "B1", "H1", "H2", "H3", "A1", "A2", "A3", "A4"],
  });
  const first = runExperiment(config);
  const second = runExperiment(config);
  firstText = JSON.stringify(first);
  check("same config yields identical result document",
    firstText === JSON.stringify(second));
  check("config hash recorded and matches config",
    first.configHash === hashStable(config));
  check("all variants present with paired episode counts",
    config.variants.every((variant) =>
      first.results.nominal_climb[variant].episodes === 2));
  check("all metrics finite with valid CIs",
    config.variants.every((variant) =>
      Object.values(first.results.nominal_climb[variant].metrics)
        .every((metric) => Number.isFinite(metric.mean)
          && metric.ciLow <= metric.mean && metric.ciHigh >= metric.mean)));
  check("negative results and limitations retained in notes",
    first.notes.some((note) => note.includes("negative result")));
  const report = formatReport(first);
  check("human-readable report contains every variant and hash",
    config.variants.every((variant) => report.includes(`| ${variant} |`))
    && report.includes(first.configHash));
  const changed = runExperiment({ ...config, ticks: 140 });
  check("changing any parameter changes the configuration hash",
    changed.configHash !== first.configHash);
  // H1 runs sim_experiment learning; the guarded learned servo map may
  // change control metrics relative to B1. Either outcome is retained
  // honestly (no run is called successful just because it differs).
  const h1 = first.results.nominal_climb.H1;
  check("H1 applies bounded learning updates in sim_experiment mode",
    h1.learningUpdates.mean > 0
    && Object.values(h1.metrics).every((metric) =>
      Number.isFinite(metric.mean)));
  check("safety/learning metrics present in experiment summary",
    h1.metrics.fallbackRate !== undefined
    && h1.metrics.criticalEnvelopeRate !== undefined
    && h1.metrics.proposalRejectionRate !== undefined
    && h1.metrics.updateMagnitudeMean !== undefined);
}

finish("brain-experiments.test");
