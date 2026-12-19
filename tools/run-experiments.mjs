/**
 * Run a paired-seed experiment config and write immutable results under
 * experiments/results/<id>-<hash>/: config.json, summary.json, report.md.
 *
 * Usage: node tools/run-experiments.mjs [config.json]
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  makeExperimentConfig, runExperiment, formatReport,
} from "../build/src/brain/evaluation/experiment-runner.js";

const configPath = process.argv[2] ?? "experiments/configs/astra-v01-default.json";
const raw = JSON.parse(readFileSync(configPath, "utf8"));
const config = makeExperimentConfig(raw);
const result = runExperiment(config);
const runId = `${config.id}-${result.configHash}`;
const outDir = join("experiments", "results", runId);
mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, "config.json"), JSON.stringify(config, null, 2) + "\n");
writeFileSync(join(outDir, "summary.json"), JSON.stringify(result, null, 2) + "\n");
writeFileSync(join(outDir, "report.md"), formatReport(result));
console.log(`experiment ${config.id} hash=${result.configHash}`);
console.log(`results written to ${outDir}`);
