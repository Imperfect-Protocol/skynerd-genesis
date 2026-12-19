/**
 * Gap-closure experiments: Appendix A.7 scheduler comparison report and
 * Appendix B.13 STDP timing/delay sweeps. Writes immutable results under
 * experiments/results/.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  recordActivationSequence, runSchedulerComparison,
  formatSchedulerReport,
} from "../build/src/brain/temporal/scheduler-comparison.js";
import {
  runTraceTimingSweep, runDelayRobustness, formatSweepReport,
} from "../build/src/brain/evaluation/stdp-sweeps.js";
import { hashStable } from "../build/src/brain/core/hash.js";

const sequence = recordActivationSequence(51, 400);
const started = Date.now();
const comparison = runSchedulerComparison(sequence);
const elapsedMs = Date.now() - started;
const schedulerDir = join("experiments", "results",
  `astra-scheduler-comparison-${comparison.deterministicHash}`);
mkdirSync(schedulerDir, { recursive: true });
writeFileSync(join(schedulerDir, "summary.json"),
  JSON.stringify({ ...comparison, profiling: {
    totalWallClockMs: elapsedMs,
  } }, null, 2) + "\n");
writeFileSync(join(schedulerDir, "report.md"),
  formatSchedulerReport(comparison)
  + `\n## Profiling\n\nTotal comparison wall-clock: ${elapsedMs} ms `
  + "(profiling only; never neural simulation time).\n");

const timing = runTraceTimingSweep();
const delay = runDelayRobustness(7);
const sweepHash = hashStable({ timing: timing.hash, delay: delay.hash });
const sweepDir = join("experiments", "results",
  `astra-stdp-sweeps-${sweepHash}`);
mkdirSync(sweepDir, { recursive: true });
writeFileSync(join(sweepDir, "summary.json"),
  JSON.stringify({ timing, delay }, null, 2) + "\n");
writeFileSync(join(sweepDir, "report.md"),
  formatSweepReport(timing, delay));

console.log(`scheduler comparison ${comparison.deterministicHash} -> `
  + schedulerDir);
console.log(`stdp sweeps ${sweepHash} -> ${sweepDir}`);
