/**
 * Run the M11 robustness/fault campaign and write results under
 * experiments/results/astra-v01-robustness-<hash>/.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { runRobustnessCampaign }
  from "../build/src/brain/evaluation/robustness.js";

const seeds = Array.from({ length: 10 }, (_, i) => 2000 + i);
const ticks = 400;
const report = runRobustnessCampaign(seeds, ticks);
const outDir = join("experiments", "results",
  `astra-v01-robustness-${report.hash}`);
mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, "summary.json"),
  JSON.stringify(report, null, 2) + "\n");
const lines = ["# Robustness campaign", "",
  `Hash: \`${report.hash}\``, `Seeds: ${report.seeds.join(", ")}`,
  `Ticks: ${report.ticks}`, "",
  "| Case | Episodes | Outcomes | Fallback rate | Mean bank | Mean pitch |",
  "|---|---:|---|---:|---:|---:|"];
for (const [name, summary] of Object.entries(report.cases)) {
  const outcomes = Object.entries(summary.outcomes)
    .map(([k, v]) => `${k}=${v}`).join(", ");
  lines.push(`| ${name} | ${summary.episodes} | ${outcomes} | `
    + `${summary.fallbackRate.mean.toFixed(3)} | `
    + `${summary.meanAbsBank.mean.toFixed(3)} | `
    + `${summary.meanAbsPitch.mean.toFixed(3)} |`);
}
lines.push("", `Weight drift: maxAbs=${report.weightDrift.maxAbsWeight.toFixed(3)}, `
  + `meanAbs=${report.weightDrift.meanAbsWeight.toFixed(3)}, `
  + `saturated=${report.weightDrift.saturatedCount}, `
  + `updates=${report.weightDrift.updates}, bounded=${report.weightDrift.bounded}`,
  `Forgetting probe: learned=${report.weightDrift.forgettingProbe.learnedWeight.toFixed(3)}, `
  + `unrelatedRetention=${report.weightDrift.forgettingProbe.unrelatedRetention.toFixed(3)}, `
  + `forgettingRatio=${report.weightDrift.forgettingProbe.forgettingRatio.toFixed(3)}`,
  "", "## Limitations", "");
for (const limitation of report.limitations) {
  lines.push(`- ${limitation}`);
}
lines.push("");
writeFileSync(join(outDir, "report.md"), lines.join("\n"));
console.log(`robustness report ${report.hash} written to ${outDir}`);
