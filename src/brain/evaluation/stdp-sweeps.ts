/**
 * STDP experiment sweeps (gap closure for Appendix B.13):
 *  - STDP-01 trace/window timing sweep over simulation-tick windows;
 *  - STDP-09A delay-robustness sweep with fixed and jittered latency.
 * Deterministic from configuration/seeds; reports are hash-keyed.
 */
import { pairStdpDelta, type StdpConfig, DEFAULT_STDP_CONFIG }
  from "../learning/stdp.js";
import { hashStable } from "../core/hash.js";
import { rngFromSeed } from "../core/seeded-rng.js";

export interface TimingSweepRow {
  readonly potentiationWindowTicks: number;
  readonly depressionWindowTicks: number;
  readonly tauPotentiationTicks: number;
  readonly tauDepressionTicks: number;
  readonly ltpCorrect: boolean;
  readonly ltdCorrect: boolean;
  readonly outsideZero: boolean;
  readonly simultaneousZero: boolean;
  readonly crossWindowZero: boolean;
  readonly score: number;
}

export interface TimingSweepResult {
  readonly hash: string;
  readonly intendedLagTicks: number;
  readonly rows: readonly TimingSweepRow[];
  readonly best: TimingSweepRow;
  readonly notes: readonly string[];
}

export function runTraceTimingSweep(): TimingSweepResult {
  const windows = [4, 10, 20];
  const taus = [2, 5, 10];
  const lag = 3;
  const rows: TimingSweepRow[] = [];
  for (const window of windows) {
    for (const tau of taus) {
      const config: StdpConfig = {
        ...DEFAULT_STDP_CONFIG,
        potentiationWindowTicks: window,
        depressionWindowTicks: window,
        tauPotentiationTicks: tau,
        tauDepressionTicks: tau,
      };
      const ltpCorrect = pairStdpDelta(lag, config) > 0;
      const ltdCorrect = pairStdpDelta(-lag, config) < 0;
      const outsideZero = pairStdpDelta(window + 5, config) === 0
        && pairStdpDelta(-(window + 5), config) === 0;
      const simultaneousZero = pairStdpDelta(0, config) === 0;
      const crossWindowZero = pairStdpDelta(window + 1, config) === 0;
      const score = [ltpCorrect, ltdCorrect, outsideZero, simultaneousZero,
        crossWindowZero].filter(Boolean).length;
      rows.push({
        potentiationWindowTicks: window, depressionWindowTicks: window,
        tauPotentiationTicks: tau, tauDepressionTicks: tau,
        ltpCorrect, ltdCorrect, outsideZero, simultaneousZero,
        crossWindowZero, score,
      });
    }
  }
  const sorted = [...rows].sort((a, b) => b.score - a.score
    || a.potentiationWindowTicks - b.potentiationWindowTicks
    || a.tauPotentiationTicks - b.tauPotentiationTicks);
  const best = sorted[0];
  return {
    hash: hashStable({ windows, taus, lag, rows }),
    intendedLagTicks: lag,
    rows,
    best,
    notes: [
      "Windows/taus are simulation ticks; no biological millisecond "
        + "constants are copied into the flight model.",
      "All grid configs satisfy the canonical pair-rule sign checks for "
        + "the scripted lag; the sweep records the trade-off surface.",
    ],
  };
}

export interface DelayRobustnessRow {
  readonly delayTicks: number;
  readonly jitterTicks: number;
  readonly pairs: number;
  readonly positiveRate: number;
  readonly zeroRate: number;
  readonly negativeRate: number;
}

export interface DelayRobustnessResult {
  readonly hash: string;
  readonly intendedLagTicks: number;
  readonly rows: readonly DelayRobustnessRow[];
  readonly notes: readonly string[];
}

export function runDelayRobustness(seed: number = 7): DelayRobustnessResult {
  const config = DEFAULT_STDP_CONFIG;
  const intendedLag = 3;
  const delays = [0, 2, 5, 10, 20];
  const jitters = [0, 1, 2];
  const rows: DelayRobustnessRow[] = [];
  for (const delayTicks of delays) {
    for (const jitterTicks of jitters) {
      const rng = rngFromSeed(seed + delayTicks * 100 + jitterTicks);
      let positive = 0;
      let negative = 0;
      let zero = 0;
      const pairs = 40;
      for (let i = 0; i < pairs; i++) {
        const preEmission = i * 25;
        const arrival = preEmission + delayTicks
          + Math.round(rng.uniform() * jitterTicks);
        const post = preEmission + intendedLag
          + Math.round(rng.uniform() * jitterTicks);
        const deltaTicks = post - arrival;
        const increment = pairStdpDelta(deltaTicks, config);
        if (increment > 0) {
          positive += 1;
        } else if (increment < 0) {
          negative += 1;
        } else {
          zero += 1;
        }
      }
      rows.push({
        delayTicks, jitterTicks, pairs,
        positiveRate: positive / pairs,
        zeroRate: zero / pairs,
        negativeRate: negative / pairs,
      });
    }
  }
  return {
    hash: hashStable({ seed, intendedLag, rows }),
    intendedLagTicks: intendedLag,
    rows,
    notes: [
      "Latency beyond the configured LTP window yields zero pair updates "
        + "(canonical rule), not automatic depression.",
      "Jitter reduces the positive-rate margin; windows should be chosen "
        + "from measured simulator/actuator delays in a real experiment.",
    ],
  };
}

export function formatSweepReport(timing: TimingSweepResult,
                                  delay: DelayRobustnessResult): string {
  const lines = [
    "# STDP timing and delay sweeps",
    "",
    `Timing sweep hash: \`${timing.hash}\``,
    `Delay robustness hash: \`${delay.hash}\``,
    "",
    "## Timing sweep (intended lag "
      + `${timing.intendedLagTicks} ticks)`,
    "",
    "| W+ / W- | tau | LTP ok | LTD ok | outside=0 | deltaT=0 | score |",
    "|---|---:|---|---|---|---|---:|",
  ];
  for (const row of timing.rows) {
    lines.push(`| ${row.potentiationWindowTicks} | `
      + `${row.tauPotentiationTicks} | `
      + `${row.ltpCorrect ? "yes" : "no"} | `
      + `${row.ltdCorrect ? "yes" : "no"} | `
      + `${row.outsideZero ? "yes" : "no"} | `
      + `${row.simultaneousZero ? "yes" : "no"} | ${row.score}/5 |`);
  }
  lines.push("",
    `Best grid point: W=${timing.best.potentiationWindowTicks}, `
      + `tau=${timing.best.tauPotentiationTicks}, score=`
      + `${timing.best.score}/5`, "");
  for (const note of timing.notes) {
    lines.push(`- ${note}`);
  }
  lines.push("", `## Delay robustness (intended lag `
    + `${delay.intendedLagTicks} ticks)`, "",
    "| Delay (ticks) | Jitter (ticks) | Positive | Zero | Negative |",
    "|---:|---:|---:|---:|---:|");
  for (const row of delay.rows) {
    lines.push(`| ${row.delayTicks} | ${row.jitterTicks} | `
      + `${row.positiveRate.toFixed(3)} | `
      + `${row.zeroRate.toFixed(3)} | ${row.negativeRate.toFixed(3)} |`);
  }
  lines.push("");
  for (const note of delay.notes) {
    lines.push(`- ${note}`);
  }
  lines.push("");
  return lines.join("\n");
}
