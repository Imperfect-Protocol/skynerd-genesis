/**
 * Explicit conjunction / context gating (gap closure for Appendix B.3 /
 * STDP-05): a target is proposed only when ALL declared constituent
 * features are jointly active. A single constituent alone never
 * activates the conjunction feature.
 */
export interface ConjunctionRule {
  readonly name: string;
  readonly constituents: readonly string[];
  readonly target: string;
}

export interface ActiveConjunction {
  readonly key: string;
  readonly rule: string;
  readonly target: string;
  readonly score: number;
}

export class ConjunctionGate {
  constructor(readonly rules: readonly ConjunctionRule[],
              readonly threshold: number = 0.5) {
    for (const rule of rules) {
      if (rule.constituents.length < 2) {
        throw new Error(`conjunction ${rule.name}: needs at least two `
          + "constituent features");
      }
    }
  }

  /** Conjunction features active for this joint activation map. */
  active(activations: ReadonlyMap<string, number>): ActiveConjunction[] {
    const result: ActiveConjunction[] = [];
    for (const rule of this.rules) {
      let score = 1.0;
      let allActive = true;
      for (const constituent of rule.constituents) {
        const value = activations.get(constituent) ?? 0.0;
        if (value < this.threshold) {
          allActive = false;
          break;
        }
        score *= value;
      }
      if (allActive) {
        result.push({
          key: `AND(${rule.constituents.join(",")})->${rule.target}`,
          rule: rule.name,
          target: rule.target,
          score,
        });
      }
    }
    return result;
  }
}
