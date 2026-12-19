/**
 * Active-feature selection (plan §2.4): bounds the number of active
 * connections by top-K / threshold selection with deterministic
 * tie-breaking, and logs truncation instead of silently dropping.
 */
export interface FeatureCandidate {
  readonly key: string;
  readonly score: number;
}

export interface ActiveFeatureConfig {
  readonly maxActive: number;
  readonly threshold: number;
}

export interface ActiveSelection {
  readonly active: readonly FeatureCandidate[];
  readonly truncated: number;
  readonly droppedKeys: readonly string[];
}

export class ActiveFeatureSet {
  private truncationEvents = 0;
  private totalDropped = 0;

  constructor(readonly config: ActiveFeatureConfig) {
    if (!Number.isSafeInteger(config.maxActive) || config.maxActive < 1) {
      throw new Error("active-feature-set: maxActive must be >= 1");
    }
    if (!Number.isFinite(config.threshold)) {
      throw new Error("active-feature-set: threshold must be finite");
    }
  }

  select(candidates: readonly FeatureCandidate[]): ActiveSelection {
    const eligible = candidates
      .filter((candidate) => Number.isFinite(candidate.score)
        && candidate.score >= this.config.threshold)
      .sort((a, b) => b.score !== a.score ? b.score - a.score
        : a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
    const active = eligible.slice(0, this.config.maxActive);
    const dropped = eligible.slice(this.config.maxActive);
    if (dropped.length > 0) {
      this.truncationEvents += 1;
      this.totalDropped += dropped.length;
    }
    return {
      active,
      truncated: dropped.length,
      droppedKeys: dropped.map((candidate) => candidate.key),
    };
  }

  /** Truncation bookkeeping (for diagnostics/logging). */
  get truncationLog(): { readonly events: number; readonly dropped: number } {
    return { events: this.truncationEvents, dropped: this.totalDropped };
  }
}
