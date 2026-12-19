/**
 * Pair-based STDP reference rule (Appendix B): strict event order and
 * pre-event ARRIVAL time at the synapse. `deltaT == 0` is coincidence ->
 * no pair update. Pre-before-post in the LTP window potentiates;
 * post-before-pre in the LTD window depresses; outside both windows has
 * no pair update. Optional unpaired-timeout LTD is a separate flag,
 * disabled by default. All mechanisms are independent flags.
 */
export interface StdpConfig {
  readonly potentiationWindowTicks: number;
  readonly depressionWindowTicks: number;
  readonly tauPotentiationTicks: number;
  readonly tauDepressionTicks: number;
  readonly aPotentiation: number;
  readonly aDepression: number;
  readonly maxAbsWeight: number;
  readonly pairing: "all-to-all" | "nearest-neighbour";
  readonly unpairedTimeoutLtdEnabled: boolean;
  readonly learningRate: number;
  readonly unsupervisedStdp: boolean;
  readonly rewardModulatedStdp: boolean;
  readonly dt: number;
}

export const DEFAULT_STDP_CONFIG: StdpConfig = {
  potentiationWindowTicks: 10,
  depressionWindowTicks: 10,
  tauPotentiationTicks: 5,
  tauDepressionTicks: 5,
  aPotentiation: 0.05,
  aDepression: 0.04,
  maxAbsWeight: 5.0,
  pairing: "all-to-all",
  unpairedTimeoutLtdEnabled: false,
  learningRate: 1.0,
  unsupervisedStdp: false,
  rewardModulatedStdp: true,
  dt: 0.02,
};

/** Canonical pair rule. deltaTicks = tPost - tPreArrival. */
export function pairStdpDelta(deltaTicks: number, config: StdpConfig): number {
  if (deltaTicks > 0 && deltaTicks <= config.potentiationWindowTicks) {
    return config.aPotentiation
      * Math.exp(-deltaTicks / config.tauPotentiationTicks);
  }
  if (deltaTicks < 0 && deltaTicks >= -config.depressionWindowTicks) {
    return -config.aDepression
      * Math.exp(deltaTicks / config.tauDepressionTicks);
  }
  return 0.0;
}

export interface PlasticSynapse {
  readonly sourceFeatureId: string;
  readonly targetFeatureId: string;
  weight: number;
  delayTicks: number;
  eligibility: number;
  lastPreArrivalTick: number | null;
  lastPostTick: number | null;
}

export interface PairRecord {
  readonly sourceFeatureId: string;
  readonly targetFeatureId: string;
  readonly preEmissionTick: number;
  readonly preArrivalTick: number;
  readonly postTick: number;
  readonly deltaTicks: number;
  readonly window: "LTP" | "LTD" | "none";
  readonly increment: number;
  readonly contextKey?: string;
}

export class StdpBank {
  private readonly synapses = new Map<string, PlasticSynapse>();
  readonly pairs: PairRecord[] = [];
  readonly weightUpdates: Array<{
    key: string; before: number; after: number; tick: number;
    eligibility: number; modulator: number; rule: string;
  }> = [];

  constructor(readonly config: StdpConfig) {}

  private key(source: string, target: string): string {
    return `${source}->${target}`;
  }

  synapse(source: string, target: string, delayTicks: number = 0,
          initialWeight: number = 0.0): PlasticSynapse {
    const key = this.key(source, target);
    let entry = this.synapses.get(key);
    if (entry === undefined) {
      entry = {
        sourceFeatureId: source, targetFeatureId: target,
        weight: initialWeight, delayTicks, eligibility: 0.0,
        lastPreArrivalTick: null, lastPostTick: null,
      };
      this.synapses.set(key, entry);
    }
    return entry;
  }

  get(source: string, target: string): PlasticSynapse | undefined {
    return this.synapses.get(this.key(source, target));
  }

  /**
   * Record one pre emission / post event pair. Timing uses the arrival
   * tick = emission tick + the connection's delayTicks. Pair-based
   * increments accumulate into eligibility; unsupervised STDP (if
   * enabled) also applies the increment to the weight directly.
   */
  recordPair(source: string, target: string, preEmissionTick: number,
             postTick: number, contextKey?: string):
    { record: PairRecord; synapse: PlasticSynapse } {
    if (!Number.isSafeInteger(preEmissionTick) || !Number.isSafeInteger(postTick)
        || preEmissionTick < 0 || postTick < 0) {
      throw new Error("stdp: ticks must be non-negative safe integers");
    }
    const synapse = this.synapse(source, target);
    const preArrivalTick = preEmissionTick + synapse.delayTicks;
    const deltaTicks = postTick - preArrivalTick;
    const increment = pairStdpDelta(deltaTicks, this.config);
    const window = increment > 0 ? "LTP" : increment < 0 ? "LTD" : "none";
    synapse.eligibility += increment;
    synapse.lastPreArrivalTick = preArrivalTick;
    synapse.lastPostTick = postTick;
    const record: PairRecord = {
      sourceFeatureId: source, targetFeatureId: target,
      preEmissionTick, preArrivalTick, postTick, deltaTicks, window,
      increment, contextKey,
    };
    this.pairs.push(record);
    if (this.config.unsupervisedStdp && increment !== 0.0) {
      this.applyToWeight(synapse, increment, postTick, 1.0, "unsupervised");
    }
    return { record, synapse };
  }

  /**
   * Express accumulated eligibility under a signed outcome modulator
   * (three-factor reward-modulated STDP).
   */
  applyModulator(modulator: number, tick: number): number {
    if (!this.config.rewardModulatedStdp || modulator === 0.0) {
      return 0;
    }
    let changed = 0;
    for (const synapse of this.synapses.values()) {
      if (synapse.eligibility === 0.0) {
        continue;
      }
      const delta = this.config.learningRate * modulator
        * synapse.eligibility;
      this.applyToWeight(synapse, delta, tick, modulator,
        "reward-modulated");
      synapse.eligibility = 0.0;
      changed += 1;
    }
    return changed;
  }

  /**
   * Optional unpaired-timeout LTD: separate experimental mechanism,
   * disabled by default. Returns 0 when the flag is off.
   */
  recordUnpairedTimeout(source: string, target: string,
                        tick: number): number {
    if (!this.config.unpairedTimeoutLtdEnabled) {
      return 0.0;
    }
    const synapse = this.synapse(source, target);
    const delta = -this.config.aDepression;
    this.applyToWeight(synapse, delta, tick, 1.0, "unpaired-timeout");
    return delta;
  }

  private applyToWeight(synapse: PlasticSynapse, delta: number, tick: number,
                        modulator: number, rule: string): void {
    const before = synapse.weight;
    const after = Math.max(-this.config.maxAbsWeight,
      Math.min(this.config.maxAbsWeight, before + delta));
    synapse.weight = after;
    this.weightUpdates.push({
      key: this.key(synapse.sourceFeatureId, synapse.targetFeatureId),
      before, after, tick, eligibility: synapse.eligibility,
      modulator, rule: `stdp-v1:${rule}`,
    });
  }

  snapshot(): {
    config: StdpConfig;
    synapses: Array<[string, PlasticSynapse]>;
  } {
    return {
      config: { ...this.config },
      synapses: [...this.synapses.entries()].map(([key, synapse]) =>
        [key, { ...synapse }]),
    };
  }

  restore(snapshot: ReturnType<StdpBank["snapshot"]>): void {
    this.synapses.clear();
    for (const [key, synapse] of snapshot.synapses) {
      this.synapses.set(key, { ...synapse });
    }
  }
}

/**
 * Event encoder for continuous activations (Appendix B.4): a rise event
 * fires on crossing `onThreshold` and does not re-arm until the signal
 * falls to `offThreshold` (hysteresis). Never fires on every frame.
 */
export class EventEncoder {
  private armed = true;
  readonly events: number[] = [];

  constructor(readonly onThreshold: number, readonly offThreshold: number) {
    if (!(onThreshold > offThreshold)) {
      throw new Error("event-encoder: onThreshold must exceed offThreshold");
    }
  }

  observe(value: number, tick: number): boolean {
    if (this.armed && value >= this.onThreshold) {
      this.armed = false;
      this.events.push(tick);
      return true;
    }
    if (!this.armed && value <= this.offThreshold) {
      this.armed = true;
    }
    return false;
  }
}
