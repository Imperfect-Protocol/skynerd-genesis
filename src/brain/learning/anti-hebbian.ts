/**
 * Anti-Hebbian competition (M9): decorrelation ONLY inside explicitly
 * declared groups (e.g. mutually exclusive classes on one categorical
 * axis). Never global depression; disabled by default; bounded weights.
 */
import { type WeightStore, type WeightUpdate } from "./weight-store.js";

export interface CompetitionGroup {
  readonly name: string;
  readonly members: readonly string[];
}

export class AntiHebbianCompetition {
  constructor(readonly groups: readonly CompetitionGroup[],
              readonly rate: number,
              readonly enabled: boolean = false) {}

  /** Which group a key belongs to, if any. */
  groupOf(key: string): CompetitionGroup | null {
    for (const group of this.groups) {
      if (group.members.includes(key)) {
        return group;
      }
    }
    return null;
  }

  /**
   * One winner in a declared group depresses the other members of THAT
   * group only. Keys outside every declared group are never touched.
   */
  compete(activeKey: string, tick: number, store: WeightStore):
    WeightUpdate[] {
    if (!this.enabled) {
      return [];
    }
    const group = this.groupOf(activeKey);
    if (group === null) {
      return [];
    }
    const updates: WeightUpdate[] = [];
    for (const member of group.members) {
      if (member === activeKey) {
        continue;
      }
      const before = store.get(member);
      const after = Math.max(store.bounds.minWeight,
        before - this.rate * Math.max(0.0, before - store.bounds.initialWeight));
      if (after === before) {
        continue;
      }
      store.set(member, after);
      updates.push({
        key: member, before, after, delta: after - before, tick,
        modulator: 0.0, eligibility: 1.0,
        rule: `anti-hebbian-v1:${group.name}`,
      });
    }
    return updates;
  }
}
