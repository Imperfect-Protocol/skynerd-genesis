/**
 * Physics-driven airframe damage accumulator. Contacts contribute impact
 * energy / penetration / attitude damage; crossing the threshold marks the
 * airframe crashed with the dominant cause. No scripted position override.
 */
export type CrashCause =
  | "terrain" | "tree" | "boulder" | "house" | "tower" | "obstacle"
  | "rollover" | "water" | null;

export const DAMAGE_CRASH_THRESHOLD = 1.0;

export class DamageModel {
  private value = 0.0;
  private crashedValue = false;
  private causeValue: CrashCause = null;
  private peakImpactValue = 0.0;

  get damage(): number {
    return this.value;
  }

  get crashed(): boolean {
    return this.crashedValue;
  }

  get cause(): CrashCause {
    return this.causeValue;
  }

  get peakImpact(): number {
    return this.peakImpactValue;
  }

  /** Accumulate one contact's damage; negative/non-finite values ignored. */
  apply(amount: number, cause: CrashCause, impactSpeed = 0.0): void {
    if (!Number.isFinite(amount) || amount <= 0.0) {
      return;
    }
    if (Number.isFinite(impactSpeed)) {
      this.peakImpactValue = Math.max(this.peakImpactValue, impactSpeed);
    }
    this.value = Math.min(2.0, this.value + amount);
    if (!this.crashedValue && this.value >= DAMAGE_CRASH_THRESHOLD) {
      this.crashedValue = true;
      this.causeValue = cause;
    }
  }

  reset(): void {
    this.value = 0.0;
    this.crashedValue = false;
    this.causeValue = null;
    this.peakImpactValue = 0.0;
  }
}
