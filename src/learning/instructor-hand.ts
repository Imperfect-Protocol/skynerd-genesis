/**
 * The instructor's hand: bounded-rate easing toward raw phase targets,
 * shared by the demo pilot and the recovery stabilizer.
 */
/**
 * The instructor's hand: eases commanded deflections toward the raw
 * phase targets at bounded rates. All inputs on the flight controls
 * are smooth — the yoke never jumps, even when a phase changes the
 * law underneath.
 *
 * Per-channel easing rates: the instructor demonstrates at the
 * STUDENT'S hand speed — one ACTION_DELTA per decision tick window
 * (0.05 rad per 0.2 s = 0.25/s). A faster hand carves a pull the
 * student's ±0.05/decision vocabulary cannot track: the demo's
 * stamps land on a path through (reading, yoke) space the student
 * physically cannot follow, and every replay diverges from the
 * lesson it was shown. The instructor shows the maneuver the way a
 * student's hands can fly it.
 */
export class InstructorHand {
  readonly commands: Float64Array;
  /** The DEMO hand moves at the student's own speed; the RECOVERY
   *  hand (the swarm's stabilizer) moves four times firmer — taking
   *  over a dive at demo speed is arriving late with good manners. */
  private static readonly DEMO_RATES = [0.25, 0.25, 0.25, 0.25];
  private static readonly FIRM_RATES = [1.0, 1.0, 1.0, 1.0];
  private readonly rates: readonly number[];

  constructor(commands: ArrayLike<number>, rates?: readonly number[]) {
    this.commands = Float64Array.from(commands);
    this.rates = rates ?? InstructorHand.DEMO_RATES;
  }

  /** The swarm's recovery hand. */
  static firm(): readonly number[] {
    return InstructorHand.FIRM_RATES;
  }

  /** One tick of easing toward the raw targets. */
  easeToward(targets: ArrayLike<number>, dt: number): Float64Array {
    for (let channel = 0; channel < 4; channel++) {
      const rate = this.rates[channel] * dt;
      const delta = Math.max(-rate,
        Math.min(rate, targets[channel] - this.commands[channel]));
      this.commands[channel] += delta;
    }
    return this.commands;
  }
}
