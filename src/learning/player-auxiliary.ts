/**
 * Player-only auxiliary controls: flap detent selection and independent
 * left/right wheel-brake demands. Flap up/down keys are edge-triggered so
 * one press moves exactly one detent; wheel-brake keys are held.
 */
import type { AuxiliaryControlTargets } from "../physics/auxiliary-controls.js";
import { FLAP_POSITIONS_DEG } from "../physics/flaps.js";

export interface PlayerAuxiliaryKeys {
  readonly flapsDown: boolean;
  readonly flapsUp: boolean;
  readonly brakeLeft: boolean;
  readonly brakeRight: boolean;
}

export class PlayerAuxiliaryControls {
  private selector = 0;
  private previousFlapsDown = false;
  private previousFlapsUp = false;

  get flapSelector(): number {
    return this.selector;
  }

  step(keys: PlayerAuxiliaryKeys): void {
    if (keys.flapsDown && !this.previousFlapsDown) {
      this.selector = Math.min(FLAP_POSITIONS_DEG.length - 1,
        this.selector + 1);
    } else if (keys.flapsUp && !this.previousFlapsUp) {
      this.selector = Math.max(0, this.selector - 1);
    }
    this.previousFlapsDown = keys.flapsDown;
    this.previousFlapsUp = keys.flapsUp;
  }

  targets(keys: PlayerAuxiliaryKeys): AuxiliaryControlTargets {
    return {
      flapSelector: this.selector,
      brakeLeft: keys.brakeLeft ? 1.0 : 0.0,
      brakeRight: keys.brakeRight ? 1.0 : 0.0,
    };
  }

  reset(): void {
    this.selector = 0;
    this.previousFlapsDown = false;
    this.previousFlapsUp = false;
  }
}
