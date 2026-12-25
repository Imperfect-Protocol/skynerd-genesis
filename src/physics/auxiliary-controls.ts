/**
 * Auxiliary flight controls that are not part of the four-channel
 * aileron/elevator/rudder/throttle servo bank: wing flaps and independent
 * left/right wheel brakes. All fields are physical actuator outputs.
 */
export interface AuxiliaryControls {
  /** Actual flap deflection, radians from the clean wing (>= 0). */
  readonly flapRad: number;
  /** Left main-wheel toe-brake pressure, 0..1. */
  readonly brakeLeft: number;
  /** Right main-wheel toe-brake pressure, 0..1. */
  readonly brakeRight: number;
}


/**
 * Commanded targets for the auxiliary actuators. Flap selection is a
 * detent index (0..3: 0°, 10°, 20°, 30°); wheel-brake demands are 0..1.
 * AI and instructor controllers pass no auxiliary targets, which the
 * machine treats as neutral (flaps retracted, brakes released).
 */
export interface AuxiliaryControlTargets {
  readonly flapSelector: number;
  readonly brakeLeft: number;
  readonly brakeRight: number;
}

export const NEUTRAL_AUXILIARY_TARGETS: AuxiliaryControlTargets = Object.freeze({
  flapSelector: 0,
  brakeLeft: 0.0,
  brakeRight: 0.0,
});
