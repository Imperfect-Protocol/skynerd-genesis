/**
 * Independent left/right wheel-brake actuators.
 *
 * Each brake pedal is a normalized 0..1 demand. The pedals slew at a
 * bounded rate so a keyboard press ramps the toe brake instead of stepping
 * the tyre force. Only the Player's controls write these actuators.
 */
export const WHEEL_BRAKE_SLEW_RATE_PER_S = 4.0;

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.0;
  return Math.max(0.0, Math.min(1.0, value));
}

function approach(current: number, target: number, maxStep: number): number {
  const delta = target - current;
  return current + Math.max(-maxStep, Math.min(maxStep, delta));
}

export class WheelBrakeActuator {
  private leftValue = 0.0;
  private rightValue = 0.0;

  get left(): number { return this.leftValue; }
  get right(): number { return this.rightValue; }

  command(left: number, right: number, dt: number): void {
    if (!(dt > 0.0) || !Number.isFinite(dt)) {
      throw new Error("dt must be finite and positive");
    }
    const maxStep = WHEEL_BRAKE_SLEW_RATE_PER_S * dt;
    this.leftValue = approach(this.leftValue, clamp01(left), maxStep);
    this.rightValue = approach(this.rightValue, clamp01(right), maxStep);
  }

  reset(): void {
    this.leftValue = 0.0;
    this.rightValue = 0.0;
  }
}
