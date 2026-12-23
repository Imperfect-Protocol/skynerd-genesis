/**
 * THE PLAYER — Solo: Player. A human at the machine's levers:
 *
 *   Arrow Left / Right   yoke roll (aileron)
 *   Arrow Down / Up      yoke pitch (pull back = nose up / push = nose down)
 *   Z / X                rudder left / right
 *   Q / A                throttle up / down
 *   D / E                trim pull / push (persistent elevator bias)
 *
 * Keys set held targets; the pilot moves the lever targets at bounded
 * rates, and the yoke/rudder spring back to neutral when released.
 * Throttle stays where it is left. The machine still consumes commands
 * through its own sealed Aircraft.command path.
 */
import { SURFACE_LIMITS } from "../physics/surfaces.js";
import type { Pilot, PilotSighting } from "./pilot-contracts.js";

export class PlayerInput {
  private readonly keys = new Set<string>();

  setKey(code: string, down: boolean): void {
    if (down) {
      this.keys.add(code);
    } else {
      this.keys.delete(code);
    }
  }

  isDown(code: string): boolean {
    return this.keys.has(code);
  }

  clear(): void {
    this.keys.clear();
  }

  get left(): boolean { return this.keys.has("ArrowLeft"); }
  get right(): boolean { return this.keys.has("ArrowRight"); }
  get up(): boolean { return this.keys.has("ArrowUp"); }
  get down(): boolean { return this.keys.has("ArrowDown"); }
  get rudderLeft(): boolean { return this.keys.has("KeyZ"); }
  get rudderRight(): boolean { return this.keys.has("KeyX"); }
  get throttleUp(): boolean { return this.keys.has("KeyQ"); }
  get throttleDown(): boolean { return this.keys.has("KeyA"); }
  get trimPull(): boolean { return this.keys.has("KeyD"); }
  get trimPush(): boolean { return this.keys.has("KeyE"); }
}

/** The one keyboard state shared by the UI and any player-piloted machine. */
export const playerInput = new PlayerInput();

export const PLAYER_CONTROL_CODES: readonly string[] = [
  "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
  "KeyZ", "KeyX", "KeyQ", "KeyA", "KeyD", "KeyE",
];

const SURFACE_RATE_RAD_S = 0.8;
const THROTTLE_RATE_PER_S = 0.6;
const TRIM_RATE_RAD_S = 0.05;
const TRIM_LIMIT = 0.10;

function approach(current: number, target: number, maxStep: number): number {
  const delta = target - current;
  return current + Math.max(-maxStep, Math.min(maxStep, delta));
}

function directionsOf(input: PlayerInput): readonly number[] {
  return [
    (input.right ? 1 : 0) - (input.left ? 1 : 0),
    (input.down ? 1 : 0) - (input.up ? 1 : 0),
    (input.rudderRight ? 1 : 0) - (input.rudderLeft ? 1 : 0),
    (input.throttleUp ? 1 : 0) - (input.throttleDown ? 1 : 0),
  ];
}

export class PlayerPilot implements Pilot {
  private readonly levers = new Float64Array(4);
  private initialized = false;
  private trimValue = 0.0;

  get trim(): number {
    return this.trimValue;
  }

  constructor(private readonly input: PlayerInput = playerInput) {}

  /** Start from the machine's current lever targets when taking over. */
  reseat(commands: ArrayLike<number>): void {
    for (let channel = 0; channel < 4; channel++) {
      this.levers[channel] = commands[channel] ?? 0.0;
    }
    this.initialized = true;
  }

  step(sighting: PilotSighting, commands: Float64Array): Float64Array {
    if (!this.initialized) {
      this.reseat(commands);
    }
    const dt = sighting.dt;
    const maxSurfaceStep = SURFACE_RATE_RAD_S * dt;
    const maxThrottleStep = THROTTLE_RATE_PER_S * dt;
    const aileronLimit = SURFACE_LIMITS[0]![1];
    const elevatorLimit = SURFACE_LIMITS[1]![1];
    const rudderLimit = SURFACE_LIMITS[2]![1];

    const aileronTarget = (this.input.right ? 1 : 0)
      - (this.input.left ? 1 : 0);
    this.trimValue = Math.max(-TRIM_LIMIT, Math.min(TRIM_LIMIT,
      this.trimValue + ((this.input.trimPull ? 1 : 0)
        - (this.input.trimPush ? 1 : 0)) * TRIM_RATE_RAD_S * dt));
    const elevatorTarget = Math.max(-elevatorLimit, Math.min(elevatorLimit,
      ((this.input.down ? 1 : 0) - (this.input.up ? 1 : 0)) * elevatorLimit
      + this.trimValue));
    const rudderTarget = (this.input.rudderRight ? 1 : 0)
      - (this.input.rudderLeft ? 1 : 0);

    this.levers[0] = approach(this.levers[0]!, aileronTarget * aileronLimit,
      maxSurfaceStep);
    this.levers[1] = approach(this.levers[1]!, elevatorTarget,
      maxSurfaceStep);
    this.levers[2] = approach(this.levers[2]!, rudderTarget * rudderLimit,
      maxSurfaceStep);
    if (this.input.throttleUp) {
      this.levers[3] = approach(this.levers[3]!, 1.0, maxThrottleStep);
    } else if (this.input.throttleDown) {
      this.levers[3] = approach(this.levers[3]!, 0.0, maxThrottleStep);
    }
    this.levers[3] = Math.max(0.0, Math.min(1.0, this.levers[3]!));
    return Float64Array.from(this.levers);
  }

  relax(commands: Float64Array, _dt: number): Float64Array {
    return commands;
  }

  get heldByInstructor(): boolean {
    return false;
  }

  /** Active key directions per channel, for the cockpit's AERT lights:
   *  aileron, elevator, rudder, throttle; -1/0/+1. */
  get directions(): readonly number[] {
    return directionsOf(this.input);
  }
}

/** Pair: Player — the AI flies; the player's keyboard adds a bounded
 *  offset on top of the AI's lever targets. Yoke/rudder offsets spring
 *  back to zero; throttle offset holds where it was left. */
export class PlayerOverlay {
  private readonly offsets = new Float64Array(4);
  private trimValue = 0.0;

  get trim(): number {
    return this.trimValue;
  }

  constructor(private readonly input: PlayerInput = playerInput) {}

  reset(): void {
    this.offsets.fill(0.0);
    this.trimValue = 0.0;
  }

  get directions(): readonly number[] {
    return directionsOf(this.input);
  }

  step(sighting: PilotSighting, base: ArrayLike<number>): Float64Array {
    const dt = sighting.dt;
    const surfaceStep = SURFACE_RATE_RAD_S * dt;
    const throttleStep = THROTTLE_RATE_PER_S * dt;
    const aileronLimit = SURFACE_LIMITS[0]![1];
    const elevatorLimit = SURFACE_LIMITS[1]![1];
    const rudderLimit = SURFACE_LIMITS[2]![1];
    this.trimValue = Math.max(-TRIM_LIMIT, Math.min(TRIM_LIMIT,
      this.trimValue + ((this.input.trimPull ? 1 : 0)
        - (this.input.trimPush ? 1 : 0)) * TRIM_RATE_RAD_S * dt));
    const targets = [
      ((this.input.right ? 1 : 0) - (this.input.left ? 1 : 0))
        * aileronLimit,
      ((this.input.down ? 1 : 0) - (this.input.up ? 1 : 0))
        * elevatorLimit,
      ((this.input.rudderRight ? 1 : 0) - (this.input.rudderLeft ? 1 : 0))
        * rudderLimit,
    ];
    for (let channel = 0; channel < 3; channel++) {
      this.offsets[channel] = approach(this.offsets[channel]!,
        targets[channel]!, surfaceStep);
    }
    if (this.input.throttleUp) {
      this.offsets[3] = Math.min(1.0,
        this.offsets[3]! + throttleStep);
    } else if (this.input.throttleDown) {
      this.offsets[3] = Math.max(-1.0,
        this.offsets[3]! - throttleStep);
    }
    return Float64Array.of(
      Math.max(-aileronLimit, Math.min(aileronLimit,
        (base[0] ?? 0.0) + this.offsets[0]!)),
      Math.max(-elevatorLimit, Math.min(elevatorLimit,
        (base[1] ?? 0.0) + this.offsets[1]! + this.trimValue)),
      Math.max(-rudderLimit, Math.min(rudderLimit,
        (base[2] ?? 0.0) + this.offsets[2]!)),
      Math.max(0.0, Math.min(1.0,
        (base[3] ?? 0.0) + this.offsets[3]!)),
    );
  }
}
