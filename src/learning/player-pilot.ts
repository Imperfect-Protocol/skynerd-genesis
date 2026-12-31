/**
 * THE PLAYER — Solo: Player. A human at the machine's levers:
 *
 *   Arrow Left / Right   yoke roll (aileron)
 *   Arrow Down / Up      yoke pitch (pull back = nose up / push = nose down)
 *   Shift (held)         full yoke deflection; without Shift the yoke
 *                        keys command only half deflection
 *   Alt / Option (held)  fine yoke: quarter deflection (beats Shift)
 *   Z / X                rudder left / right
 *   Q / A                throttle up / down (A at idle + stopped on runway
 *                        shuts the engine off; Q restarts it)
 *   D / E                trim nose-up / nose-down (negative / positive tab)
 *   F / G                flaps down / up (one detent per press)
 *   C / V                left / right wheel brake (held)
 *   H                    toggle landing/taxi headlights
 *
 * Keys set held targets; the pilot moves the lever targets at bounded
 * rates, and the yoke/rudder spring back to neutral when released.
 * Throttle stays where it is left. The machine still consumes commands
 * through its own sealed Aircraft.command path.
 */
import {
  SURFACE_LIMITS, surfaceDeflectionRad, trimElevatorBiasRad,
  trimNormalizedFromElevatorBias, trimTabDeflectionRad,
} from "../physics/surfaces.js";
import type { AuxiliaryControlTargets } from "../physics/auxiliary-controls.js";
import { PlayerAuxiliaryControls } from "./player-auxiliary.js";
import type { Pilot, PilotSighting } from "./pilot-contracts.js";
import { isOnRunway } from "../core/world.js";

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
  get flapsDown(): boolean { return this.keys.has("KeyF"); }
  get flapsUp(): boolean { return this.keys.has("KeyG"); }
  get brakeLeft(): boolean { return this.keys.has("KeyC"); }
  get brakeRight(): boolean { return this.keys.has("KeyV"); }
  /** Shift held: the yoke keys command full deflection instead of half. */
  get shift(): boolean {
    return this.keys.has("ShiftLeft") || this.keys.has("ShiftRight");
  }
  /** Alt/Option held: fine control, quarter yoke deflection. */
  get alt(): boolean {
    return this.keys.has("AltLeft") || this.keys.has("AltRight");
  }

  /** Yoke deflection scale for the current keyboard state: quarter with
   *  Alt/Option, full with Shift, half otherwise. Rudder/throttle
   *  unscaled. */
  get yokeScale(): number {
    if (this.alt) return 0.25;
    return this.shift ? 1.0 : 0.5;
  }
}

/** The one keyboard state shared by the UI and any player-piloted machine. */
export const playerInput = new PlayerInput();

export const PLAYER_CONTROL_CODES: readonly string[] = [
  "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
  "KeyZ", "KeyX", "KeyQ", "KeyA", "KeyD", "KeyE",
  "KeyF", "KeyG", "KeyC", "KeyV", "KeyH",
  "ShiftLeft", "ShiftRight", "AltLeft", "AltRight",
];

const SURFACE_RATE_RAD_S = 0.8;
const THROTTLE_RATE_PER_S = 0.6;
/** Normalized trim rate (-1..0..1 covering C172S trim tab -19°..0°..+22°). */
const TRIM_RATE_PER_S = 0.25;
const TRIM_LIMIT = 1.0;

/** Effective elevator bias from the C172S trim tab (-19°..+22°). */
function trimElevatorBias(normalizedTrim: number): number {
  return trimElevatorBiasRad(normalizedTrim);
}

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
  private readonly auxiliary = new PlayerAuxiliaryControls();
  private initialized = false;
  private trimValue = 0.0;
  private throttleDownHeld = false;

  /** Trim-tab deflection in radians (positive tab up = nose-down trim). */
  get trim(): number {
    return trimTabDeflectionRad(this.trimValue);
  }

  get auxiliaryTargets(): AuxiliaryControlTargets {
    return this.auxiliary.targets(this.input);
  }

  constructor(private readonly input: PlayerInput = playerInput) {}

  /** Start from the machine's current lever targets when taking over. */
  reseat(commands: ArrayLike<number>): void {
    for (let channel = 0; channel < 4; channel++) {
      this.levers[channel] = commands[channel] ?? 0.0;
    }
    this.trimValue = trimNormalizedFromElevatorBias(this.levers[1]!);
    this.auxiliary.reset();
    this.initialized = true;
  }

  step(sighting: PilotSighting, commands: Float64Array): Float64Array {
    if (!this.initialized) {
      this.reseat(commands);
    }
    const dt = sighting.dt;
    this.auxiliary.step(this.input);
    const maxSurfaceStep = SURFACE_RATE_RAD_S * dt;
    const maxThrottleStep = THROTTLE_RATE_PER_S * dt;
    const [ailMin, ailMax] = SURFACE_LIMITS[0]!;
    const [elevMin, elevMax] = SURFACE_LIMITS[1]!;
    const [rudMin, rudMax] = SURFACE_LIMITS[2]!;

    // The yoke keys command half deflection normally; holding Shift
    // unlocks the full mechanical range. Trim bias is never scaled.
    const yokeScale = this.input.yokeScale;
    const aileronDir = (this.input.right ? 1 : 0) - (this.input.left ? 1 : 0);
    const aileronTarget = Math.max(ailMin, Math.min(ailMax,
      yokeScale * surfaceDeflectionRad(0, aileronDir)));
    // D trims nose-up (negative tab) and E trims nose-down (positive tab).
    this.trimValue = Math.max(-TRIM_LIMIT, Math.min(TRIM_LIMIT,
      this.trimValue + ((this.input.trimPush ? 1 : 0)
        - (this.input.trimPull ? 1 : 0)) * TRIM_RATE_PER_S * dt));
    const elevatorDir = (this.input.down ? 1 : 0) - (this.input.up ? 1 : 0);
    const elevatorTarget = Math.max(elevMin, Math.min(elevMax,
      yokeScale * surfaceDeflectionRad(1, elevatorDir)
        + trimElevatorBias(this.trimValue)));
    const rudderDir = (this.input.rudderRight ? 1 : 0)
      - (this.input.rudderLeft ? 1 : 0);
    const rudderTarget = Math.max(rudMin, Math.min(rudMax,
      surfaceDeflectionRad(2, rudderDir)));

    this.levers[0] = approach(this.levers[0]!, aileronTarget,
      maxSurfaceStep);
    this.levers[1] = approach(this.levers[1]!, elevatorTarget,
      maxSurfaceStep);
    this.levers[2] = approach(this.levers[2]!, rudderTarget,
      maxSurfaceStep);
    if (this.input.throttleUp) {
      this.levers[3] = approach(this.levers[3]!, 1.0, maxThrottleStep);
    } else if (this.input.throttleDown) {
      this.levers[3] = approach(this.levers[3]!, 0.0, maxThrottleStep);
    }
    this.levers[3] = Math.max(0.0, Math.min(1.0, this.levers[3]!));
    this.updateEngineState(sighting);
    return Float64Array.from(this.levers);
  }

  /** Engine shutdown/restart on the runway: A edge-triggered at idle and
   *  fully stopped shuts the engine off; Q restarts it when stopped. */
  private updateEngineState(sighting: PilotSighting): void {
    const body = sighting.body;
    if (body === undefined || sighting.groundM === undefined) return;
    const down = this.input.throttleDown;
    const pressed = down && !this.throttleDownHeld;
    this.throttleDownHeld = down;
    const onRunway = isOnRunway(body.position.x, body.position.y);
    const stopped = Math.hypot(body.velocity.x, body.velocity.y) <= 0.5
      && Math.abs(body.velocity.z) <= 0.5;
    const onGround = body.onGround;
    if (body.engineOn && pressed && onRunway && stopped && onGround
        && this.levers[3]! <= 0.001) {
      body.engineOn = false;
    } else if (!body.engineOn && this.input.throttleUp
               && onRunway && stopped && onGround) {
      body.engineOn = true;
    }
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
  private readonly auxiliary = new PlayerAuxiliaryControls();
  private trimValue = 0.0;

  /** Trim-tab deflection in radians (positive tab up = nose-down trim). */
  get trim(): number {
    return trimTabDeflectionRad(this.trimValue);
  }

  get auxiliaryTargets(): AuxiliaryControlTargets {
    return this.auxiliary.targets(this.input);
  }

  /** Current bounded overlay offsets [aileron, elevator, rudder, throttle]. */
  get correction(): Float64Array {
    return Float64Array.from(this.offsets);
  }

  constructor(private readonly input: PlayerInput = playerInput) {}

  reset(): void {
    this.offsets.fill(0.0);
    this.trimValue = 0.0;
    this.auxiliary.reset();
  }

  get directions(): readonly number[] {
    return directionsOf(this.input);
  }

  step(sighting: PilotSighting, base: ArrayLike<number>): Float64Array {
    const dt = sighting.dt;
    this.auxiliary.step(this.input);
    const surfaceStep = SURFACE_RATE_RAD_S * dt;
    const throttleStep = THROTTLE_RATE_PER_S * dt;
    const [ailMin, ailMax] = SURFACE_LIMITS[0]!;
    const [elevMin, elevMax] = SURFACE_LIMITS[1]!;
    const [rudMin, rudMax] = SURFACE_LIMITS[2]!;
    this.trimValue = Math.max(-TRIM_LIMIT, Math.min(TRIM_LIMIT,
      this.trimValue + ((this.input.trimPush ? 1 : 0)
        - (this.input.trimPull ? 1 : 0)) * TRIM_RATE_PER_S * dt));
    // Yoke offsets scale with the Shift modifier (half normally, full
    // with Shift held); rudder and throttle stay at full response.
    const yokeScale = this.input.yokeScale;
    const targets = [
      yokeScale
        * surfaceDeflectionRad(0, (this.input.right ? 1 : 0) - (this.input.left ? 1 : 0)),
      yokeScale
        * surfaceDeflectionRad(1, (this.input.down ? 1 : 0) - (this.input.up ? 1 : 0)),
      surfaceDeflectionRad(2, (this.input.rudderRight ? 1 : 0) - (this.input.rudderLeft ? 1 : 0)),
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
      Math.max(ailMin, Math.min(ailMax,
        (base[0] ?? 0.0) + this.offsets[0]!)),
      Math.max(elevMin, Math.min(elevMax,
        (base[1] ?? 0.0) + this.offsets[1]! + trimElevatorBias(this.trimValue))),
      Math.max(rudMin, Math.min(rudMax,
        (base[2] ?? 0.0) + this.offsets[2]!)),
      Math.max(0.0, Math.min(1.0,
        (base[3] ?? 0.0) + this.offsets[3]!)),
    );
  }
}
