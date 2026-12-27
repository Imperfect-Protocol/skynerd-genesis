/**
 * Simulator adapter (M2): wraps the existing sealed `Aircraft` and the
 * deterministic plant with a brain-facing interface. It normalises the
 * plant state into a SensorFrame, keeps the requested command and the
 * measured actuator response as SEPARATE fields, and exposes optional
 * deterministic initial-condition variation from the shared PCG64 seed.
 *
 * The adapter terminates at the simulator only: no hardware, no
 * autopilot, no flight-controller I/O.
 */
import { Vec3 } from "../../core/vec.js";
import { World } from "../../core/world.js";
import { Quaternion } from "../../core/quaternion.js";
import { rngFromSeed } from "../core/seeded-rng.js";
import { RigidBody } from "../../physics/rigid-body.js";
import { Aircraft } from "../../physics/aircraft.js";
import { AeroDiag, evaluateAero } from "../../physics/aero.js";
import { densityRatioAt } from "../../physics/atmosphere.js";
import { GustField } from "../../physics/gusts.js";
import { type EpisodeId, type FrameId, frameId, episodeId } from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { SensorFrame, type SensorFrameOptions, type TruthFrame }
  from "./sensor-frame.js";

export const BRAIN_DT = 0.02;           // 50 Hz fixed physics clock
export const TRIM_COMMAND = new Float64Array([0.0, 0.02485, 0.0, 0.8]);

export interface PlantScenario {
  readonly episodeId: EpisodeId;
  readonly seed: number;
  /** Optional initial perturbation (deterministic from seed). */
  readonly perturb?: boolean;
  readonly startPosition?: Vec3;
  readonly startVelocity?: Vec3;
  readonly worldHalfExtent?: number;
  readonly syntheticAerodynamicChannels?: boolean;
}

/** One tick's result: the observation and the separate command/response. */
export interface StepResult {
  readonly frame: SensorFrame;
  /** What the controller requested this tick (for comparison only). */
  readonly commanded: Float64Array;
  /** Measured simulated actuator positions after the slew. */
  readonly measuredActuators: Float64Array;
}

export class SimulatorPlant {
  readonly world: World;
  readonly aircraft: Aircraft;
  readonly episode: EpisodeId;
  readonly dt = BRAIN_DT;
  private readonly frameOptions: SensorFrameOptions;
  private tick: SimTick = 0;
  private lastCommand = Float64Array.from(TRIM_COMMAND);

  constructor(scenario: PlantScenario) {
    this.episode = scenario.episodeId;
    this.world = new World({ halfExtent: scenario.worldHalfExtent ?? 800.0 });
    const rng = rngFromSeed(scenario.seed);
    const position = scenario.startPosition
      ?? new Vec3(0.0, 0.0, 50.0);
    const velocity = scenario.startVelocity
      ?? new Vec3(38.0, 0.0, 0.0);
    const body = new RigidBody(position, velocity, 0.0, 0.0, 0.0,
      null, new GustField(scenario.seed));
    // `perturb` is an INITIAL-CONDITION seed for deterministic training
    // scenarios only; it is applied once in the constructor before the
    // first physics tick and is never used as a runtime state override.
    if (scenario.perturb === true) {
      body.velocity = new Vec3(
        38.0 + (rng.uniform() - 0.5) * 4.0,
        (rng.uniform() - 0.5) * 2.0,
        (rng.uniform() - 0.5) * 2.0);
      body.attitude = body.attitude.multiply(
        Quaternion.fromEuler(0.0, 0.0, (rng.uniform() - 0.5) * 0.1));
    }
    this.aircraft = new Aircraft(body);
    this.aircraft.command(TRIM_COMMAND, this.dt);
    this.frameOptions = {
      syntheticAerodynamicChannels:
        scenario.syntheticAerodynamicChannels === true,
    };
  }

  get currentTick(): SimTick {
    return this.tick;
  }

  get simTime(): number {
    return this.tick * this.dt;
  }

  get lastCommanded(): Float64Array {
    return Float64Array.from(this.lastCommand);
  }

  get measuredActuators(): Float64Array {
    return this.aircraft.surfacePositions;
  }

  /** Advance one fixed physics tick with the requested command. */
  step(command: ArrayLike<number>): StepResult {
    this.lastCommand = Float64Array.from(command as ArrayLike<number>);
    this.aircraft.command(this.lastCommand, this.dt);
    const agl = this.aircraft.body.position.z
      - this.world.terrainHeight(this.aircraft.body.position.x,
                                 this.aircraft.body.position.y);
    this.aircraft.step(this.dt, agl);
    const frame = this.observe();
    this.tick += 1;
    return {
      frame,
      commanded: Float64Array.from(this.lastCommand),
      measuredActuators: this.aircraft.surfacePositions,
    };
  }

  /** The current observation without stepping. */
  observe(): SensorFrame {
    return observeAircraft(this.aircraft, this.world, this.episode,
      frameId(`frame-${this.tick}`), this.tick, this.dt, this.frameOptions);
  }

  static episodeIdOf(text: string): EpisodeId {
    return episodeId(text);
  }
}

/**
 * Build a SensorFrame from any live `Aircraft` + `World` (used by the
 * simulator plant and by the read-only UI monitor). Truth is computed
 * from the same aero laws without stepping the body.
 */
export function observeAircraft(aircraft: Aircraft, world: World,
                                episode: EpisodeId, frame: FrameId,
                                tick: number, dt: number,
                                options: SensorFrameOptions = {}):
  SensorFrame {
  const body = aircraft.body;
  const [forward, left, up] = body.bodyAxes;
  const speed = body.velocity.length();
  const agl = body.position.z
    - world.terrainHeight(body.position.x, body.position.y);
  const rho = world.rho * densityRatioAt(body.position.z);
  const evaluated = evaluateAero(body.velocity, forward, left, up,
    { positions: aircraft.surfacePositions }, body.tables, rho, agl,
    [body.rateP, body.rateQ, body.rateR], body.gusts, body.position,
    body.simulationTime);
  const diag: AeroDiag = evaluated.diag;
  const truth: TruthFrame = {
    alphaRad: diag.alpha, sideslipRad: diag.beta, qDyn: diag.qDyn,
    liftCoefficient: diag.liftCoefficient, liftN: diag.lift,
    dragN: diag.drag, thrustN: diag.thrust, groundEffect: diag.groundEffect,
  };
  const heading = Math.atan2(forward.y, forward.x);
  const groundTrack = speed > 1e-6
    ? Math.atan2(body.velocity.y, body.velocity.x) : heading;
  // Turn coordinator reads positive for a RIGHT turn/spin. In right-handed
  // FLU, body yaw rate r > 0 is a LEFT turn, so negate it here (the raw
  // `yawRate` sensor stays right-handed) — holds through an inverted spin.
  const turnNumerator = -body.rateR;
  const turnCoordinator = Math.max(-1.0, Math.min(1.0,
    (turnNumerator / Math.max(0.2, Math.cos(body.deckPitch)))
    / (3.0 * Math.PI / 60.0)));
  const air = body.airVelocity();
  return SensorFrame.fromPlant(episode, frame, tick, dt, {
    position: { x: body.position.x, y: body.position.y, z: body.position.z },
    velocity: { x: body.velocity.x, y: body.velocity.y, z: body.velocity.z },
    airspeed: air.length(),
    headingRad: heading, groundTrackRad: groundTrack,
    pitchRad: body.deckPitch, bankRad: body.bank,
    rollRate: body.rateP, pitchRate: body.rateQ, yawRate: body.rateR,
    turnCoordinator,
    actuatorPositions: aircraft.surfacePositions,
    truth,
  }, options);
}
