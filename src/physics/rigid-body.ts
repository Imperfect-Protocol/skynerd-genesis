/**
 * 6-DOF rigid body flight at a fixed tick.
 *
 * State: position, velocity (world frame, +Z up), attitude (quaternion,
 * body X forward / Y right / Z up), and body angular rates (p, q, r).
 *
 * Integration at each fixed dt:
 * 1. Evaluate each lifting surface at its own local airflow velocity
 *    (body velocity + omega x r), local AoA, ASI-dependent stall, and
 *    surface force. Sum forces and r x F moments.
 * 2. Velocity += (force / mass + gravity) * dt; position += velocity * dt.
 * 3. Angular rates += (moment / inertia) * dt (surface moments include
 *    control, stability and aerodynamic damping); attitude advances by
 *    body rates and renormalizes.
 *
 * Determinism: same state + same inputs + same dt + same gust seed =>
 * identical trajectory.
 */
import { Vec3 } from "../core/vec.js";
import { Quaternion } from "../core/quaternion.js";
import {
  AeroDiag, AeroTables, GRAVITY, RHO_SEA_LEVEL, StallState, evaluateAero,
} from "./aero.js";
import { SurfacesState } from "./surfaces.js";
import { GustField, STILL_AIR, type GustSample } from "./gusts.js";

export class RigidBody {
  position: Vec3;
  velocity: Vec3;
  attitude: Quaternion;
  rateP = 0.0;   // roll rate, rad/s, about body +X
  rateQ = 0.0;   // pitch rate, rad/s, about body +Y
  rateR = 0.0;   // yaw rate, rad/s, about body +Z
  /** Seconds spent below stall speed (episode bookkeeping). */
  slowSeconds = 0.0;
  readonly tables: AeroTables;
  /** Deterministic gust stream attached to this body (null = still air). */
  readonly gusts: GustField | null;
  /** Progressive per-surface separation state (lift loss lags AoA). */
  readonly stallState = new StallState();
  /** Latest aerodynamic diagnostics (surface AoAs, stalls, forces). */
  lastDiag: AeroDiag | null = null;
  /** Simulation time in seconds, advanced once per physics tick. */
  simulationTime = 0.0;

  constructor(position: Vec3, velocity: Vec3, yaw = 0.0, pitch = 0.0, roll = 0.0,
              tables: AeroTables | null = null,
              gusts: GustField | null = null) {
    this.position = position;
    this.velocity = velocity;
    this.attitude = Quaternion.fromEuler(yaw, pitch, roll);
    this.tables = tables ?? new AeroTables();
    this.gusts = gusts;
  }

  get bodyAxes(): [Vec3, Vec3, Vec3] {
    return this.attitude.bodyAxes();
  }

  /** Deck pitch (rad, positive nose up): independent of bank. */
  get deckPitch(): number {
    const [forward] = this.bodyAxes;
    return Math.asin(Math.max(-1.0, Math.min(1.0, forward.z)));
  }

  /**
   * Bank (rad, positive = right wing down), independent of pitch: the
   * atan2 form stays true while the deck pitch moves, where asin(right.z)
   * would read a pitch change as a bank change.
   */
  get bank(): number {
    const [, right, up] = this.bodyAxes;
    return -Math.atan2(right.z, up.z);
  }

  /** Current deterministic gust sample (still air when no gust field). */
  gustSample(): GustSample {
    return this.gusts === null ? STILL_AIR
      : this.gusts.sample(this.simulationTime);
  }

  /** Velocity relative to the local air mass (world frame). */
  airVelocity(): Vec3 {
    if (this.gusts === null) {
      return this.velocity;
    }
    return this.velocity.sub(this.gusts.sample(this.simulationTime).wind);
  }

  /** Indicated airspeed: speed through the air mass, not over ground. */
  airAirspeed(): number {
    return this.airVelocity().length();
  }

  /** Advance one fixed physics tick. Returns aero diagnostics. */
  step(servos: SurfacesState, dt: number,
       gravity: Vec3 = GRAVITY, rho: number = RHO_SEA_LEVEL,
       agl: number = Number.POSITIVE_INFINITY): AeroDiag {
    if (dt <= 0.0) {
      throw new Error("dt must be positive");
    }
    const tables = this.tables;
    const [forward, right, up] = this.bodyAxes;
    const rates: [number, number, number] =
      [this.rateP, this.rateQ, this.rateR];
    const { force, moment, diag } = evaluateAero(
      this.velocity, forward, right, up, servos, tables, rho, agl,
      rates, this.gusts, this.position, this.simulationTime,
      this.stallState, dt);
    this.lastDiag = diag;
    this.velocity = this.velocity.add(
      force.scale(1.0 / tables.mass).add(gravity).scale(dt));
    this.position = this.position.add(this.velocity.scale(dt));

    const [ix, iy, iz] = [tables.inertiaX, tables.inertiaY, tables.inertiaZ];
    // Tiny numerical implicit damping only: aerodynamic damping is now
    // produced by the distributed surface forces themselves.
    const damping = 1.0 + 0.05 * dt;
    this.rateP = (this.rateP + (moment.x / ix) * dt) / damping;
    this.rateQ = (this.rateQ + (moment.y / iy) * dt) / damping;
    this.rateR = (this.rateR + (moment.z / iz) * dt) / damping;

    this.attitude = this.attitude.integrateBodyRates(
      this.rateP, this.rateQ, this.rateR, dt);
    this.simulationTime += dt;
    return diag;
  }
}
