/**
 * 6-DOF rigid body flight at a fixed tick.
 *
 * State: position, velocity (world frame, +Z up), attitude (quaternion,
 * right-handed body X forward / Y left / Z up), and body angular rates
 * (p > 0 roll right, q > 0 pitch down, r > 0 yaw left).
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
  AeroDiag, AeroTables, GRAVITY, RHO_SEA_LEVEL,
  evaluateAero,
} from "./aero.js";
import { SurfacesState } from "./surfaces.js";
import { GustField, STILL_AIR, type GustSample } from "./gusts.js";
import {
  DEFAULT_DISTRIBUTED_POINTS_CONFIG,
  integratePhysicsModel,
  type DistributedPointsConfig,
  type PhysicsModelId,
} from "./physics-model.js";

export class RigidBody {
  position: Vec3;
  velocity: Vec3;
  attitude: Quaternion;
  rateP = 0.0;   // roll rate, rad/s, about body +X
  rateQ = 0.0;   // pitch rate, rad/s, about body +Y
  rateR = 0.0;   // yaw rate, rad/s, about body +Z
  /** Body-frame angular momentum, integrated from torque impulses. */
  angularMomentum = Vec3.zero();
  /** Seconds spent below stall speed (episode bookkeeping). */
  slowSeconds = 0.0;
  readonly tables: AeroTables;
  /** Deterministic gust stream attached to this body (null = still air). */
  readonly gusts: GustField | null;
  /** Latest aerodynamic diagnostics (surface AoAs, stalls, forces). */
  lastDiag: AeroDiag | null = null;
  /** Simulation time in seconds, advanced once per physics tick. */
  simulationTime = 0.0;
  /** Selectable physics integration model. */
  physicsModel: PhysicsModelId = "rigid-sum";
  /** Coefficients for distributed-points model (testable). */
  distributedPointsConfig: DistributedPointsConfig = DEFAULT_DISTRIBUTED_POINTS_CONFIG;

  constructor(position: Vec3, velocity: Vec3, yaw = 0.0, pitch = 0.0, roll = 0.0,
              tables: AeroTables | null = null,
              gusts: GustField | null = null,
              physicsModel: PhysicsModelId = "rigid-sum") {
    this.position = position;
    this.velocity = velocity;
    this.attitude = Quaternion.fromEuler(yaw, pitch, roll);
    this.tables = tables ?? new AeroTables();
    this.gusts = gusts;
    this.physicsModel = physicsModel;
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
   * Bank (rad, positive = right wing down), independent of pitch.
   * In right-handed FLU (X forward, Y left, Z up), the second body axis is
   * `left`, so positive `left.z` means the left wing is up (right wing down).
   */
  get bank(): number {
    const [, left, up] = this.bodyAxes;
    return Math.atan2(left.z, up.z);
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
    const [forward, left, up] = this.bodyAxes;
    const rates: [number, number, number] =
      [this.rateP, this.rateQ, this.rateR];
    const { force, moment, pointForces, diag } = evaluateAero(
      this.velocity, forward, left, up, servos, tables, rho, agl,
      rates, this.gusts, this.position, this.simulationTime);
    this.lastDiag = diag;

    if (this.physicsModel === "distributed-points") {
      // Distributed model (experimental): integrate per-point linear momentum buffers.
      const gravityBody = new Vec3(
        gravity.dot(forward), gravity.dot(left), gravity.dot(up));
      const integrated = integratePhysicsModel(
        this.physicsModel,
        {
          mass: tables.mass,
          inertia: [tables.inertiaX, tables.inertiaY, tables.inertiaZ],
          inertiaProducts: tables.inertiaProducts,
          velocity: new Vec3(
            this.velocity.dot(forward),
            this.velocity.dot(left),
            this.velocity.dot(up)),
          angularMomentum: this.angularMomentum,
          rateP: this.rateP, rateQ: this.rateQ, rateR: this.rateR,
        },
        pointForces,
        gravityBody,
        dt,
        this.distributedPointsConfig,
      );
      // Convert integrated body-frame velocity back to world frame.
      const vBody = integrated.velocity;
      this.velocity = forward.scale(vBody.x).add(left.scale(vBody.y)).add(up.scale(vBody.z));
      this.angularMomentum = integrated.angularMomentum;
      this.rateP = integrated.rateP;
      this.rateQ = integrated.rateQ;
      this.rateR = integrated.rateR;
    } else {
      // Rigid-sum (default): linear impulse in world frame, angular in body frame.
      const linearMomentum = this.velocity.scale(tables.mass);
      const forceImpulse = force.add(gravity.scale(tables.mass)).scale(dt);
      this.velocity = linearMomentum.add(forceImpulse).scale(1.0 / tables.mass);

      const [ix, iy, iz] = [tables.inertiaX, tables.inertiaY, tables.inertiaZ];
      const omega = new Vec3(this.rateP, this.rateQ, this.rateR);
      const inertiaMomentum = new Vec3(omega.x * ix, omega.y * iy, omega.z * iz);
      const torqueImpulse = moment.scale(dt);
      this.angularMomentum = inertiaMomentum.add(torqueImpulse)
        .sub(omega.cross(inertiaMomentum).scale(dt));
      this.rateP = this.angularMomentum.x / ix;
      this.rateQ = this.angularMomentum.y / iy;
      this.rateR = this.angularMomentum.z / iz;
    }
    // Position integrates velocity over the frame.
    this.position = this.position.add(this.velocity.scale(dt));

    this.attitude = this.attitude.integrateBodyRates(
      this.rateP, this.rateQ, this.rateR, dt);
    this.simulationTime += dt;
    return diag;
  }
}
