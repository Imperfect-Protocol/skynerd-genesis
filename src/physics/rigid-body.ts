/**
 * Six-degree-of-freedom rigid body with aerodynamic and wheel-contact loads.
 * All external loads enter through body-frame point forces; their moments are
 * produced by the real lever arms in physics-model.ts. Wheel contact is part
 * of the same integration step, not a post-step velocity/position correction.
 */
import { Vec3 } from "../core/vec.js";
import { Quaternion } from "../core/quaternion.js";
import {
  AeroDiag, AeroTables, GRAVITY, RHO_SEA_LEVEL, evaluateAero,
} from "./aero.js";
import { SurfacesState } from "./surfaces.js";
import { GustField, STILL_AIR, type GustSample } from "./gusts.js";
import {
  DEFAULT_DISTRIBUTED_POINTS_CONFIG,
  integratePhysicsModel,
  type DistributedPointsConfig,
  type PhysicsModelId,
} from "./physics-model.js";
import {
  GearContact,
  DEFAULT_GEAR_CONTACT_CONFIG,
  NOSE_WHEEL_STEER_MAX_RAD,
  type GearContactConfig,
  type WheelContactDiag,
} from "./gear.js";
import type { AuxiliaryControls } from "./auxiliary-controls.js";

export class RigidBody {
  position: Vec3;
  velocity: Vec3;
  attitude: Quaternion;
  rateP = 0.0;
  rateQ = 0.0;
  rateR = 0.0;
  /** Body-frame angular momentum, kg m²/s. */
  angularMomentum = Vec3.zero();
  slowSeconds = 0.0;
  /** Engine running state; false cuts thrust and reads 0 RPM. */
  engineOn = true;
  readonly tables: AeroTables;
  readonly gusts: GustField | null;
  lastDiag: AeroDiag | null = null;
  lastGearDiag: readonly WheelContactDiag[] = [];
  simulationTime = 0.0;
  physicsModel: PhysicsModelId = "rigid-sum";
  distributedPointsConfig: DistributedPointsConfig = DEFAULT_DISTRIBUTED_POINTS_CONFIG;
  readonly gearContact: GearContact;

  constructor(
    position: Vec3,
    velocity: Vec3,
    yaw = 0.0,
    pitch = 0.0,
    roll = 0.0,
    tables: AeroTables | null = null,
    gusts: GustField | null = null,
    physicsModel: PhysicsModelId = "rigid-sum",
    gearConfig: GearContactConfig = DEFAULT_GEAR_CONTACT_CONFIG,
  ) {
    this.position = position;
    this.velocity = velocity;
    this.attitude = Quaternion.fromEuler(yaw, pitch, roll);
    this.tables = tables ?? new AeroTables();
    this.gusts = gusts;
    this.physicsModel = physicsModel;
    this.gearContact = new GearContact({ ...gearConfig, mass: this.tables.mass });
  }

  get bodyAxes(): [Vec3, Vec3, Vec3] {
    return this.attitude.bodyAxes();
  }

  get deckPitch(): number {
    const [forward] = this.bodyAxes;
    return Math.asin(Math.max(-1.0, Math.min(1.0, forward.z)));
  }

  get bank(): number {
    const [, left, up] = this.bodyAxes;
    return Math.atan2(left.z, up.z);
  }

  gustSample(): GustSample {
    return this.gusts === null ? STILL_AIR : this.gusts.sample(this.simulationTime);
  }

  airVelocity(): Vec3 {
    return this.velocity.sub(this.gustSample().wind);
  }

  airAirspeed(): number {
    return this.airVelocity().length();
  }

  /**
   * Advance one fixed tick. `agl` is the CG/body-datum height above the
   * horizontal ground plane. Pass Infinity when no ground plane is present.
   * Aerodynamic and gear forces are integrated together in one momentum solve.
   */
  step(
    servos: SurfacesState,
    dt: number,
    gravity: Vec3 = GRAVITY,
    rho: number = RHO_SEA_LEVEL,
    agl: number = Number.POSITIVE_INFINITY,
    auxiliary?: AuxiliaryControls,
    terrainHeight?: (x: number, y: number) => number,
  ): AeroDiag {
    if (!(dt > 0.0) || !Number.isFinite(dt)) {
      throw new Error("dt must be finite and positive");
    }

    const tables = this.tables;
    const [forward, left, up] = this.bodyAxes;
    const rates: [number, number, number] = [this.rateP, this.rateQ, this.rateR];
    const aeroServos = auxiliary === undefined ? servos
      : { positions: servos.positions, flapRad: auxiliary.flapRad };
    const aero = evaluateAero(
      this.velocity, forward, left, up, aeroServos, tables, rho, agl,
      rates, this.gusts, this.position, this.simulationTime, true,
      this.engineOn,
    );
    this.lastDiag = aero.diag;

    const rudderCommand = servos.positions[2] ?? 0.0;
    const noseSteerRad = Math.max(-NOSE_WHEEL_STEER_MAX_RAD,
      Math.min(NOSE_WHEEL_STEER_MAX_RAD, rudderCommand));
    const gear = this.gearContact.evaluate(
      this.position, this.velocity, forward, left, up, rates, agl,
      auxiliary?.brakeLeft ?? 0.0, auxiliary?.brakeRight ?? 0.0,
      noseSteerRad, terrainHeight,
    );
    this.lastGearDiag = gear.wheels;
    const pointForces = [...aero.pointForces, ...gear.pointForces];

    // Physics integrators operate in body coordinates. The full inertia tensor
    // (including products of inertia) is used by both available integration
    // paths. Gravity acts through CG and therefore has no lever-arm moment.
    const velocityBody = new Vec3(
      this.velocity.dot(forward),
      this.velocity.dot(left),
      this.velocity.dot(up),
    );
    const gravityBody = new Vec3(
      gravity.dot(forward),
      gravity.dot(left),
      gravity.dot(up),
    );
    const integrated = integratePhysicsModel(
      this.physicsModel,
      {
        mass: tables.mass,
        inertia: [tables.inertiaX, tables.inertiaY, tables.inertiaZ],
        inertiaProducts: tables.inertiaProducts,
        velocity: velocityBody,
        angularMomentum: this.angularMomentum,
        rateP: this.rateP,
        rateQ: this.rateQ,
        rateR: this.rateR,
      },
      pointForces,
      gravityBody,
      dt,
      this.distributedPointsConfig,
    );

    // Re-express the just-integrated body-axis velocity in the inertial frame.
    // The attitude must advance FIRST and the conversion must use the NEW
    // axes: the Euler equation already removed the frame-rotation term
    // (dv/dt = F/m − ω×v), and cancelling it requires rotating the basis by
    // the same ω·dt. Converting with the start-of-step axes leaves a spurious
    // −ω×v·dt in the world velocity, which drags the flight path opposite to
    // every body rotation (nose up ⇒ flight path forced down) and inflates
    // alpha by ~2x the accumulated rotation.
    this.angularMomentum = integrated.angularMomentum;
    this.rateP = integrated.rateP;
    this.rateQ = integrated.rateQ;
    this.rateR = integrated.rateR;
    this.attitude = this.attitude.integrateBodyRates(
      this.rateP, this.rateQ, this.rateR, dt,
    );
    const [forwardNew, leftNew, upNew] = this.bodyAxes;
    this.velocity = forwardNew.scale(integrated.velocity.x)
      .add(leftNew.scale(integrated.velocity.y))
      .add(upNew.scale(integrated.velocity.z));
    this.position = this.position.add(this.velocity.scale(dt));
    this.simulationTime += dt;
    return aero.diag;
  }
}
