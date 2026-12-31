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
import {
  GustField, STILL_AIR, WIND_REFERENCE_HEIGHT_M, type GustSample,
} from "./gusts.js";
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
import { ContactSolver, type HullContactDiag } from "./contact.js";
import { DamageModel, type CrashCause } from "./damage.js";
import {
  WaterContact, WATER_SUNK_SUBMERGED_FRACTION,
} from "./water.js";
import {
  BogContact, BOG_SUNK_SUBMERGED_FRACTION,
} from "./bog.js";
import type { CollisionWorld } from "./collision.js";

export class RigidBody {
  position: Vec3;
  velocity: Vec3;
  attitude: Quaternion;
  rateP = 0.0;
  rateQ = 0.0;
  rateR = 0.0;
  /** Body-frame angular momentum, kg m²/s. */
  angularMomentum = Vec3.zero();
  /** Engine running state; false cuts thrust and reads 0 RPM. */
  engineOn = true;
  /** Landing/taxi headlight state; visual only, never affects physics. */
  headlightsOn = false;
  readonly tables: AeroTables;
  readonly gusts: GustField | null;
  lastDiag: AeroDiag | null = null;
  lastGearDiag: readonly WheelContactDiag[] = [];
  lastContactDiag: readonly HullContactDiag[] = [];
  /** Physics contact state: damage, water immersion and ground support. */
  readonly damageModel = new DamageModel();
  waterContact = false;
  waterImmersion = 0.0;
  waterSubmergedFraction = 0.0;
  bogContact = false;
  bogImmersion = 0.0;
  bogSubmergedFraction = 0.0;
  sunk = false;
  sunkByBog = false;
  onGround = false;
  simulationTime = 0.0;
  /** Last body height above ground, used for the wind/turbulence profile. */
  lastAgl = WIND_REFERENCE_HEIGHT_M;
  physicsModel: PhysicsModelId = "rigid-sum";
  distributedPointsConfig: DistributedPointsConfig = DEFAULT_DISTRIBUTED_POINTS_CONFIG;
  readonly gearContact: GearContact;
  private readonly contactSolver: ContactSolver;
  private readonly waterSolver = new WaterContact();
  private readonly bogSolver = new BogContact();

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
    const gearPoints = this.gearContact.wheels.map((wheel) => ({
      name: wheel.name,
      positionBody: wheel.positionBody,
      radius: wheel.radius,
      damageWeight: 1.25,
    }));
    this.contactSolver = new ContactSolver(this.tables.mass, undefined,
      gearPoints);
  }

  get damage(): number {
    return this.damageModel.damage;
  }

  get crashed(): boolean {
    return this.damageModel.crashed;
  }

  get crashCause(): CrashCause {
    return this.damageModel.cause;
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
    return this.gusts === null
      ? STILL_AIR
      : this.gusts.sample(this.simulationTime, this.lastAgl);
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
    collision: CollisionWorld | null = null,
  ): AeroDiag {
    if (!(dt > 0.0) || !Number.isFinite(dt)) {
      throw new Error("dt must be finite and positive");
    }

    const tables = this.tables;
    const [forward, left, up] = this.bodyAxes;
    const rates: [number, number, number] = [this.rateP, this.rateQ, this.rateR];
    this.lastAgl = Number.isFinite(agl)
      ? Math.max(0.0, agl) : WIND_REFERENCE_HEIGHT_M;
    const aeroServos = auxiliary === undefined ? servos
      : { positions: servos.positions, flapRad: auxiliary.flapRad };
    const water = collision === null
      ? { pointForces: [], inWater: false, immersion: 0.0,
          submergedDepth: 0.0, submergedFraction: 0.0, buoyancyForce: 0.0 }
      : this.waterSolver.evaluate(
        this.position, this.velocity, forward, left, up, rates,
        tables.mass, this.contactSolver.hullPoints,
        (x, y) => collision.waterWeightAt(x, y),
        (x, y) => collision.waterDepthAt(x, y));
    const bogWeightAt = collision === null ? undefined : collision.bogWeightAt;
    const bog = collision === null || bogWeightAt === undefined
      ? { pointForces: [], inBog: false, immersion: 0.0,
          submergedDepth: 0.0, submergedFraction: 0.0, buoyancyForce: 0.0 }
      : this.bogSolver.evaluate(
        this.position, this.velocity, forward, left, up, rates,
        this.contactSolver.hullPoints,
        (x, y) => bogWeightAt.call(collision, x, y),
        terrainHeight ?? ((x, y) => collision.heightAt(x, y)));
    const aero = evaluateAero(
      this.velocity, forward, left, up, aeroServos, tables, rho, agl,
      rates, this.gusts, this.position, this.simulationTime, true,
      this.engineOn && !water.inWater && !bog.inBog,
    );
    this.lastDiag = aero.diag;

    const rudderCommand = servos.positions[2] ?? 0.0;
    const noseSteerRad = Math.max(-NOSE_WHEEL_STEER_MAX_RAD,
      Math.min(NOSE_WHEEL_STEER_MAX_RAD, rudderCommand));
    const gear = this.gearContact.evaluate(
      this.position, this.velocity, forward, left, up, rates, agl,
      auxiliary?.brakeLeft ?? 0.0, auxiliary?.brakeRight ?? 0.0,
      noseSteerRad, terrainHeight,
      collision === null ? undefined
        : (x, y) => collision.waterWeightAt(x, y),
      collision === null ? undefined
        : (x, y) => collision.bogWeightAt?.(x, y) ?? 0.0,
    );
    this.lastGearDiag = gear.wheels;
    const hull = this.contactSolver.evaluate(
      this.position, this.velocity, forward, left, up, rates,
      collision, terrainHeight, this.damageModel, gear.wheels);
    this.lastContactDiag = hull.contacts;
    const pointForces = [
      ...aero.pointForces, ...gear.pointForces,
      ...hull.pointForces, ...water.pointForces, ...bog.pointForces,
    ];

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
    this.waterImmersion = water.immersion;
    this.waterSubmergedFraction = water.submergedFraction;
    this.waterContact = water.inWater || water.immersion > 0.0;
    // Sunk follows actual hull submergence (fraction of displaced hull
    // volume underwater), not a timer or a fixed height threshold. The
    // C172 hull-point displacement cannot support MTOW, so once the hull
    // is substantially submerged the airframe settles under its own weight.
    if (this.waterContact
        && water.submergedFraction >= WATER_SUNK_SUBMERGED_FRACTION) {
      this.sunk = true;
    }
    this.bogImmersion = bog.immersion;
    this.bogSubmergedFraction = bog.submergedFraction;
    this.bogContact = bog.inBog || bog.immersion > 0.0;
    // A bog swallows the airframe: once enough of the hull has sunk into
    // the mud it is marked sunk (and the mission ends as SUNK).
    if (this.bogContact
        && bog.submergedFraction >= BOG_SUNK_SUBMERGED_FRACTION) {
      this.sunk = true;
      this.sunkByBog = true;
    }
    this.onGround = gear.wheels.length > 0 || hull.terrainContact;
    return aero.diag;
  }
}
