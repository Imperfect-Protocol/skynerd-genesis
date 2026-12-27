/**
 * C172 tricycle-gear contact model.
 *
 * Contact is force-based: each wheel has a spring/damper normal reaction and
 * anisotropic tyre forces. Forces are returned at their actual contact-patch
 * lever arms in body coordinates and are integrated with the aerodynamic
 * point forces by RigidBody.step(). There is no airborne glue, deck-pitch gate,
 * velocity reset, position snap, or direct angular-rate correction.
 *
 * Geometry conventions: body FLU (X forward, Y left, Z up); world Z is up.
 * The datum-height convention preserves the existing simulator convention
 * that the body origin is 5 ft above a level runway at the nominal static pose.
 *
 * IMPORTANT: wheelbase and main-wheel track defaults use published C172S
 * dimensions. The CG's position between nose and main gear, tyre rolling radii,
 * and suspension compliance remain explicit simulation assumptions/configuration
 * because the POH dimensional drawing does not provide those hardpoint stations.
 */
import { Vec3 } from "../core/vec.js";
import type { PointForce } from "./physics-model.js";

const FT = 0.3048;
const IN = 0.0254;
const G = 9.80665;
const WORLD_UP = new Vec3(0, 0, 1);

export const GEAR_DATUM_HEIGHT_M = 5.0 * FT;

/** C172S POH ground control: rudder-pedal bungee steering is ~10 deg each
 *  side of centre; differential braking can increase the castored angle up
 *  to 30 deg (the tow limit). The pedal-only bound is modelled here; the
 *  resulting yaw comes from tyre/contact-patch friction while rolling. */
export const NOSE_WHEEL_STEER_MAX_RAD = 10.0 * Math.PI / 180.0;
export const NOSE_WHEEL_STEER_WITH_BRAKE_MAX_RAD = 30.0 * Math.PI / 180.0;

export interface GearWheelConfig {
  readonly name: "gear_nose" | "gear_main_left" | "gear_main_right";
  /** Wheel-centre hardpoint relative to CG, in body FLU axes. */
  readonly positionBody: Vec3;
  readonly radius: number;
  /** Static spring deflection at the reference level-ground loading pose. */
  readonly staticCompression: number;
  /** Vertical spring stiffness, N/m. */
  readonly springRate: number;
  /** Suspension damping, N s/m. */
  readonly damping: number;
  /** Share of aircraft weight supported by this wheel in the reference pose. */
  readonly staticLoadFraction: number;
}

export interface GearContactConfig {
  readonly mass: number;
  /** Published C172S wheelbase (65 in); configurable for another 172 variant. */
  readonly wheelbase: number;
  /** Main-wheel track (8 ft 4.5 in for the cited C172S dimensional drawing). */
  readonly mainTrack: number;
  /** Fraction of static weight carried by nose wheel in the reference pose. */
  readonly noseLoadFraction: number;
  /** Optional direct CG-relative wheel stations; override inferred defaults. */
  readonly noseX?: number;
  readonly mainX?: number;
  readonly datumHeight: number;
  readonly mainRadius: number;
  readonly noseRadius: number;
  readonly mainStaticCompression: number;
  readonly noseStaticCompression: number;
  readonly dampingRatio: number;
  readonly rollingResistance: number;
  readonly lateralFrictionCoefficient: number;
  /** Main-wheel tyre/runway braking friction coefficient. Defaults to the
   *  lateral coefficient when omitted from a custom config. */
  readonly brakingFrictionCoefficient?: number;
  readonly lateralCorneringStiffness: number;
}

/**
 * Default C172S geometry. Published dimensions: 65 in wheelbase and 8 ft
 * 4.5 in main track. `noseLoadFraction` is an explicit 25% nominal loading
 * assumption used only to locate the CG between the contact lines; it must be
 * adjusted for the simulator's chosen loading/CG. Tyre radii and 35 mm static
 * spring deflections are approximate model parameters, not certified values.
 */
export const DEFAULT_GEAR_CONTACT_CONFIG: GearContactConfig = {
  mass: 1157.0,
  wheelbase: 65.0 * IN,
  mainTrack: (8.0 * 12.0 + 4.5) * IN,
  noseLoadFraction: 0.25,
  datumHeight: GEAR_DATUM_HEIGHT_M,
  mainRadius: 0.235,
  noseRadius: 0.205,
  mainStaticCompression: 0.035,
  noseStaticCompression: 0.035,
  dampingRatio: 0.80,
  rollingResistance: 0.020,
  lateralFrictionCoefficient: 0.70,
  brakingFrictionCoefficient: 0.70,
  lateralCorneringStiffness: 8000.0,
};

export interface WheelContactDiag {
  readonly name: string;
  /** Reference static compression of this wheel's spring. */
  readonly staticCompression: number;
  readonly compression: number;
  readonly normalForce: number;
  /** Total longitudinal tyre force along ground-forward (N, negative opposes roll). */
  readonly longitudinalForce: number;
  readonly lateralForce: number;
  readonly pointVelocityWorld: Vec3;
  /** Commanded toe-brake pressure at this wheel, 0..1 (0 on the nose wheel). */
  readonly brakeDemand: number;
  /** Actual longitudinal braking force contributed after grip limiting (N). */
  readonly brakeForce: number;
  /** Rolling-resistance part of longitudinalForce (N). */
  readonly rollingResistanceForce: number;
  /** Lateral tyre friction limit this step, N. */
  readonly lateralFrictionLimit: number;
  /** Longitudinal tyre braking friction limit this step, N. */
  readonly brakingFrictionLimit: number;
  /** Combined tyre friction demand / limit (1 = at the friction limit). */
  readonly frictionUtilization: number;
}

export interface GearContactResult {
  readonly pointForces: readonly PointForce[];
  readonly wheels: readonly WheelContactDiag[];
}

function safeNormalize(v: Vec3, fallback: Vec3): Vec3 {
  const length = v.length();
  return length > 1e-9 ? v.scale(1.0 / length) : fallback;
}

function makeWheel(
  config: GearContactConfig,
  name: GearWheelConfig["name"],
  x: number,
  y: number,
  radius: number,
  staticCompression: number,
  loadFraction: number,
): GearWheelConfig {
  const wheelLoad = config.mass * G * loadFraction;
  const springRate = wheelLoad / staticCompression;
  const effectiveMass = config.mass * loadFraction;
  const damping = 2.0 * config.dampingRatio * Math.sqrt(springRate * effectiveMass);
  // At the nominal datum height, the tyre is compressed by staticCompression.
  const z = -config.datumHeight + radius - staticCompression;
  return {
    name,
    positionBody: new Vec3(x, y, z),
    radius,
    staticCompression,
    springRate,
    damping,
    staticLoadFraction: loadFraction,
  };
}

export class GearContact {
  readonly config: GearContactConfig;
  readonly wheels: readonly GearWheelConfig[];

  constructor(config: GearContactConfig = DEFAULT_GEAR_CONTACT_CONFIG) {
    if (!(config.mass > 0) || !(config.mainTrack > 0) || !(config.wheelbase > 0)
        || !(config.mainRadius > 0) || !(config.noseRadius > 0)
        || !(config.mainStaticCompression > 0) || !(config.noseStaticCompression > 0)
        || !(config.dampingRatio >= 0)) {
      throw new RangeError("Gear mass, dimensions, static compressions and damping ratio are invalid.");
    }
    if (!(config.wheelbase > 0) || !(config.noseLoadFraction > 0 && config.noseLoadFraction < 1)) {
      throw new RangeError("Gear wheelbase must be positive and noseLoadFraction must be in (0, 1).");
    }
    const noseX = config.noseX ?? config.wheelbase * (1.0 - config.noseLoadFraction);
    const mainX = config.mainX ?? -config.wheelbase * config.noseLoadFraction;
    if (!(noseX > 0) || !(mainX < 0)) {
      throw new RangeError("Gear hardpoints must bracket the CG: noseX > 0 and mainX < 0.");
    }
    this.config = { ...config, noseX, mainX };

    // Solve static vertical load sharing from force and pitch-moment balance.
    const noseFraction = -mainX / (noseX - mainX);
    const mainFraction = (1.0 - noseFraction) * 0.5;
    if (!(noseFraction > 0 && noseFraction < 1)) {
      throw new RangeError("Nose/main gear geometry does not bracket the CG.");
    }
    this.wheels = [
      makeWheel(config, "gear_nose", noseX, 0,
        config.noseRadius, config.noseStaticCompression, noseFraction),
      makeWheel(config, "gear_main_left", mainX, config.mainTrack * 0.5,
        config.mainRadius, config.mainStaticCompression, mainFraction),
      makeWheel(config, "gear_main_right", mainX, -config.mainTrack * 0.5,
        config.mainRadius, config.mainStaticCompression, mainFraction),
    ];
  }

  /**
   * Evaluate wheel forces against a flat runway plane (`agl`) or a terrain
   * height field (`terrainHeight(x, y)`). When a height field is supplied,
   * each wheel samples the ground at its own contact position and builds the
   * local ground normal from the height gradient; the spring/damper normal
   * force acts along that normal and tyre friction lies in its tangent plane.
   * Returned forces are body-axis point loads ready for the momentum integrator.
   */
  evaluate(
    positionWorld: Vec3,
    velocityWorld: Vec3,
    forward: Vec3,
    left: Vec3,
    up: Vec3,
    ratesBody: readonly [number, number, number],
    agl: number,
    brakeLeft: number = 0.0,
    brakeRight: number = 0.0,
    noseSteerRad: number = 0.0,
    terrainHeight?: (x: number, y: number) => number,
    waterWeightAt?: (x: number, y: number) => number,
    bogWeightAt?: (x: number, y: number) => number,
  ): GearContactResult {
    if (terrainHeight === undefined && !Number.isFinite(agl)) {
      return { pointForces: [], wheels: [] };
    }
    const brakingMu = this.config.brakingFrictionCoefficient
      ?? this.config.lateralFrictionCoefficient;
    const clampedBrakeLeft = Number.isFinite(brakeLeft)
      ? Math.max(0.0, Math.min(1.0, brakeLeft)) : 0.0;
    const clampedBrakeRight = Number.isFinite(brakeRight)
      ? Math.max(0.0, Math.min(1.0, brakeRight)) : 0.0;
    const flatGroundZ = terrainHeight === undefined
      ? positionWorld.z - agl : 0.0;
    const omegaWorld = forward.scale(ratesBody[0])
      .add(left.scale(ratesBody[1])).add(up.scale(ratesBody[2]));
    const clampedSteer = Math.max(-NOSE_WHEEL_STEER_MAX_RAD,
      Math.min(NOSE_WHEEL_STEER_MAX_RAD,
        Number.isFinite(noseSteerRad) ? noseSteerRad : 0.0));

    const pointForces: PointForce[] = [];
    const diagnostics: WheelContactDiag[] = [];

    for (const wheel of this.wheels) {
      const hardpointWorld = forward.scale(wheel.positionBody.x)
        .add(left.scale(wheel.positionBody.y))
        .add(up.scale(wheel.positionBody.z));
      const wheelCenterWorld = positionWorld.add(hardpointWorld);
      let groundNormal = WORLD_UP;
      let groundHeight = flatGroundZ;
      if (terrainHeight !== undefined) {
        const x = wheelCenterWorld.x;
        const y = wheelCenterWorld.y;
        if (waterWeightAt !== undefined && waterWeightAt(x, y) > 0.5) {
          continue;                     // water: buoyancy/drag, no wheel ground
        }
        if (bogWeightAt !== undefined && bogWeightAt(x, y) > 0.5) {
          continue;                     // bog swallows the wheels
        }
        groundHeight = terrainHeight(x, y);
        const eps = 0.25;
        const dhdx = (terrainHeight(x + eps, y)
          - terrainHeight(x - eps, y)) / (2.0 * eps);
        const dhdy = (terrainHeight(x, y + eps)
          - terrainHeight(x, y - eps)) / (2.0 * eps);
        groundNormal = new Vec3(-dhdx, -dhdy, 1.0).normalized();
      }
      const heightAlongNormal = terrainHeight === undefined
        ? wheelCenterWorld.z - groundHeight
        : wheelCenterWorld.sub(new Vec3(wheelCenterWorld.x,
            wheelCenterWorld.y, groundHeight)).dot(groundNormal);
      const compression = Math.max(0.0, wheel.radius - heightAlongNormal);
      if (compression <= 0.0) continue;

      // The physical force acts at the tyre/ground contact patch, not at CG.
      const contactOffsetWorld = hardpointWorld.sub(
        groundNormal.scale(wheel.radius));
      const pointVelocityWorld = velocityWorld.add(
        omegaWorld.cross(contactOffsetWorld));
      const normalVelocity = pointVelocityWorld.dot(groundNormal);
      const normalForce = Math.max(0.0,
        wheel.springRate * compression - wheel.damping * normalVelocity);
      if (normalForce <= 0.0) continue;

      const groundForward = safeNormalize(
        forward.sub(groundNormal.scale(forward.dot(groundNormal))),
        new Vec3(1, 0, 0),
      );
      const groundLeft = safeNormalize(
        groundNormal.cross(groundForward), new Vec3(0, 1, 0));
      const steer = wheel.name === "gear_nose" ? clampedSteer : 0.0;
      const wheelForward = groundForward.scale(Math.cos(steer))
        .sub(groundLeft.scale(Math.sin(steer)));
      const wheelLeft = groundNormal.cross(wheelForward);
      const longitudinalSpeed = pointVelocityWorld.dot(wheelForward);
      const lateralSpeed = pointVelocityWorld.dot(wheelLeft);
      const rollingForce = -this.config.rollingResistance * normalForce
        * Math.tanh(longitudinalSpeed / 0.35);
      const lateralFrictionLimit = this.config.lateralFrictionCoefficient
        * normalForce;
      const brakingFrictionLimit = brakingMu * normalForce;
      let lateralForce = -Math.sign(lateralSpeed) * Math.min(
        this.config.lateralCorneringStiffness * Math.abs(lateralSpeed),
        lateralFrictionLimit,
      );
      let longitudinalForce = rollingForce;
      let brakeForce = 0.0;
      const brakeDemand = wheel.name === "gear_main_left"
        ? clampedBrakeLeft
        : wheel.name === "gear_main_right" ? clampedBrakeRight : 0.0;
      if (brakeDemand > 0.0 && brakingFrictionLimit > 0.0) {
        const desiredBrake = -brakeDemand * brakingFrictionLimit
          * Math.tanh(longitudinalSpeed / 0.35);
        let combinedLongitudinal = rollingForce + desiredBrake;
        let combinedLateral = lateralForce;
        const longRatio = combinedLongitudinal / brakingFrictionLimit;
        const latRatio = lateralFrictionLimit > 0.0
          ? combinedLateral / lateralFrictionLimit : 0.0;
        const utilization = Math.hypot(longRatio, latRatio);
        if (utilization > 1.0) {
          combinedLongitudinal /= utilization;
          combinedLateral /= utilization;
        }
        longitudinalForce = combinedLongitudinal;
        lateralForce = combinedLateral;
        brakeForce = combinedLongitudinal - rollingForce;
      }
      const frictionUtilization = Math.hypot(
        brakingFrictionLimit > 0.0
          ? longitudinalForce / brakingFrictionLimit : 0.0,
        lateralFrictionLimit > 0.0
          ? lateralForce / lateralFrictionLimit : 0.0,
      );
      const forceWorld = groundNormal.scale(normalForce)
        .add(wheelForward.scale(longitudinalForce))
        .add(wheelLeft.scale(lateralForce));

      // Convert contact-patch lever arm and force into the same body frame used
      // by aerodynamic point forces and the rigid-body momentum integrator.
      const positionBody = new Vec3(
        contactOffsetWorld.dot(forward),
        contactOffsetWorld.dot(left),
        contactOffsetWorld.dot(up),
      );
      const forceBody = new Vec3(
        forceWorld.dot(forward),
        forceWorld.dot(left),
        forceWorld.dot(up),
      );
      pointForces.push({ name: wheel.name, positionBody, forceBody });
      diagnostics.push({
        name: wheel.name,
        staticCompression: wheel.staticCompression,
        compression,
        normalForce,
        longitudinalForce,
        lateralForce,
        pointVelocityWorld,
        brakeDemand,
        brakeForce,
        rollingResistanceForce: rollingForce,
        lateralFrictionLimit,
        brakingFrictionLimit,
        frictionUtilization,
      });
    }

    return { pointForces, wheels: diagnostics };
  }
}
