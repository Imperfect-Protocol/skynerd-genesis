import { Vec3 } from "../core/vec.js";

export type PhysicsModelId = "rigid-sum" | "distributed-points";

export interface PointForce {
  readonly name: string;
  readonly positionBody: Vec3;
  readonly forceBody: Vec3;
}

export interface AircraftMomentumState {
  readonly mass: number;
  readonly inertia: readonly [number, number, number];
  readonly velocity: Vec3;
  readonly angularMomentum: Vec3;
  readonly rateP: number;
  readonly rateQ: number;
  readonly rateR: number;
}

export interface IntegratedMomentum {
  readonly velocity: Vec3;
  readonly angularMomentum: Vec3;
  readonly rateP: number;
  readonly rateQ: number;
  readonly rateR: number;
}

export interface PointMassConfig {
  readonly name: string;
  readonly massFraction: number;
}

export interface DistributedPointsConfig {
  /** Per-point mass fraction coefficients (testable). */
  readonly pointMassFractions: readonly PointMassConfig[];
  /** Fallback fraction for points not listed. */
  readonly defaultPointMassFraction: number;
}

export const DEFAULT_DISTRIBUTED_POINTS_CONFIG: DistributedPointsConfig = {
  // Coefficients chosen as a starting point; tune by flight feel.
  // Sum is normalized over present points.
  defaultPointMassFraction: 0.02,
  pointMassFractions: [
    { name: "cg", massFraction: 0.30 },
    { name: "left_wing", massFraction: 0.14 },
    { name: "right_wing", massFraction: 0.14 },
    { name: "left_aileron", massFraction: 0.02 },
    { name: "right_aileron", massFraction: 0.02 },
    { name: "stabilizer", massFraction: 0.07 },
    { name: "elevator", massFraction: 0.04 },
    { name: "vertical_stabilizer", massFraction: 0.05 },
    { name: "thrust", massFraction: 0.12 },
  ],
};

interface PointBuffer {
  readonly name: string;
  readonly positionBody: Vec3;
  readonly mass: number;
  linearMomentum: Vec3;
}

function massFractionFor(name: string, config: DistributedPointsConfig): number {
  const found = config.pointMassFractions.find((p) => p.name === name);
  return found?.massFraction ?? config.defaultPointMassFraction;
}

function computeLinearProperties(
  point: PointForce,
  pointMass: number,
  velocity: Vec3,
  omega: Vec3,
): Vec3 {
  // DISTRIBUTE: aircraft linear + angular momentum -> point linear momentum buffer.
  // v_point = v_cg + omega x r
  const pointVelocity = velocity.add(omega.cross(point.positionBody));
  return pointVelocity.scale(pointMass);
}

function extractAngularAndLinearMomentum(
  buffer: PointBuffer,
): { angularMomentum: Vec3; linearMomentum: Vec3 } {
  // COLLAPSE: point linear momentum -> aircraft linear + angular momentum.
  return {
    linearMomentum: buffer.linearMomentum,
    angularMomentum: buffer.positionBody.cross(buffer.linearMomentum),
  };
}

export function integrateRigidSum(
  state: AircraftMomentumState,
  pointForces: readonly PointForce[],
  gravityBody: Vec3,
  dt: number,
): IntegratedMomentum {
  const [ix, iy, iz] = state.inertia;
  let force = gravityBody.scale(state.mass);
  let moment = Vec3.zero();
  for (const point of pointForces) {
    force = force.add(point.forceBody);
    moment = moment.add(point.positionBody.cross(point.forceBody));
  }

  const linearMomentum = state.velocity.scale(state.mass).add(force.scale(dt));
  const velocity = linearMomentum.scale(1.0 / state.mass);

  const omega = new Vec3(state.rateP, state.rateQ, state.rateR);
  const inertiaMomentum = new Vec3(omega.x * ix, omega.y * iy, omega.z * iz);
  const angularMomentum = inertiaMomentum.add(moment.scale(dt))
    .sub(omega.cross(inertiaMomentum).scale(dt));
  const rateP = angularMomentum.x / ix;
  const rateQ = angularMomentum.y / iy;
  const rateR = angularMomentum.z / iz;
  return { velocity, angularMomentum, rateP, rateQ, rateR };
}

export function integrateDistributedPoints(
  state: AircraftMomentumState,
  pointForces: readonly PointForce[],
  gravityBody: Vec3,
  dt: number,
  config: DistributedPointsConfig = DEFAULT_DISTRIBUTED_POINTS_CONFIG,
): IntegratedMomentum {
  const [ix, iy, iz] = state.inertia;
  const omega = new Vec3(state.rateP, state.rateQ, state.rateR);
  const velocity = state.velocity;

  // Ensure CG point exists (aircraft as a whole / mass carrier).
  const points: PointForce[] = [...pointForces];
  if (!points.some((p) => p.name === "cg")) {
    points.push({ name: "cg", positionBody: Vec3.zero(), forceBody: Vec3.zero() });
  }

  // Normalize coefficients over present points.
  let fractionSum = 0.0;
  for (const point of points) {
    fractionSum += Math.max(0, massFractionFor(point.name, config));
  }
  if (fractionSum <= 1e-9) fractionSum = 1.0;

  // 1. DISTRIBUTE: aircraft momentum -> per-point linear momentum buffers.
  const buffers: PointBuffer[] = points.map((point) => {
    const fraction = Math.max(0, massFractionFor(point.name, config)) / fractionSum;
    const pointMass = state.mass * fraction;
    return {
      name: point.name,
      positionBody: point.positionBody,
      mass: pointMass,
      linearMomentum: computeLinearProperties(point, pointMass, velocity, omega),
    };
  });

  // 2. INTEGRATE: apply linear forces to each point buffer (impulses only).
  for (let i = 0; i < buffers.length; i++) {
    const point = points[i]!;
    const buffer = buffers[i]!;
    // All linear forces acting on this point.
    let force = point.forceBody;
    // Gravity acts on mass; distribute by point mass.
    force = force.add(gravityBody.scale(buffer.mass));
    buffer.linearMomentum = buffer.linearMomentum.add(force.scale(dt));
  }

  // 3. COLLAPSE: sum point linear momenta -> aircraft linear + angular momentum.
  let totalLinearMomentum = Vec3.zero();
  let totalAngularMomentum = Vec3.zero();
  for (const buffer of buffers) {
    const extracted = extractAngularAndLinearMomentum(buffer);
    totalLinearMomentum = totalLinearMomentum.add(extracted.linearMomentum);
    totalAngularMomentum = totalAngularMomentum.add(extracted.angularMomentum);
  }

  const nextVelocity = totalLinearMomentum.scale(1.0 / state.mass);
  const angularMomentum = totalAngularMomentum;
  const rateP = angularMomentum.x / ix;
  const rateQ = angularMomentum.y / iy;
  const rateR = angularMomentum.z / iz;
  return { velocity: nextVelocity, angularMomentum, rateP, rateQ, rateR };
}

export function integratePhysicsModel(
  model: PhysicsModelId,
  state: AircraftMomentumState,
  pointForces: readonly PointForce[],
  gravityBody: Vec3,
  dt: number,
  config: DistributedPointsConfig = DEFAULT_DISTRIBUTED_POINTS_CONFIG,
): IntegratedMomentum {
  if (model === "distributed-points") {
    return integrateDistributedPoints(state, pointForces, gravityBody, dt, config);
  }
  return integrateRigidSum(state, pointForces, gravityBody, dt);
}
