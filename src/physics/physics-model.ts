import { Vec3 } from "../core/vec.js";

export type PhysicsModelId = "rigid-sum" | "distributed-points";

export interface PointForce {
  readonly name: string;
  /** Lever arm from the aircraft CG, in body axes (metres). */
  readonly positionBody: Vec3;
  /** Applied force at this station, in body axes (newtons). */
  readonly forceBody: Vec3;
}

export interface AircraftMomentumState {
  readonly mass: number;
  /** Diagonal inertia entries [Ixx, Iyy, Izz], kg m². */
  readonly inertia: readonly [number, number, number];
  /**
   * Signed off-diagonal entries of the inertia tensor [Ixy, Ixz, Iyz], kg m².
   * These are matrix entries, not unsigned geometric products.
   */
  readonly inertiaProducts?: readonly [number, number, number];
  /** Body-axis CG velocity, m/s. */
  readonly velocity: Vec3;
  /** Cached body-axis angular momentum, kg m²/s. */
  readonly angularMomentum: Vec3;
  /** Body angular rates [p,q,r], rad/s. These are authoritative on input. */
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
  /**
   * Positive numerical partition weight for momentum distribution.
   * This is NOT a claim about the physical mass located at the aerodynamic
   * force point. The full aircraft inertia tensor remains authoritative.
   */
  readonly massFraction: number;
}

export interface DistributedPointsConfig {
  readonly pointMassFractions: readonly PointMassConfig[];
  readonly defaultPointMassFraction: number;
}

/**
 * The weights define a numerical quadrature for distributing momentum over
 * the force stations. They are normalized at runtime and must not be tuned as
 * an artificial stability/damping control.
 */
export const DEFAULT_DISTRIBUTED_POINTS_CONFIG: DistributedPointsConfig = {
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

type Matrix3 = readonly [
  readonly [number, number, number],
  readonly [number, number, number],
  readonly [number, number, number],
];

interface PointBuffer {
  readonly name: string;
  readonly positionBody: Vec3;
  readonly weight: number;
  readonly mass: number;
  linearMomentum: Vec3;
}

function matrixFromState(state: AircraftMomentumState): Matrix3 {
  const [ix, iy, iz] = state.inertia;
  const [ixy, ixz, iyz] = state.inertiaProducts ?? [0.0, 0.0, 0.0];
  return [
    [ix, ixy, ixz],
    [ixy, iy, iyz],
    [ixz, iyz, iz],
  ];
}

function multiplyMatrix(matrix: Matrix3, value: Vec3): Vec3 {
  return new Vec3(
    matrix[0][0] * value.x + matrix[0][1] * value.y + matrix[0][2] * value.z,
    matrix[1][0] * value.x + matrix[1][1] * value.y + matrix[1][2] * value.z,
    matrix[2][0] * value.x + matrix[2][1] * value.y + matrix[2][2] * value.z,
  );
}

function solveMatrix(matrix: Matrix3, rhs: Vec3, description: string): Vec3 {
  const a = matrix[0][0], b = matrix[0][1], c = matrix[0][2];
  const d = matrix[1][0], e = matrix[1][1], f = matrix[1][2];
  const g = matrix[2][0], h = matrix[2][1], i = matrix[2][2];
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    throw new RangeError(`${description} is singular; check inertia or integration-point geometry.`);
  }
  const inv00 = (e * i - f * h) / det;
  const inv01 = (c * h - b * i) / det;
  const inv02 = (b * f - c * e) / det;
  const inv10 = (f * g - d * i) / det;
  const inv11 = (a * i - c * g) / det;
  const inv12 = (c * d - a * f) / det;
  const inv20 = (d * h - e * g) / det;
  const inv21 = (b * g - a * h) / det;
  const inv22 = (a * e - b * d) / det;
  return new Vec3(
    inv00 * rhs.x + inv01 * rhs.y + inv02 * rhs.z,
    inv10 * rhs.x + inv11 * rhs.y + inv12 * rhs.z,
    inv20 * rhs.x + inv21 * rhs.y + inv22 * rhs.z,
  );
}

function currentAngularMomentum(state: AircraftMomentumState, inertia: Matrix3): Vec3 {
  // The rate components are the integrator's authoritative current state.
  const omega = new Vec3(state.rateP, state.rateQ, state.rateR);
  return multiplyMatrix(inertia, omega);
}

function validateStep(state: AircraftMomentumState, dt: number): void {
  if (!(state.mass > 0.0) || !Number.isFinite(state.mass)) {
    throw new RangeError("Aircraft mass must be finite and positive.");
  }
  if (!(dt >= 0.0) || !Number.isFinite(dt)) {
    throw new RangeError("Integration timestep must be finite and non-negative.");
  }
}

function finishStep(
  state: AircraftMomentumState,
  inertia: Matrix3,
  linearMomentum: Vec3,
  angularMomentum: Vec3,
): IntegratedMomentum {
  const velocity = linearMomentum.scale(1.0 / state.mass);
  const omega = solveMatrix(inertia, angularMomentum, "Aircraft inertia tensor");
  return {
    velocity,
    angularMomentum,
    rateP: omega.x,
    rateQ: omega.y,
    rateR: omega.z,
  };
}

function integrateWrench(
  state: AircraftMomentumState,
  forceBody: Vec3,
  momentBody: Vec3,
  gravityBody: Vec3,
  dt: number,
): IntegratedMomentum {
  const inertia = matrixFromState(state);
  const omega = new Vec3(state.rateP, state.rateQ, state.rateR);
  const momentum = state.velocity.scale(state.mass);
  const angularMomentum = currentAngularMomentum(state, inertia);

  // Newton-Euler equations in body-axis components:
  // Pdot_body = F_body - omega x P_body
  // Hdot_body = M_body - omega x H_body
  // Gravity acts through the CG, so it contributes no moment about the CG.
  const totalForce = forceBody.add(gravityBody.scale(state.mass));
  const nextP = momentum.add(
    totalForce.sub(omega.cross(momentum)).scale(dt),
  );
  const nextH = angularMomentum.add(
    momentBody.sub(omega.cross(angularMomentum)).scale(dt),
  );
  return finishStep(state, inertia, nextP, nextH);
}

/** Conventional wrench summation, retained as a reference/invariant model. */
export function integrateRigidSum(
  state: AircraftMomentumState,
  pointForces: readonly PointForce[],
  gravityBody: Vec3,
  dt: number,
): IntegratedMomentum {
  validateStep(state, dt);
  let force = Vec3.zero();
  let moment = Vec3.zero();
  for (const point of pointForces) {
    force = force.add(point.forceBody);
    moment = moment.add(point.positionBody.cross(point.forceBody));
  }
  return integrateWrench(state, force, moment, gravityBody, dt);
}

function weightFor(name: string, config: DistributedPointsConfig): number {
  const found = config.pointMassFractions.find((entry) => entry.name === name);
  const weight = found?.massFraction ?? config.defaultPointMassFraction;
  return Number.isFinite(weight) && weight > 0.0 ? weight : 0.0;
}

function makeBuffers(
  state: AircraftMomentumState,
  pointForces: readonly PointForce[],
  config: DistributedPointsConfig,
  linearMomentum: Vec3,
  angularMomentum: Vec3,
): PointBuffer[] {
  const points: PointForce[] = [...pointForces];
  if (!points.some((point) => point.name === "cg")) {
    points.push({ name: "cg", positionBody: Vec3.zero(), forceBody: Vec3.zero() });
  }
  if (points.length < 4) {
    throw new RangeError("Distributed momentum integration requires at least four non-collinear points.");
  }

  let sum = 0.0;
  const rawWeights = points.map((point) => {
    const value = weightFor(point.name, config);
    sum += value;
    return value;
  });
  if (sum <= 1e-12) {
    rawWeights.fill(1.0 / points.length);
    sum = 1.0;
  }
  const weights = rawWeights.map((value) => value / sum);

  // Weighted point centroid and its quadrature inertia.  This tensor is only
  // used to distribute P/H over the numerical nodes; it does NOT replace the
  // aircraft's measured inertia tensor.
  let centroid = Vec3.zero();
  for (let i = 0; i < points.length; i++) {
    centroid = centroid.add(points[i]!.positionBody.scale(weights[i]!));
  }

  let jxx = 0.0, jyy = 0.0, jzz = 0.0;
  let jxy = 0.0, jxz = 0.0, jyz = 0.0;
  const relativePositions = points.map((point) => point.positionBody.sub(centroid));
  for (let i = 0; i < points.length; i++) {
    const mass = state.mass * weights[i]!;
    const position = relativePositions[i]!;
    const x = position.x, y = position.y, z = position.z;
    jxx += mass * (y * y + z * z);
    jyy += mass * (x * x + z * z);
    jzz += mass * (x * x + y * y);
    jxy -= mass * x * y;
    jxz -= mass * x * z;
    jyz -= mass * y * z;
  }
  const quadratureInertia: Matrix3 = [
    [jxx, jxy, jxz],
    [jxy, jyy, jyz],
    [jxz, jyz, jzz],
  ];

  // The translational allocation contributes centroid x P to angular
  // momentum.  Allocate the remainder as a rotational momentum field so that
  // summing nodes recovers the exact aircraft P and H, independent of weights.
  const residualAngularMomentum = angularMomentum.sub(centroid.cross(linearMomentum));
  const quadratureRate = solveMatrix(
    quadratureInertia,
    residualAngularMomentum,
    "Distributed-point quadrature inertia",
  );

  return points.map((point, index) => {
    const weight = weights[index]!;
    const mass = state.mass * weight;
    const relative = relativePositions[index]!;
    const translational = linearMomentum.scale(weight);
    const rotational = quadratureRate.cross(relative).scale(mass);
    return {
      name: point.name,
      positionBody: point.positionBody,
      weight,
      mass,
      linearMomentum: translational.add(rotational),
    };
  });
}

function compactBuffers(buffers: readonly PointBuffer[]): {
  linearMomentum: Vec3;
  angularMomentum: Vec3;
} {
  let linearMomentum = Vec3.zero();
  let angularMomentum = Vec3.zero();
  for (const buffer of buffers) {
    linearMomentum = linearMomentum.add(buffer.linearMomentum);
    angularMomentum = angularMomentum.add(
      buffer.positionBody.cross(buffer.linearMomentum),
    );
  }
  return { linearMomentum, angularMomentum };
}

/**
 * Seven-surface-point integration path:
 * 1. distribute the aircraft's current P and H over the force stations;
 * 2. apply each station's local force impulse to its point momentum;
 * 3. compact point momenta to total P and H using the actual lever arms;
 * 4. apply body-frame transport and solve the full aircraft inertia tensor.
 *
 * `massFraction` values are numerical partition weights only. The physical
 * inertia comes exclusively from `state.inertia` and `state.inertiaProducts`.
 */
export function integrateDistributedPoints(
  state: AircraftMomentumState,
  pointForces: readonly PointForce[],
  gravityBody: Vec3,
  dt: number,
  config: DistributedPointsConfig = DEFAULT_DISTRIBUTED_POINTS_CONFIG,
): IntegratedMomentum {
  validateStep(state, dt);
  const inertia = matrixFromState(state);
  const omega = new Vec3(state.rateP, state.rateQ, state.rateR);
  const currentP = state.velocity.scale(state.mass);
  const currentH = currentAngularMomentum(state, inertia);
  const integrationPoints: PointForce[] = [...pointForces];
  if (!integrationPoints.some((point) => point.name === "cg")) {
    integrationPoints.push({
      name: "cg", positionBody: Vec3.zero(), forceBody: Vec3.zero(),
    });
  }
  const buffers = makeBuffers(state, integrationPoints, config, currentP, currentH);

  // One force impulse per integration node. If the aerodynamic model has
  // multiple physical surfaces at one station, it should combine them into
  // one PointForce there (as the fin and rudder do in aero.ts).
  // Uniform gravity is applied at the CG after compaction, avoiding a
  // fictitious torque from the numerical nodes' weighted centroid.
  for (let i = 0; i < buffers.length; i++) {
    buffers[i]!.linearMomentum = buffers[i]!.linearMomentum.add(
      integrationPoints[i]!.forceBody.scale(dt),
    );
  }

  const compacted = compactBuffers(buffers);
  const gravityImpulse = gravityBody.scale(state.mass * dt);

  // Body-axis Newton-Euler transport terms. These are coordinate-frame terms,
  // not empirical damping: they make the body-component equations objective.
  const nextP = compacted.linearMomentum.add(gravityImpulse)
    .sub(omega.cross(currentP).scale(dt));
  const nextH = compacted.angularMomentum.sub(omega.cross(currentH).scale(dt));
  return finishStep(state, inertia, nextP, nextH);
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
