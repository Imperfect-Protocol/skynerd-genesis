/**
 * C172 lifting-surface aerodynamic model.
 *
 * Every aerodynamic load is derived from local air-relative velocity and the
 * orientation/aerodynamic polar of the surface. There are no bank-angle
 * thresholds or control substitutions. Ailerons/rudder are represented as
 * deflected panels; the elevator is a hinged flap on the complete tail section,
 * so its hinge deflection changes section circulation rather than rotating the
 * entire horizontal-tail chord through the hinge angle.
 *
 * Body axes: right-handed FLU (X forward, Y left, Z up).
 */
import { Vec3 } from "../core/vec.js";
import { GustField, STILL_AIR, type GustSurface } from "./gusts.js";
import type { PointForce } from "./physics-model.js";
import { engineThrottleFromInput } from "./surfaces.js";

export const RHO_SEA_LEVEL = 1.225;
export const GRAVITY = new Vec3(0.0, 0.0, -9.81);
type Vec3Tuple = readonly [number, number, number];

function vec(v: Vec3Tuple): Vec3 { return new Vec3(v[0], v[1], v[2]); }
function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
function rotateAroundAxis(v: Vec3, axis: Vec3, angle: number): Vec3 {
  const c = Math.cos(angle), s = Math.sin(angle);
  return v.scale(c).add(axis.cross(v).scale(s))
    .add(axis.scale(axis.dot(v) * (1.0 - c)));
}

/** Biot-Savart velocity induced by one finite straight vortex filament. */
function vortexSegmentVelocity(
  point: Vec3, start: Vec3, end: Vec3, circulation: number,
  coreRadius = 0.12,
): Vec3 {
  const r1 = point.sub(start);
  const r2 = point.sub(end);
  const segment = end.sub(start);
  const cross = r1.cross(r2);
  const cross2 = cross.dot(cross);
  const segment2 = segment.dot(segment);
  const r1Length = r1.length();
  const r2Length = r2.length();
  if (r1Length < 1e-8 || r2Length < 1e-8 || segment2 < 1e-12) return Vec3.zero();
  const axial = segment.dot(r1.scale(1.0 / r1Length).sub(r2.scale(1.0 / r2Length)));
  const denominator = cross2 + coreRadius * coreRadius * segment2;
  if (denominator < 1e-18) return Vec3.zero();
  return cross.scale(circulation * axial / (4.0 * Math.PI * denominator));
}

/**
 * First-order wing-wake model using a pair of finite-span trailing filaments.
 * Their strength is the equivalent circulation inferred from the current
 * integrated wing lift. The real pair generates downwash; its reflected image
 * pair satisfies the flat-ground no-penetration condition and partially
 * cancels that downwash near the runway. Both are returned as air-velocity
 * vectors, so every surface recalculates incidence from its own local flow.
 *
 * This is a compact lifting-line approximation (one equivalent tip-vortex
 * pair), not a CFD/spanwise-wake solver. `groundZ` is world-frame runway height.
 */
function wingWakeVelocity(
  pointWorld: Vec3,
  bodyPosition: Vec3,
  leftAxis: Vec3,
  wakeDirectionWorld: Vec3,
  groundZ: number,
  circulation: number,
  span: number,
  coreRadius: number,
  includeGroundImage: boolean,
): { total: Vec3; groundImage: Vec3 } {
  if (Math.abs(circulation) < 1e-8) {
    return { total: Vec3.zero(), groundImage: Vec3.zero() };
  }
  const wakeLength = Math.max(100.0, span * 30.0);
  const halfSpan = span * 0.5;
  const realTip = (side: number): Vec3 =>
    bodyPosition.add(leftAxis.scale(side * halfSpan));
  const realLeft = realTip(1.0);
  const realRight = realTip(-1.0);
  const realLeftEnd = realLeft.add(wakeDirectionWorld.scale(wakeLength));
  const realRightEnd = realRight.add(wakeDirectionWorld.scale(wakeLength));

  // For positive wing lift, the two real trailing legs generate downwash.
  const realWake = vortexSegmentVelocity(
    pointWorld, realLeft, realLeftEnd, -circulation, coreRadius,
  ).add(vortexSegmentVelocity(
    pointWorld, realRight, realRightEnd, circulation, coreRadius,
  ));
  if (!includeGroundImage || !Number.isFinite(groundZ)) {
    return { total: realWake, groundImage: Vec3.zero() };
  }

  const reflectedDirection = new Vec3(
    wakeDirectionWorld.x, wakeDirectionWorld.y, -wakeDirectionWorld.z,
  );
  const reflectTip = (tip: Vec3): Vec3 =>
    new Vec3(tip.x, tip.y, 2.0 * groundZ - tip.z);
  const imageLeft = reflectTip(realLeft);
  const imageRight = reflectTip(realRight);
  let imageWake = Vec3.zero();
  // Image vortices are opposite to their corresponding real filaments.
  // Only reflect a tip that is physically above the ground plane.
  if (realLeft.z > groundZ + 0.03) {
    imageWake = imageWake.add(vortexSegmentVelocity(
      pointWorld, imageLeft, imageLeft.add(reflectedDirection.scale(wakeLength)),
      circulation, coreRadius,
    ));
  }
  if (realRight.z > groundZ + 0.03) {
    imageWake = imageWake.add(vortexSegmentVelocity(
      pointWorld, imageRight, imageRight.add(reflectedDirection.scale(wakeLength)),
      -circulation, coreRadius,
    ));
  }
  return { total: realWake.add(imageWake), groundImage: imageWake };
}

// C172S type-certificate elevator travel, relative to the stabilizer.
// Positive geometric deflection is elevator UP in this model's FLU convention.
const ELEVATOR_MIN_DEFLECTION = -23.0 * Math.PI / 180.0;
const ELEVATOR_MAX_DEFLECTION =  28.0 * Math.PI / 180.0;

export class AeroTables {
  readonly mass = 1157.0;
  readonly wingArea = 16.17;
  readonly wingspan = 11.0;
  readonly aileronArea = 0.85;
  readonly tailplaneArea = 2.00;
  readonly elevatorArea = 1.35;
  readonly finArea = 1.04;
  readonly rudderArea = 0.69;
  readonly verticalTailArea = 1.73;

  readonly inertiaX = 2424.2;
  readonly inertiaY = 2427.3;
  readonly inertiaZ = 4372.5;
  /** Signed off-diagonal inertia-tensor entries [Ixy, Ixz, Iyz], kg m². */
  readonly inertiaProducts: readonly [number, number, number] = [0.0, -161.15, 0.0];

  readonly cl0 = 0.30;
  readonly clAlpha = 5.0;
  readonly alphaStall = 0.2967;
  readonly clMin = -1.0;
  readonly clMax = 1.50;
  readonly stallLossRangeRad = 0.14;
  readonly wingStallMaxLoss = 0.85;
  readonly aileronAoaEffectiveness = 0.80;

  readonly cd0 = 0.065;
  readonly kInduced = 0.0545;
  readonly cdAlpha = 0.22;
  readonly cdControl = 0.20;
  readonly cdStall = 0.85;
  /** Vortex-core radius used to regularize the finite-filament Biot-Savart field. */
  readonly wingWakeCoreRadius = 0.12;

  // Retained reference derivatives for diagnostics and compatibility.
  readonly cm0 = -0.01;
  readonly cmAlpha = 0.35;
  readonly cmDe = 0.30;
  readonly cmQ = 12.0;
  readonly clDa = 0.15;
  readonly clP = 0.45;
  readonly cnDr = 0.50;
  readonly cnBeta = 0.12;
  readonly cnR = 20.0;
  readonly cyBeta = 0.15;

  readonly thrustMax = 2600.0;
  readonly propFalloffSpeed = 88.0;
  readonly propFloor = 0.25;
  readonly thrustPosition: Vec3Tuple = [1.4, 0.0, -0.15];

  readonly tailLever: number;
  readonly liftingSurfaces: readonly LiftingSurfaceSpec[];

  constructor() {
    const chord = this.chord;
    this.tailLever = 2.5 * chord;
    const wingPanelY = this.wingspan * 0.22;
    const aileronY = this.wingspan * 0.36;
    const stabilizerArea = this.tailplaneArea - this.elevatorArea;

    const tailClAlpha = this.cmAlpha
      / ((this.tailLever / chord) * (this.tailplaneArea / this.wingArea));
    const tailAlphaZero = -this.cm0 / this.cmAlpha;
    // The elevator is a hinged flap on the horizontal-tail section, not an
    // isolated panel whose entire chord rotates through the full hinge angle.
    // Use the existing aircraft elevator derivative cmDe to obtain the flap
    // lift increment per radian, referenced to the actual elevator force arm.
    // Positive servo command is elevator-up in this FLU model and therefore
    // produces negative (downward) tail lift.
    const elevatorArm = this.tailLever + 0.15;
    const elevatorClPerRad = this.cmDe * this.wingArea * chord
      / (this.elevatorArea * elevatorArm);
    // The fin and rudder use the same section lift slope. Their actual
    // directional stability/control moments emerge from q, area, incidence,
    // and the physical tail lever arm rather than a separately injected Cn.
    const finClAlpha = this.clAlpha;

    const hChord: Vec3Tuple = [1, 0, 0];
    const hSpan: Vec3Tuple = [0, 1, 0];
    const hNormal: Vec3Tuple = [0, 0, 1];
    const vChord: Vec3Tuple = [1, 0, 0];
    const vSpan: Vec3Tuple = [0, 0, 1];
    const vNormal: Vec3Tuple = [0, 1, 0];

    this.liftingSurfaces = [
      {
        name: "left_wing", diagnosticName: "left_wing", kind: "horizontal",
        area: this.wingArea * 0.5 - this.aileronArea, position: [0, wingPanelY, 0],
        chordDirection: hChord, spanDirection: hSpan, normalDirection: hNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "none", controlSign: 0, controlEffectiveness: 0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "left_aileron", diagnosticName: "left_aileron", kind: "horizontal",
        area: this.aileronArea, position: [0, aileronY, 0],
        chordDirection: hChord, spanDirection: hSpan, normalDirection: hNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "aileron", controlSign: -1,
        controlEffectiveness: this.aileronAoaEffectiveness,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_wing", diagnosticName: "right_wing", kind: "horizontal",
        area: this.wingArea * 0.5 - this.aileronArea, position: [0, -wingPanelY, 0],
        chordDirection: hChord, spanDirection: hSpan, normalDirection: hNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "none", controlSign: 0, controlEffectiveness: 0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_aileron", diagnosticName: "right_aileron", kind: "horizontal",
        area: this.aileronArea, position: [0, -aileronY, 0],
        chordDirection: hChord, spanDirection: hSpan, normalDirection: hNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "aileron", controlSign: 1,
        controlEffectiveness: this.aileronAoaEffectiveness,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "stabilizer", diagnosticName: "stabilizer", kind: "horizontal",
        area: stabilizerArea, position: [-this.tailLever + 0.15, 0, 0],
        chordDirection: hChord, spanDirection: hSpan, normalDirection: hNormal,
        cl0: 0, clAlpha: tailClAlpha, alphaZero: tailAlphaZero,
        control: "none", controlSign: 0, controlEffectiveness: 0,
        cd0: 0.012, kInduced: this.kInduced * 0.3,
        cdAlpha: this.cdAlpha * 0.4,
      },
      {
        name: "elevator", diagnosticName: "elevator", kind: "horizontal",
        area: this.elevatorArea, position: [-this.tailLever - 0.15, 0, 0],
        chordDirection: hChord, spanDirection: hSpan, normalDirection: hNormal,
        cl0: 0, clAlpha: tailClAlpha, alphaZero: tailAlphaZero,
        control: "elevator", controlSign: 1,
        controlEffectiveness: 1.0,
        controlClPerRad: -elevatorClPerRad,
        cd0: 0.012, kInduced: this.kInduced * 0.3,
        cdAlpha: this.cdAlpha * 0.4,
      },
      {
        name: "vertical_stabilizer", diagnosticName: "fin", kind: "vertical",
        area: this.finArea, position: [-this.tailLever, 0, 0.25],
        chordDirection: vChord, spanDirection: vSpan, normalDirection: vNormal,
        cl0: 0, clAlpha: finClAlpha, alphaZero: 0,
        control: "none", controlSign: 0, controlEffectiveness: 0,
        cd0: 0.015, kInduced: this.kInduced * 0.5,
        cdAlpha: this.cdAlpha * 0.25,
      },
      {
        name: "vertical_stabilizer", diagnosticName: "rudder", kind: "vertical",
        area: this.rudderArea, position: [-this.tailLever, 0, 0.25],
        chordDirection: vChord, spanDirection: vSpan, normalDirection: vNormal,
        cl0: 0, clAlpha: finClAlpha, alphaZero: 0,
        control: "rudder", controlSign: 1,
        controlEffectiveness: 1.0,
        cd0: 0.018, kInduced: this.kInduced * 0.5,
        cdAlpha: this.cdAlpha * 0.25,
      },
    ];
  }

  get chord(): number { return this.wingArea / this.wingspan; }
  criticalAoa(_airspeed: number): number { return this.alphaStall; }
}

export interface LiftingSurfaceSpec {
  readonly name: GustSurface;
  readonly diagnosticName?: string;
  readonly kind: "horizontal" | "vertical";
  readonly area: number;
  readonly position: Vec3Tuple;
  readonly chordDirection: Vec3Tuple;
  readonly spanDirection: Vec3Tuple;
  readonly normalDirection: Vec3Tuple;
  readonly cl0: number;
  readonly clAlpha: number;
  readonly alphaZero: number;
  readonly control: "aileron" | "elevator" | "rudder" | "none";
  /** Signed mapping from the servo channel into the control's physical deflection. */
  readonly controlSign: number;
  /** Maps servo input to panel rotation or hinged-flap deflection, as appropriate. */
  readonly controlEffectiveness: number;
  /** Incremental section CL per radian of hinge deflection (signed). */
  readonly controlClPerRad?: number;
  readonly cd0: number;
  readonly kInduced: number;
  readonly cdAlpha: number;
  /** Legacy fields retained for consumers of older surface specs. */
  readonly controlAlpha?: number;
  readonly clControl?: number;
  readonly rotationScale?: number;
}

export interface SurfaceAeroDiag {
  readonly name: string;
  /** Geometric angle between local chord and local airflow. */
  readonly alpha: number;
  /** Local-flow angle relative to the fixed surface zero-lift incidence. */
  readonly effectiveAlpha: number;
  /** Parent-section incidence used for separation; flap hinge angle does not rotate it. */
  readonly stallEffectiveAlpha: number;
  /** Incremental section CL contributed by a hinged control surface. */
  readonly controlDeltaCl: number;
  /** Actual geometric control deflection after mechanical stops. */
  readonly controlDeflection: number;
  readonly wingAlpha: number;
  readonly aileronAlpha: number;
  readonly criticalAlpha: number;
  readonly stalled: boolean;
  readonly wingStall: boolean;
  readonly aileronStall: boolean;
  readonly tailStall: boolean;
  readonly verticalTailStall: boolean;
  readonly wingLoss: number;
  readonly aileronLoss: number;
  readonly stallFraction: number;
  readonly localAirspeed: number;
  readonly lift: number;
  readonly drag: number;
  readonly forceBody: Vec3;
}

export interface AeroDiag {
  airspeed: number;
  alpha: number;
  beta: number;
  qDyn: number;
  liftCoefficient: number;
  lift: number;
  drag: number;
  thrust: number;
  /** Mean image-wake induced-flow speed divided by freestream speed (dimensionless). */
  groundEffect: number;
  /** Mean world-frame induced velocity from the reflected wing wake. */
  readonly groundInducedVelocity?: Vec3;
  readonly surfaces: readonly SurfaceAeroDiag[];
}

export interface SurfacePositions { positions: ArrayLike<number>; }
export interface AeroEvaluation {
  readonly force: Vec3;
  readonly moment: Vec3;
  /** Seven unique aerodynamic force stations, followed by thrust and CG. */
  readonly pointForces: readonly PointForce[];
  readonly diag: AeroDiag;
}

export function liftCoefficient(alpha: number, tables: AeroTables): number {
  return clamp(tables.cl0 + tables.clAlpha * alpha, tables.clMin, tables.clMax);
}

function diagnosticNameIsWing(spec: LiftingSurfaceSpec): boolean {
  const name = spec.diagnosticName ?? spec.name;
  return name === "left_wing" || name === "right_wing"
    || name === "left_aileron" || name === "right_aileron";
}

/**
 * `velocity` and forward/left/up use the same inertial coordinate frame.
 * Surface forces and lever arms returned in pointForces are body-axis values.
 */
export function evaluateAero(
  velocity: Vec3, forward: Vec3, left: Vec3, up: Vec3,
  servos: SurfacePositions, tables: AeroTables,
  rho: number = RHO_SEA_LEVEL,
  agl: number = Number.POSITIVE_INFINITY,
  rates: readonly [number, number, number] = [0, 0, 0],
  gustField: GustField | null = null,
  bodyPosition: Vec3 = Vec3.zero(),
  time: number = 0,
): AeroEvaluation {
  const globalGust = gustField === null ? STILL_AIR : gustField.sample(time);
  const wind = globalGust.wind;
  const vx = velocity.dot(forward) - wind.dot(forward);
  const vy = velocity.dot(left) - wind.dot(left);
  const vz = velocity.dot(up) - wind.dot(up);
  const airspeed = Math.hypot(vx, vy, vz);
  const alphaBody = airspeed > 0.5 ? Math.atan2(-vz, vx) : 0.0;
  const betaBody = airspeed > 0.5
    ? Math.atan2(-vy, Math.hypot(vx, vz)) : 0.0;
  const qDyn = 0.5 * rho * airspeed * airspeed;
  const [p, q, r] = rates;

  // Estimate total wing circulation using the same local airflow/surface-frame
  // calculation as the force pass, but without its own wake. This avoids deriving
  // circulation from a body/global AoA when the wing is sideslipping, rotating,
  // gusting or banked.
  const wakeEnabled = airspeed > 0.5;
  const groundEnabled = Number.isFinite(agl) && agl > 0.0 && wakeEnabled;
  const groundZ = groundEnabled ? bodyPosition.z - agl : Number.NaN;
  let estimatedWingLift = 0.0;
  for (const spec of tables.liftingSurfaces) {
    const name = spec.diagnosticName ?? spec.name;
    if (name !== "left_wing" && name !== "right_wing"
        && name !== "left_aileron" && name !== "right_aileron") continue;
    const position = vec(spec.position);
    const worldPosition = bodyPosition.add(forward.scale(position.x))
      .add(left.scale(position.y)).add(up.scale(position.z));
    const localAir = gustField === null
      ? { wind: Vec3.zero(), alphaBias: 0.0 }
      : gustField.localAir(worldPosition, time, spec.name);
    const localV = new Vec3(
      vx + q * position.z - r * position.y - localAir.wind.dot(forward),
      vy + r * position.x - p * position.z - localAir.wind.dot(left),
      vz + p * position.y - q * position.x - localAir.wind.dot(up),
    );
    const localSpeed = localV.length();
    if (localSpeed <= 0.05) continue;
    const controlPosition = spec.control === "aileron"
      ? (servos.positions[0] ?? 0.0) : 0.0;
    const deflection = spec.controlSign * spec.controlEffectiveness * controlPosition;
    const span = vec(spec.spanDirection).normalized();
    const chord = rotateAroundAxis(vec(spec.chordDirection), span, deflection).normalized();
    const normal = rotateAroundAxis(vec(spec.normalDirection), span, deflection).normalized();
    const flow = localV.scale(1.0 / localSpeed);
    const inPlane = flow.sub(span.scale(flow.dot(span)));
    const chordFlow = inPlane.length() > 1e-9 ? inPlane.normalized() : chord;
    const alpha = Math.atan2(-chordFlow.dot(normal), chordFlow.dot(chord));
    const effectiveAlpha = alpha - spec.alphaZero;
    const cl = clamp(spec.cl0 + spec.clAlpha * effectiveAlpha, tables.clMin, tables.clMax);
    const excess = Math.max(0.0, Math.abs(effectiveAlpha) - tables.criticalAoa(localSpeed));
    const stallFraction = clamp(excess / tables.stallLossRangeRad, 0.0, 1.0);
    const retainedLift = cl * (1.0 - tables.wingStallMaxLoss * stallFraction);
    estimatedWingLift += 0.5 * rho * localSpeed * localSpeed * spec.area * retainedLift;
  }
  const wingCirculation = wakeEnabled && rho > 0.0 && tables.wingspan > 0.0
    ? estimatedWingLift / (rho * Math.max(airspeed, 0.5) * tables.wingspan)
    : 0.0;
  const wakeDirectionWorld = airspeed > 1e-9
    ? velocity.sub(wind).scale(-1.0 / airspeed)
    : Vec3.zero();
  let groundVelocitySum = Vec3.zero();
  let groundVelocityMagnitudeSum = 0.0;
  let groundVelocityCount = 0;

  const power = engineThrottleFromInput(servos.positions[3] ?? 0.0);
  const propFalloff = Math.max(tables.propFloor,
    1.0 - (airspeed / tables.propFalloffSpeed) ** 2);
  const thrust = power * tables.thrustMax * propFalloff;

  const forceStations = new Map<string, { position: Vec3; force: Vec3 }>();
  const surfaces: SurfaceAeroDiag[] = [];
  let totalLift = 0.0;
  let totalDrag = 0.0;
  let totalMoment = Vec3.zero();

  for (const spec of tables.liftingSurfaces) {
    const position = vec(spec.position);
    const worldPosition = bodyPosition
      .add(forward.scale(position.x))
      .add(left.scale(position.y))
      .add(up.scale(position.z));
    const localAir = gustField === null
      ? { wind: Vec3.zero(), alphaBias: 0.0 }
      : gustField.localAir(worldPosition, time, spec.name);
    const wake = wakeEnabled
      ? wingWakeVelocity(
        worldPosition, bodyPosition, left, wakeDirectionWorld,
        groundZ, wingCirculation, tables.wingspan,
        tables.wingWakeCoreRadius, groundEnabled,
      )
      : { total: Vec3.zero(), groundImage: Vec3.zero() };
    groundVelocitySum = groundVelocitySum.add(wake.groundImage);
    groundVelocityMagnitudeSum += wake.groundImage.length();
    groundVelocityCount++;

    // The local flow contains ambient wind, free-air wing downwash and its
    // ground-reflected counterpart. Project the complete vector into this
    // surface's body axes before computing incidence and aerodynamic forces.
    const inducedWorld = wake.total;
    const localV = new Vec3(
      vx + q * position.z - r * position.y
        - localAir.wind.dot(forward) - inducedWorld.dot(forward),
      vy + r * position.x - p * position.z
        - localAir.wind.dot(left) - inducedWorld.dot(left),
      vz + p * position.y - q * position.x
        - localAir.wind.dot(up) - inducedWorld.dot(up),
    );
    const localSpeed = localV.length();
    const surfaceQ = 0.5 * rho * localSpeed * localSpeed;
    const criticalAlpha = tables.criticalAoa(localSpeed);

    const controlPosition = spec.control === "aileron" ? (servos.positions[0] ?? 0.0)
      : spec.control === "elevator" ? (servos.positions[1] ?? 0.0)
        : spec.control === "rudder" ? (servos.positions[2] ?? 0.0) : 0.0;
    const requestedDeflection = spec.controlSign
      * spec.controlEffectiveness * controlPosition;
    // Mechanical travel stops are physical geometry, not an aerodynamic hack.
    // Do not rotate the C172 elevator beyond its certified hinge travel.
    const controlDeflection = spec.control === "elevator"
      ? clamp(requestedDeflection, ELEVATOR_MIN_DEFLECTION, ELEVATOR_MAX_DEFLECTION)
      : requestedDeflection;

    const span = vec(spec.spanDirection).normalized();
    const isElevator = spec.control === "elevator";
    // Aileron/rudder surfaces are represented as their own deflected panels.
    // The elevator, however, is a flap on the complete horizontal-tail airfoil:
    // its hinge angle changes section circulation, not the incidence of the
    // entire tail chord. Keep the parent tail reference frame for local AoA.
    const chord = isElevator
      ? vec(spec.chordDirection).normalized()
      : rotateAroundAxis(vec(spec.chordDirection), span, controlDeflection).normalized();
    const normal = isElevator
      ? vec(spec.normalDirection).normalized()
      : rotateAroundAxis(vec(spec.normalDirection), span, controlDeflection).normalized();
    const flowDirection = localSpeed > 1e-9
      ? localV.scale(1.0 / localSpeed) : new Vec3(1.0, 0.0, 0.0);
    const inPlaneFlow = flowDirection.sub(span.scale(flowDirection.dot(span)));
    const planeLength = inPlaneFlow.length();
    const chordwiseFlow = planeLength > 1e-9
      ? inPlaneFlow.scale(1.0 / planeLength) : chord;

    // Same angle-of-attack equation for horizontal and vertical surfaces.
    const alpha = localSpeed > 0.05
      ? Math.atan2(-chordwiseFlow.dot(normal), chordwiseFlow.dot(chord)) : 0.0;
    // alphaZero is the zero-lift incidence of the fixed parent surface.
    const effectiveAlpha = alpha - spec.alphaZero;
    // A hinged elevator changes the tail section's circulation. The calibrated
    // flap increment is applied to CL; it is NOT misinterpreted as rotating the
    // complete tail chord by the full mechanical hinge angle.
    const controlDeltaCl = isElevator
      ? (spec.controlClPerRad ?? 0.0) * controlDeflection
      : 0.0;
    // The hinge deflection changes circulation through the flap derivative
    // above; it does not rotate the parent tail-section chord. Stall onset is
    // therefore evaluated from the actual local airflow against the fixed
    // parent tail-section orientation. Do not convert the flap CL increment
    // back into an artificial whole-section AoA: that was making a large but
    // mechanically valid pull-up command look like a 29-degree tail incidence.
    // A nonlinear flap-separation polar would need section-specific wind-tunnel
    // data; until then the parent-section stall polar remains the honest model.
    const stallEffectiveAlpha = effectiveAlpha;
    const excess = Math.max(0.0, Math.abs(stallEffectiveAlpha) - criticalAlpha);
    const stalled = localSpeed > 0.05 && excess > 0.0;
    const stallFraction = clamp(excess / tables.stallLossRangeRad, 0.0, 1.0);
    const liftLoss = tables.wingStallMaxLoss * stallFraction;

    let lift = 0.0;
    let drag = 0.0;
    let forceSurface = Vec3.zero();
    if (localSpeed > 0.05) {
      const clAttached = clamp(
        spec.cl0 + spec.clAlpha * effectiveAlpha + controlDeltaCl,
        tables.clMin, tables.clMax,
      );
      const cl = clAttached * (1.0 - liftLoss);
      const controlDrag = tables.cdControl * controlDeflection * controlDeflection;
      const isWingPlanform = diagnosticNameIsWing(spec);
      let cd = spec.cd0
        + (isWingPlanform ? 0.0 : spec.kInduced * clAttached * clAttached)
        + spec.cdAlpha * Math.abs(stallEffectiveAlpha) + controlDrag;
      if (stalled) cd += tables.cdStall * stallFraction;

      let liftDirection = normal.sub(chordwiseFlow.scale(normal.dot(chordwiseFlow)));
      liftDirection = liftDirection.length() > 1e-9
        ? liftDirection.normalized() : normal;
      lift = surfaceQ * spec.area * cl;
      drag = surfaceQ * spec.area * cd;
      forceSurface = liftDirection.scale(lift).sub(flowDirection.scale(drag));
    }

    const isAileron = spec.control === "aileron";
    const diagnosticName = spec.diagnosticName ?? spec.name;
    const isWing = diagnosticName === "left_wing" || diagnosticName === "right_wing";
    const isTailplane = diagnosticName === "stabilizer" || diagnosticName === "elevator";
    const wingStall = stalled && isWing;
    const aileronStall = stalled && isAileron;
    const tailStall = stalled && isTailplane;
    const verticalTailStall = stalled && spec.kind === "vertical";
    surfaces.push({
      name: diagnosticName,
      alpha,
      effectiveAlpha,
      stallEffectiveAlpha,
      controlDeltaCl,
      controlDeflection,
      wingAlpha: isWing ? alpha : 0.0,
      aileronAlpha: isAileron ? alpha : 0.0,
      criticalAlpha,
      stalled,
      wingStall,
      aileronStall,
      tailStall,
      verticalTailStall,
      wingLoss: wingStall ? liftLoss : 0.0,
      aileronLoss: aileronStall ? liftLoss : 0.0,
      stallFraction,
      localAirspeed: localSpeed,
      lift,
      drag,
      forceBody: forceSurface,
    });

    if (spec.kind === "horizontal") totalLift += lift;
    totalDrag += drag;
    totalMoment = totalMoment.add(position.cross(forceSurface));

    // The fixed fin and movable rudder act at the same vertical-tail station.
    // Keep separate aerodynamic calculations/diagnostics, but compact their
    // forces into one of the seven aerodynamic integration points.
    const station = forceStations.get(spec.name);
    if (station) station.force = station.force.add(forceSurface);
    else forceStations.set(spec.name, { position, force: forceSurface });
  }

  const thrustPosition = vec(tables.thrustPosition);
  const thrustForce = new Vec3(thrust, 0.0, 0.0);
  totalMoment = totalMoment.add(thrustPosition.cross(thrustForce));

  const pointForces: PointForce[] = Array.from(forceStations.entries()).map(([name, station]) => ({
    name, positionBody: station.position, forceBody: station.force,
  }));
  pointForces.push({ name: "thrust", positionBody: thrustPosition, forceBody: thrustForce });
  pointForces.push({ name: "cg", positionBody: Vec3.zero(), forceBody: Vec3.zero() });

  let totalForceBody = Vec3.zero();
  for (const point of pointForces) totalForceBody = totalForceBody.add(point.forceBody);
  const forceWorld = forward.scale(totalForceBody.x)
    .add(left.scale(totalForceBody.y))
    .add(up.scale(totalForceBody.z));

  return {
    force: forceWorld,
    moment: totalMoment,
    pointForces,
    diag: {
      airspeed, alpha: alphaBody, beta: betaBody, qDyn,
      liftCoefficient: qDyn > 1e-9 ? totalLift / (qDyn * tables.wingArea) : 0.0,
      lift: totalLift, drag: totalDrag, thrust,
      groundEffect: airspeed > 1e-6 && groundVelocityCount > 0
        ? groundVelocityMagnitudeSum / (groundVelocityCount * airspeed) : 0.0,
      groundInducedVelocity: groundVelocityCount > 0
        ? groundVelocitySum.scale(1.0 / groundVelocityCount) : Vec3.zero(),
      surfaces,
    },
  };
}

export function aeroForce(
  velocity: Vec3, forward: Vec3, left: Vec3, up: Vec3,
  servos: SurfacePositions, tables: AeroTables,
  rho: number = RHO_SEA_LEVEL,
  agl: number = Number.POSITIVE_INFINITY,
): { force: Vec3; diag: AeroDiag } {
  const evaluated = evaluateAero(velocity, forward, left, up, servos,
    tables, rho, agl);
  return { force: evaluated.force, diag: evaluated.diag };
}
