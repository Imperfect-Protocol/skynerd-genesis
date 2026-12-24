/**
 * Airframe aerodynamic model: lifting-surface forces, moments, stall.
 *
 * The 6-DOF body is flown by a small set of lifting surfaces — left and
 * right wing panels (with their ailerons), the horizontal stabiliser,
 * the elevator, and the vertical fin/rudder. Each surface computes its
 * own local airflow velocity (including the body rotation rate), its own
 * local angle of attack, and a force at its own position. The force
 * applied at the surface position produces the pitch/roll/yaw moment,
 * and the angular rates integrate those moments through the body inertia.
 *
 * Stall is progressive: wing AoA and aileron AoA are separate factors,
 * lift loss grows proportionally with (|AoA| - criticalAoA) over time,
 * and residual lift remains. Asymmetric wing/aileron stall therefore
 * drops a wing and drives a spin without an instantaneous full loss.
 *
 * Sign conventions (right-handed FLU: X forward, Y left, Z up, X × Y = +Z):
 * - alpha (angle of attack) > 0: relative wind from below the nose.
 * - beta (sideslip) > 0: relative wind from the right (air moving toward +Y left).
 * - Positive rotation about +X is roll RIGHT (right wing down); about +Y is
 *   nose DOWN; about +Z is yaw LEFT (CCW from above).
 * - Surface channels: [aileron, elevator, rudder, throttle], with
 *   learner-friendly signs: positive aileron = roll right, positive elevator
 *   = nose up, positive rudder = nose right, throttle in [0, 1].
 */
import { Vec3 } from "../core/vec.js";
import { GustField, STILL_AIR, type GustSurface } from "./gusts.js";
import type { PointForce } from "./physics-model.js";
import { engineThrottleFromInput } from "./surfaces.js";

export const RHO_SEA_LEVEL = 1.225;
export const GRAVITY = new Vec3(0.0, 0.0, -9.81);

/** Airframe constants. One instance per airframe design. */
export class AeroTables {
  readonly mass: number = 1157.0;             // kg — C172S MTOW (2,550 lb)
  readonly wingArea: number = 16.17;          // m² — C172 gross wing (174 sq ft)
  readonly wingspan: number = 11.0;           // m — C172 (36 ft 1 in)
  /** C172 ailerons total 18.3 sq ft = 1.70 m²; one per wing panel. */
  readonly aileronArea: number = 0.85;
  /** C172 tailplane 21.56 sq ft = 2.00 m²; elevators 14.53 sq ft = 1.35 m²;
   *  fin 11.24 sq ft = 1.04 m². */
  readonly tailplaneArea: number = 2.00;
  readonly elevatorArea: number = 1.35;
  readonly finArea: number = 1.73; // TODO: this should be split into fin+rudder
  // TODO: readonly finArea: number = 1.04;
  // TODO: readonly rudderArea: number = 0.69; 
  // TODO: readonly veticalTailArea: number = 1.73;
  // Effective moments of inertia: angular momentum builds slowly enough
  // that a stall shows a wing drop before it can snap into a spin.
  readonly inertiaX: number = 2424.2;         // kg m² (roll)
  readonly inertiaY: number = 2427.3;         // kg m² (pitch)
  readonly inertiaZ: number = 4372.5;         // kg m² (yaw)
  // TODO: readonly productOfInertia: number = -161.15 // kg m² (Product of inertia measures how asymmetrically an object's mass is distributed relative to two perpendicular axes, telling you whether spinning the object around one axis will cause it to wobble or twist toward another.)

  // Lift. CL is clipped to [clMin, clMax]; beyond the critical AoA the
  // lifting surface separates and loses its lift component.
  // clMax 1.50 puts the clean 1 g stall at ~53.7 kt (C172S POH: 53 KCAS / 48 KIAS).
  readonly cl0: number = 0.30;
  readonly clAlpha: number = 5.0;             // per rad
  readonly alphaStall: number = 0.2967;       // rad (~17 deg), clean NACA 2412
  readonly clMin: number = -1.0;
  readonly clMax: number = 1.50;
  /** Post-stall separation band: lift fades over this AoA excess, leaving
   *  residual lift so one wing drops progressively before the spin takes over. */
  readonly stallLossRangeRad: number = 0.14;
  readonly wingStallMaxLoss: number = 0.85;
  /** Aileron deflection changes local AoA (radians per radian), sized to
   *  match the design clDa = 0.15 with clAlpha = 5. */
  readonly aileronAoaEffectiveness: number = 0.80;

  // Drag: parasite + induced + alpha-dependent separation drag.
  // Whole-airframe C172 drag (struts, fixed gear, cowling, rivets); the
  // elevated parasite and alpha drag damp the phugoid and cap cruise speed.
  readonly cd0: number = 0.065;
  readonly kInduced: number = 0.0545;         // Oswald e = 0.78
  readonly cdAlpha: number = 0.22;
  readonly cdStall: number = 0.85;

  // Side force.
  readonly cyBeta: number = 0.15;

  // Pitch/roll/yaw reference coefficients used to size tail surfaces
  // and by diagnostic/control helpers.
  readonly cm0: number = -0.01;
  readonly cmAlpha: number = 0.35;
  readonly cmDe: number = 0.30;
  readonly cmQ: number = 12.0;
  readonly clDa: number = 0.15;
  readonly clP: number = 0.45;
  readonly cnDr: number = 0.50;
  readonly cnBeta: number = 0.12;
  readonly cnR: number = 20.0;

  // Propulsion: a fixed-pitch prop behind a 180 hp Lycoming IO-360-L2A.
  // Steep falloff puts Vy at ~80-85 mph and keeps top level speed realistic.
  readonly thrustMax: number = 2600.0;        // N (~585 lbf static thrust)
  readonly propFalloffSpeed: number = 88.0;   // m/s (~197 mph)
  readonly propFloor: number = 0.25;
  // Thrust application point (body frame, metres, relative to CG).
  // Prop is ahead of CG; slight thrust-line offset creates a real
  // pitch moment (Torque = r x F) so power changes pitch trim.
  readonly thrustPosition: readonly [number, number, number] = [1.4, 0.0, -0.15];


  // Surface geometry.
  readonly tailLever: number;
  readonly liftingSurfaces: readonly LiftingSurfaceSpec[];

  constructor() {
    const chord = this.chord;
    this.tailLever = 2.5 * chord;
    const wingPanelY = this.wingspan * 0.22;
    const aileronY = this.wingspan * 0.36;
    const tailArea = this.tailplaneArea;
    const stabilizerArea = tailArea - this.elevatorArea;
    const elevatorArea = this.elevatorArea;
    const finArea = this.finArea;
    // Match the legacy pitch/yaw static margins with the distributed
    // tail/fin geometry:
    //   cmAlpha = tailLever * tailArea/(S*c) * clAlphaTail
    //   cmDe    = tailLever * elevatorArea/(S*c) * clDe
    const tailClAlpha = this.cmAlpha
      / ((this.tailLever / chord) * (tailArea / this.wingArea));
    const tailAlphaZero = -this.cm0 / this.cmAlpha;
    const elevatorCl = this.cmDe
      / ((this.tailLever / chord) * (elevatorArea / this.wingArea));
    const finClAlpha = this.cnBeta
      / ((this.tailLever / chord) * (finArea / this.wingArea));
    const rudderCl = this.cnDr
      / ((this.tailLever / chord) * (finArea / this.wingArea));
    this.liftingSurfaces = [
      {
        name: "left_wing", kind: "horizontal",
        area: this.wingArea * 0.5 - this.aileronArea,
        position: [0.0, wingPanelY, 0.0],
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0.0,
        control: "none", controlSign: 0.0,
        controlAlpha: 0.0, clControl: 0.0,
        rotationScale: 1.0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "left_aileron", kind: "horizontal",
        area: this.aileronArea,
        position: [0.0, aileronY, 0.0],
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0.0,
        control: "aileron", controlSign: 1.0,
        controlAlpha: 0.0, clControl: 0.0,
        rotationScale: 1.0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_wing", kind: "horizontal",
        area: this.wingArea * 0.5 - this.aileronArea,
        position: [0.0, -wingPanelY, 0.0],
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0.0,
        control: "none", controlSign: 0.0,
        controlAlpha: 0.0, clControl: 0.0,
        rotationScale: 1.0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_aileron", kind: "horizontal",
        area: this.aileronArea,
        position: [0.0, -aileronY, 0.0],
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0.0,
        control: "aileron", controlSign: -1.0,
        controlAlpha: 0.0, clControl: 0.0,
        rotationScale: 1.0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "stabilizer", kind: "horizontal",
        area: stabilizerArea,
        position: [-this.tailLever + 0.15, 0.0, 0.0],
        cl0: 0.0, clAlpha: tailClAlpha, alphaZero: tailAlphaZero,
        control: "none", controlSign: 0.0, controlAlpha: 0.0, clControl: 0.0,
        rotationScale: 1.0,
        cd0: 0.0, kInduced: this.kInduced * 0.3,
        cdAlpha: this.cdAlpha * 0.4,
      },
      {
        name: "elevator", kind: "horizontal",
        area: elevatorArea,
        position: [-this.tailLever - 0.15, 0.0, 0.0],
        cl0: 0.0, clAlpha: tailClAlpha, alphaZero: tailAlphaZero,
        control: "elevator", controlSign: -1.0, controlAlpha: 0.0,
        clControl: elevatorCl, rotationScale: 1.0,
        cd0: 0.0, kInduced: this.kInduced * 0.3,
        cdAlpha: this.cdAlpha * 0.4,
      },
      {
        name: "vertical_stabilizer", kind: "vertical",
        area: finArea,
        position: [-this.tailLever, 0.0, 0.25],
        cl0: 0.0, clAlpha: finClAlpha, alphaZero: 0.0,
        control: "rudder", controlSign: 1.0, controlAlpha: 0.0,
        clControl: rudderCl, rotationScale: 6.0,
        cd0: 0.0, kInduced: 0.0, cdAlpha: this.cdAlpha * 0.25,
      },
    ];
  }

  get chord(): number {
    return this.wingArea / this.wingspan;
  }

  /** Critical angle of attack (geometric). */
  criticalAoa(_airspeed: number): number {
    return this.alphaStall;
  }
}

export interface LiftingSurfaceSpec {
  readonly name: GustSurface;
  readonly kind: "horizontal" | "vertical";
  readonly area: number;
  readonly position: readonly [number, number, number];
  readonly cl0: number;
  readonly clAlpha: number;
  readonly alphaZero: number;
  readonly control: "aileron" | "elevator" | "rudder" | "none";
  readonly controlSign: number;
  /** Local AoA change per rad of control deflection (ailerons). */
  readonly controlAlpha: number;
  /** CL change per rad of control deflection (elevator/rudder). */
  readonly clControl: number;
  /** Unsteady rotational-velocity scale for this surface. */
  readonly rotationScale: number;
  readonly cd0: number;
  readonly kInduced: number;
  readonly cdAlpha: number;
}

/** Diagnostics for one lifting surface. */
export interface SurfaceAeroDiag {
  readonly name: string;
  readonly alpha: number;
  readonly wingAlpha: number;
  readonly aileronAlpha: number;
  readonly criticalAlpha: number;
  readonly stalled: boolean;
  readonly wingStall: boolean;
  readonly aileronStall: boolean;
  readonly wingLoss: number;
  readonly aileronLoss: number;
  readonly localAirspeed: number;
  readonly lift: number;
  readonly drag: number;
  /** Surface force in body axes (lift + drag). */
  readonly forceBody: Vec3;
}

/** Diagnostics for one integration step (tests, instruments, metrics). */
export interface AeroDiag {
  airspeed: number;
  alpha: number;
  beta: number;
  qDyn: number;
  liftCoefficient: number;
  lift: number;
  drag: number;
  thrust: number;
  groundEffect: number;    // 0 far from the ground, 1 glued to it
  readonly surfaces: readonly SurfaceAeroDiag[];
}

/** Anything with surface positions ([aileron, elevator, rudder, throttle]). */
export interface SurfacePositions {
  positions: ArrayLike<number>;
}

export interface AeroEvaluation {
  readonly force: Vec3;
  readonly moment: Vec3;
  readonly pointForces: readonly PointForce[];
  readonly diag: AeroDiag;
}

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

function liftCoefficient(alpha: number, tables: AeroTables): number {
  const cl = tables.cl0 + tables.clAlpha * alpha;
  return Math.max(tables.clMin, Math.min(tables.clMax, cl));
}

/** Full lifting-surface evaluation: local AoA per surface, stall,
 *  force at each surface, and the resulting body moment. */
export function evaluateAero(
  velocity: Vec3, forward: Vec3, left: Vec3, up: Vec3,
  servos: SurfacePositions, tables: AeroTables,
  rho: number = RHO_SEA_LEVEL,
  _agl: number = Number.POSITIVE_INFINITY,
  rates: readonly [number, number, number] = [0, 0, 0],
  gustField: GustField | null = null,
  bodyPosition: Vec3 = Vec3.zero(),
  time: number = 0,
): AeroEvaluation {
  const speed = velocity.length();
  const throttle = servos.positions[3] ?? 0.0;
  const geFactor = 1.0;
  // Knob fully out (0.0) calibrates to 0.1 engine idle internally.
  const power = engineThrottleFromInput(throttle);
  const falloff = Math.max(tables.propFloor,
    1.0 - (speed / tables.propFalloffSpeed) ** 2);
  const thrust = power * tables.thrustMax * falloff;
  const thrustVec = forward.scale(thrust);

  const globalGust = gustField === null ? STILL_AIR : gustField.sample(time);
  const wind = globalGust.wind;
  const bodyVx = velocity.dot(forward);
  const bodyVy = velocity.dot(left);
  const bodyVz = velocity.dot(up);
  const vx = bodyVx - wind.dot(forward);
  const vy = bodyVy - wind.dot(left);
  const vz = bodyVz - wind.dot(up);
  const airspeed = Math.hypot(vx, vy, vz);
  const alphaBody = airspeed > 0.5 ? Math.atan2(-vz, Math.max(vx, 1e-6)) : 0.0;
  const betaBody = airspeed > 0.5
    ? Math.atan2(vy, Math.hypot(vx, vz)) : 0.0;
  const qDyn = 0.5 * rho * airspeed * airspeed;

  let forceBodyX = 0.0;
  let forceBodyY = 0.0;
  let forceBodyZ = 0.0;
  let momentBodyX = 0.0;
  let momentBodyY = 0.0;
  let momentBodyZ = 0.0;
  let totalLift = 0.0;
  let totalDrag = 0.0;
  const pointForces: PointForce[] = [];
  const surfaceDiags: SurfaceAeroDiag[] = [];

  const [p, q, r] = rates;
  for (const spec of tables.liftingSurfaces) {
    const [rx, ry, rz] = spec.position;
    // Sample the procedural air texture at this surface's world position.
    const surfaceWorld = bodyPosition
      .add(forward.scale(rx)).add(left.scale(ry)).add(up.scale(rz));
    const localAir = gustField === null
      ? { wind: Vec3.zero(), alphaBias: 0 }
      : gustField.localAir(surfaceWorld, time, spec.name);
    const localWindBodyX = localAir.wind.dot(forward);
    const localWindBodyY = localAir.wind.dot(left);
    const localWindBodyZ = localAir.wind.dot(up);
    // Local air-relative velocity: CoM velocity + omega x r - local wind.
    const rot = spec.rotationScale;
    const localVx = bodyVx + rot * (q * rz - r * ry) - localWindBodyX;
    const localVy = bodyVy + rot * (r * rx - p * rz) - localWindBodyY;
    const localVz = bodyVz + rot * (p * ry - q * rx) - localWindBodyZ;
    const localSpeed = Math.hypot(localVx, localVy, localVz);
    const criticalAlpha = tables.criticalAoa(localSpeed);
    const localAlpha = localSpeed > 0.05
      ? Math.atan2(-localVz, Math.max(localVx, 1e-6)) : 0.0;
    const localBeta = localSpeed > 0.05
      ? Math.atan2(localVy, Math.max(localVx, 1e-6)) : 0.0;
    const gustAlpha = localAir.alphaBias;
    const controlPosition = spec.control === "aileron"
      ? servos.positions[0] ?? 0.0
      : spec.control === "elevator"
        ? servos.positions[1] ?? 0.0
        : spec.control === "rudder"
          ? servos.positions[2] ?? 0.0 : 0.0;

    const beta = localBeta + (spec.kind === "vertical" ? gustAlpha : 0.0);
    const surfaceQ = 0.5 * rho * localSpeed * localSpeed;
    const ux = localSpeed > 1e-9 ? localVx / localSpeed : 1.0;
    const uy = localSpeed > 1e-9 ? localVy / localSpeed : 0.0;
    const uz = localSpeed > 1e-9 ? localVz / localSpeed : 0.0;
    const u = new Vec3(ux, uy, uz);

    const horizontal = spec.kind === "horizontal";
    const isAileron = spec.control === "aileron";
    const baseAlpha = horizontal ? localAlpha + gustAlpha : beta;
    // AoA is computed from the LOCAL AIRFLOW, not from the body's pitch:
    // it is the angle between the surface's chord plane and the air-relative
    // velocity. A control surface's deflection changes its own local AoA.
    const controlAoa = spec.control === "none" ? 0.0
      : spec.controlSign * tables.aileronAoaEffectiveness * controlPosition;
    const wingAlpha = baseAlpha;
    const aileronAlpha = isAileron ? baseAlpha + controlAoa : baseAlpha;
    const angle = aileronAlpha;
    // Stall/separation from local airflow AoA only. Beyond critical AoA
    // the surface loses its normal (lift) force and drag rises.
    const excess = Math.max(0.0, Math.abs(angle) - criticalAlpha);
    const stalled = localSpeed > 0.05 && excess > 0.0;
    const wingStall = stalled && !isAileron;
    const aileronStall = stalled && isAileron;
    // Separation grows over the stall band: a surface that just passed its
    // critical AoA keeps most of its lift, and drops the wing gradually
    // instead of snapping straight into a spin.
    const stallFraction = clamp(excess / tables.stallLossRangeRad, 0.0, 1.0);
    const liftLoss = tables.wingStallMaxLoss * stallFraction;
    const wingLoss = wingStall ? liftLoss : 0.0;
    const aileronLoss = aileronStall ? liftLoss : 0.0;
    let lift = 0.0;
    let drag = 0.0;
    let forceSurface = Vec3.zero();

    if (localSpeed > 0.05) {
      const clWing = clamp(
        spec.cl0 + spec.clAlpha * (baseAlpha - spec.alphaZero),
        tables.clMin, tables.clMax);
      let cd = spec.cd0 + spec.kInduced * clWing * clWing
        + spec.cdAlpha * Math.abs(angle);
      if (stalled) {
        cd += tables.cdStall * stallFraction;
      }
      const clAttached = isAileron
        ? clamp(spec.cl0 + spec.clAlpha * (aileronAlpha - spec.alphaZero),
          tables.clMin, tables.clMax)
        : clamp(spec.cl0 + spec.clAlpha * (baseAlpha - spec.alphaZero)
          + spec.controlSign * spec.clControl * controlPosition,
          tables.clMin, tables.clMax);
      const cl = clAttached * (1.0 - liftLoss);
      lift = surfaceQ * spec.area * cl;
      const upBody = new Vec3(0.0, 0.0, 1.0);
      const leftBody = new Vec3(0.0, 1.0, 0.0);
      // A lifting surface's lift is perpendicular to its span and to the
      // chordwise airflow. Project the spanwise component out so the
      // force stays in the surface's own plane: X-Z for wings/tail,
      // X-Y for the vertical fin. Banking then tilts the fin's side
      // force into the world vertical axis exactly like the airframe.
      const span = horizontal ? leftBody : upBody;
      const normal = horizontal ? upBody : leftBody;
      const rawChordwise = u.sub(span.scale(u.dot(span)));
      const chordwise = rawChordwise.length() > 1e-9
        ? rawChordwise.normalized() : new Vec3(1.0, 0.0, 0.0);
      let liftDir = normal.sub(chordwise.scale(normal.dot(chordwise)));
      liftDir = liftDir.length() > 1e-9 ? liftDir.normalized() : normal;
      if (horizontal) {
        forceSurface = forceSurface.add(liftDir.scale(lift));
        totalLift += lift;
      } else {
        // In right-handed FLU +Y is left: positive beta (wind from the
        // right) or positive rudder (nose right) pushes the tail LEFT
        // (force +Y), yawing the nose right into the relative wind.
        forceSurface = forceSurface.add(liftDir.scale(lift));
        totalLift += Math.abs(lift) * 0.0;
      }
      drag = surfaceQ * spec.area * cd;
      forceSurface = forceSurface.add(u.scale(-drag));
      totalDrag += drag;
    }

    surfaceDiags.push({
      name: spec.name,
      alpha: angle,
      wingAlpha,
      aileronAlpha,
      criticalAlpha,
      stalled,
      wingStall,
      aileronStall,
      wingLoss,
      aileronLoss,
      localAirspeed: localSpeed,
      lift,
      drag,
      forceBody: forceSurface,
    });
    pointForces.push({
      name: spec.name,
      positionBody: new Vec3(rx, ry, rz),
      forceBody: forceSurface,
    });
    forceBodyX += forceSurface.x;
    forceBodyY += forceSurface.y;
    forceBodyZ += forceSurface.z;
    // Moment = r x F in body coordinates.
    momentBodyX += ry * forceSurface.z - rz * forceSurface.y;
    momentBodyY += rz * forceSurface.x - rx * forceSurface.z;
    momentBodyZ += rx * forceSurface.y - ry * forceSurface.x;
  }

  // Thrust is a force at the prop/thrust line (Torque = r x F).
  const [tx, ty, tz] = tables.thrustPosition;
  const thrustBody = new Vec3(thrust, 0.0, 0.0);
  pointForces.push({
    name: "thrust",
    positionBody: new Vec3(tx, ty, tz),
    forceBody: thrustBody,
  });
  // CG/aircraft-as-a-whole point: receives gravity in the integrator.
  pointForces.push({
    name: "cg",
    positionBody: Vec3.zero(),
    forceBody: Vec3.zero(),
  });
  forceBodyX += thrustBody.x;
  forceBodyY += thrustBody.y;
  forceBodyZ += thrustBody.z;
  momentBodyX += ty * thrustBody.z - tz * thrustBody.y;
  momentBodyY += tz * thrustBody.x - tx * thrustBody.z;
  momentBodyZ += tx * thrustBody.y - ty * thrustBody.x;

  const surfaceForceWorld = forward.scale(forceBodyX)
    .add(left.scale(forceBodyY))
    .add(up.scale(forceBodyZ));
  const force = surfaceForceWorld;

  const diag: AeroDiag = {
    airspeed, alpha: alphaBody, beta: betaBody, qDyn,
    liftCoefficient: qDyn > 1e-9 ? totalLift / (qDyn * tables.wingArea) : 0.0,
    lift: totalLift, drag: totalDrag, thrust,
    groundEffect: geFactor,
    surfaces: surfaceDiags,
  };
  return {
    force,
    moment: new Vec3(momentBodyX, momentBodyY, momentBodyZ),
    pointForces,
    diag,
  };
}

/** World-frame aerodynamic + propulsion force. Returns force and diagnostics. */
export function aeroForce(velocity: Vec3, forward: Vec3, left: Vec3, up: Vec3,
                          servos: SurfacePositions, tables: AeroTables,
                          rho: number = RHO_SEA_LEVEL,
                          agl: number = Number.POSITIVE_INFINITY):
    { force: Vec3; diag: AeroDiag } {
  const evaluated = evaluateAero(velocity, forward, left, up, servos,
    tables, rho, agl);
  return { force: evaluated.force, diag: evaluated.diag };
}

export { liftCoefficient };
