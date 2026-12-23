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
 * Sign conventions (body frame X forward, Y right, Z up):
 * - alpha (angle of attack) > 0: relative wind from below the nose.
 * - beta (sideslip) > 0: relative wind from the right.
 * - Positive rotation about +Y is nose DOWN; about +Z is nose RIGHT; about +X
 *   is roll LEFT.
 * - Surface channels: [aileron, elevator, rudder, throttle], with
 *   learner-friendly signs: positive aileron = roll right, positive elevator
 *   = nose up, positive rudder = nose right, throttle in [0, 1].
 */
import { Vec3 } from "../core/vec.js";
import { GustField, STILL_AIR, type GustSurface } from "./gusts.js";

export const RHO_SEA_LEVEL = 1.225;
export const GRAVITY = new Vec3(0.0, 0.0, -9.81);

/** Airframe constants. One instance per airframe design. */
export class AeroTables {
  readonly mass: number = 1111.0;             // kg — the battle-Cessna (MTOW weight class)
  readonly wingArea: number = 16.17;          // m² — C172 (174 sq ft)
  readonly wingspan: number = 11.0;           // m — C172 (36 ft 1 in)
  readonly inertiaX: number = 1285.0;         // kg m² (roll)
  readonly inertiaY: number = 1825.0;         // kg m² (pitch)
  readonly inertiaZ: number = 2667.0;         // kg m² (yaw)

  // Lift. CL is clipped to [clMin, clMax]; beyond the critical AoA the
  // lifting surface separates and loses its lift component.
  // clMax 2.2 puts the 1 g stall at ~50 mph at this wing loading — the
  // POH-style slow-speed end of the C172 envelope.
  readonly cl0: number = 0.30;
  readonly clAlpha: number = 5.0;             // per rad
  readonly alphaStall: number = 0.35;         // rad (~20 deg) at high ASI
  readonly clMin: number = -1.0;
  readonly clMax: number = 2.2;
  /** Critical AoA depends on ASI: low speed lowers the separation angle. */
  readonly criticalAoaLowSpeedFraction: number = 0.88;
  readonly criticalAoaSpeedLowMps: number = 10.0;
  readonly criticalAoaSpeedHighMps: number = 40.0;
  /** Progressive separation: lift loss grows with (|AoA| - criticalAoA)
   *  over this band, relaxes over time, and leaves residual lift. */
  readonly stallLossRangeRad: number = 0.10;
  readonly wingStallMaxLoss: number = 0.65;
  readonly aileronStallMaxLoss: number = 0.75;
  readonly stallLossLagSeconds: number = 0.15;
  readonly stallRecoveryLagSeconds: number = 0.75;
  /** Near the stall, aileron deflection partly moves the wing panel's
   *  AoA; the aileron section itself sees a larger local AoA change
   *  (deflection angle times surface effectiveness). */
  readonly aileronWingCoupling: number = 0.85;
  readonly aileronStallProximityStartRad: number = 0.18;
  readonly aileronAoaEffectiveness: number = 0.35;

  // Drag: parasite + induced + alpha-dependent separation drag.
  readonly cd0: number = 0.047;
  readonly kInduced: number = 0.053;
  readonly cdAlpha: number = 0.10;
  readonly cdStall: number = 0.65;

  // Side force.
  readonly cyBeta: number = 0.15;

  // Pitch/roll/yaw reference coefficients used by the school's control
  // feedforward and by the legacy diagnostic helpers.
  readonly cm0: number = -0.01;
  readonly cmAlpha: number = 0.35;
  readonly cmDe: number = 0.9;
  readonly cmQ: number = 12.0;
  readonly clDa: number = 0.15;
  readonly clP: number = 0.45;
  readonly cnDr: number = 0.20;
  readonly cnBeta: number = 0.12;
  readonly cnR: number = 2.0;

  // Propulsion: a fixed-pitch prop behind a Lycoming-class engine.
  readonly thrustMax: number = 3000.0;
  readonly propFalloffSpeed: number = 110.0;
  readonly propFloor: number = 0.30;

  // Ground effect: close to the ground the aircraft is a bit GLUED.
  readonly groundEffectHeight: number = 30.48;
  readonly groundEffectPull: number = 0.12;
  readonly groundEffectPitch: number = 0.08;

  // Surface geometry.
  readonly tailLever: number;
  readonly liftingSurfaces: readonly LiftingSurfaceSpec[];

  constructor() {
    const chord = this.chord;
    this.tailLever = 2.5 * chord;
    const halfSpanQuarter = this.wingspan * 0.25;
    const tailArea = 0.15 * this.wingArea;
    const stabilizerArea = 0.60 * tailArea;
    const elevatorArea = 0.40 * tailArea;
    const finArea = 0.08 * this.wingArea;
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
        name: "left_aileron", kind: "horizontal",
        area: this.wingArea * 0.5,
        position: [0.0, -halfSpanQuarter, 0.0],
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0.0,
        control: "aileron", controlSign: 1.0,
        controlAlpha: 4.0 * this.clDa / this.clAlpha, clControl: 0.0,
        rotationScale: 1.0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_aileron", kind: "horizontal",
        area: this.wingArea * 0.5,
        position: [0.0, halfSpanQuarter, 0.0],
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0.0,
        control: "aileron", controlSign: -1.0,
        controlAlpha: -4.0 * this.clDa / this.clAlpha, clControl: 0.0,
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

  /** Critical angle of attack at the current ASI. Low airspeed lowers
   *  the separation angle; at cruise it approaches alphaStall. */
  criticalAoa(airspeed: number): number {
    const span = this.criticalAoaSpeedHighMps - this.criticalAoaSpeedLowMps;
    const t = Math.max(0, Math.min(1,
      (airspeed - this.criticalAoaSpeedLowMps) / Math.max(1e-6, span)));
    const fraction = this.criticalAoaLowSpeedFraction
      + (1 - this.criticalAoaLowSpeedFraction) * t;
    return this.alphaStall * fraction;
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

/** Per-surface separation state: wing lift loss and aileron lift loss
 *  relax toward their AoA-proportional targets over time. */
export interface SurfaceStallLevels {
  readonly wing: number;
  readonly aileron: number;
}

export class StallState {
  private readonly levels = new Map<string, { wing: number; aileron: number }>();

  reset(): void {
    this.levels.clear();
  }

  /** Advance one surface's separation levels. `dt <= 0` peeks at the
   *  current levels without changing them (read-only diagnostics). */
  relax(name: string, targetWing: number, targetAileron: number,
        dt: number, tables: AeroTables): SurfaceStallLevels {
    let current = this.levels.get(name);
    if (current === undefined) {
      current = { wing: 0.0, aileron: 0.0 };
      this.levels.set(name, current);
    }
    if (dt > 0.0) {
      const wingTau = targetWing > current.wing
        ? tables.stallLossLagSeconds : tables.stallRecoveryLagSeconds;
      const aileronTau = targetAileron > current.aileron
        ? tables.stallLossLagSeconds : tables.stallRecoveryLagSeconds;
      current.wing += (targetWing - current.wing)
        * (1.0 - Math.exp(-dt / wingTau));
      current.aileron += (targetAileron - current.aileron)
        * (1.0 - Math.exp(-dt / aileronTau));
    }
    return { wing: current.wing, aileron: current.aileron };
  }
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
  velocity: Vec3, forward: Vec3, right: Vec3, up: Vec3,
  servos: SurfacePositions, tables: AeroTables,
  rho: number = RHO_SEA_LEVEL,
  agl: number = Number.POSITIVE_INFINITY,
  rates: readonly [number, number, number] = [0, 0, 0],
  gustField: GustField | null = null,
  bodyPosition: Vec3 = Vec3.zero(),
  time: number = 0,
  stallState: StallState | null = null,
  dt: number = 0.0,
): AeroEvaluation {
  const speed = velocity.length();
  const throttle = servos.positions[3] ?? 0.0;
  const geFactor = agl < tables.groundEffectHeight
    ? ((tables.groundEffectHeight - agl) / tables.groundEffectHeight) ** 2
    : 0.0;
  const power = throttle * throttle * throttle;
  const falloff = Math.max(tables.propFloor,
    1.0 - (speed / tables.propFalloffSpeed) ** 2);
  const thrust = power * tables.thrustMax * falloff;
  const thrustVec = forward.scale(thrust);

  const globalGust = gustField === null ? STILL_AIR : gustField.sample(time);
  const wind = globalGust.wind;
  const bodyVx = velocity.dot(forward);
  const bodyVy = velocity.dot(right);
  const bodyVz = velocity.dot(up);
  const vx = bodyVx - wind.dot(forward);
  const vy = bodyVy - wind.dot(right);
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
  const surfaceDiags: SurfaceAeroDiag[] = [];

  const [p, q, r] = rates;
  for (const spec of tables.liftingSurfaces) {
    const [rx, ry, rz] = spec.position;
    // Sample the procedural air texture at this surface's world position.
    const surfaceWorld = bodyPosition
      .add(forward.scale(rx)).add(right.scale(ry)).add(up.scale(rz));
    const localAir = gustField === null
      ? { wind: Vec3.zero(), alphaBias: 0 }
      : gustField.localAir(surfaceWorld, time, spec.name);
    const localWindBodyX = localAir.wind.dot(forward);
    const localWindBodyY = localAir.wind.dot(right);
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
    const isWingPanel = spec.control === "aileron";
    const baseAlpha = horizontal ? localAlpha + gustAlpha : beta;
    const aileronDeflection = isWingPanel
      ? spec.controlAlpha * controlPosition : 0.0;
    const aileronAoaDeflection = isWingPanel
      ? spec.controlSign * tables.aileronAoaEffectiveness * controlPosition
      : 0.0;
    // Wing AoA and aileron AoA are separate. Normal flight sees the
    // wing's geometric AoA; near the stall an aileron deflection partly
    // moves the wing panel's effective AoA, while the aileron section
    // sees its own local deflection (up to ~7 deg at full throw).
    const proximity = clamp(
      (Math.abs(baseAlpha) - tables.aileronStallProximityStartRad)
        / Math.max(1e-6, criticalAlpha
          - tables.aileronStallProximityStartRad), 0.0, 1.0);
    const wingAlpha = baseAlpha
      + tables.aileronWingCoupling * aileronDeflection * proximity;
    const aileronAlpha = isWingPanel
      ? baseAlpha + aileronAoaDeflection : baseAlpha;
    const angle = horizontal ? aileronAlpha : beta;
    const wingExcess = Math.max(0.0, Math.abs(wingAlpha) - criticalAlpha);
    const aileronExcess = Math.max(0.0,
      Math.abs(aileronAlpha) - criticalAlpha);
    const wingStall = localSpeed > 0.05 && wingExcess > 0.0;
    const aileronStall = localSpeed > 0.05 && isWingPanel
      && aileronExcess > 0.0;
    const stalled = wingStall || aileronStall;
    const wingTargetLoss = clamp(
      wingExcess / tables.stallLossRangeRad, 0.0, 1.0)
      * tables.wingStallMaxLoss;
    const aileronTargetLoss = isWingPanel
      ? clamp(aileronExcess / tables.stallLossRangeRad, 0.0, 1.0)
        * tables.aileronStallMaxLoss
      : 0.0;
    let wingLoss = wingTargetLoss;
    let aileronLoss = aileronTargetLoss;
    if (stallState !== null) {
      const levels = stallState.relax(spec.name, wingTargetLoss,
        aileronTargetLoss, dt, tables);
      wingLoss = levels.wing;
      aileronLoss = levels.aileron;
    }
    let lift = 0.0;
    let drag = 0.0;
    let forceSurface = Vec3.zero();

    if (localSpeed > 0.05) {
      const clWing = clamp(
        spec.cl0 + spec.clAlpha * (baseAlpha - spec.alphaZero),
        tables.clMin, tables.clMax);
      let cd = spec.cd0 + spec.kInduced * clWing * clWing
        + spec.cdAlpha * Math.abs(angle);
      cd += tables.cdStall * (isWingPanel
        ? wingLoss + 0.25 * aileronLoss : wingLoss);
      let cl: number;
      if (isWingPanel) {
        // Wing lift and the aileron's lift contribution stall on
        // separate AoAs. A stalled aileron loses its own contribution;
        // wing lift loss is proportional to the wing panel's excess
        // AoA and keeps residual lift.
        const clAileron = spec.clAlpha * spec.controlAlpha * controlPosition;
        cl = clamp(clWing * (1.0 - wingLoss)
          + clAileron * (1.0 - aileronLoss), tables.clMin, tables.clMax);
      } else {
        const clCommanded = spec.cl0
          + spec.clAlpha * (wingAlpha - spec.alphaZero)
          + spec.controlSign * spec.clControl * controlPosition;
        cl = clamp(clCommanded, tables.clMin, tables.clMax)
          * (1.0 - wingLoss);
      }
      lift = surfaceQ * spec.area * cl;
      const upBody = new Vec3(0.0, 0.0, 1.0);
      const rightBody = new Vec3(0.0, 1.0, 0.0);
      // A lifting surface's lift is perpendicular to its span and to the
      // chordwise airflow. Project the spanwise component out so the
      // force stays in the surface's own plane: X-Z for wings/tail,
      // X-Y for the vertical fin. Banking then tilts the fin's side
      // force into the world vertical axis exactly like the airframe.
      const span = horizontal ? rightBody : upBody;
      const normal = horizontal ? upBody : rightBody;
      const chordwise = u.sub(span.scale(u.dot(span)));
      let liftDir = normal.sub(chordwise.scale(normal.dot(chordwise)));
      liftDir = liftDir.length() > 1e-9 ? liftDir.normalized() : normal;
      if (horizontal) {
        forceSurface = forceSurface.add(liftDir.scale(lift));
        totalLift += lift;
      } else {
        // Positive beta/rudder pushes the tail left (force -Y).
        forceSurface = forceSurface.add(liftDir.scale(-lift));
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
    forceBodyX += forceSurface.x;
    forceBodyY += forceSurface.y;
    forceBodyZ += forceSurface.z;
    // Moment = r x F in body coordinates.
    momentBodyX += ry * forceSurface.z - rz * forceSurface.y;
    momentBodyY += rz * forceSurface.x - rx * forceSurface.z;
    momentBodyZ += rx * forceSurface.y - ry * forceSurface.x;
  }

  const surfaceForceWorld = forward.scale(forceBodyX)
    .add(right.scale(forceBodyY))
    .add(up.scale(forceBodyZ));
  const glue = geFactor * tables.groundEffectPull * tables.mass * 9.81;
  const force = surfaceForceWorld.add(thrustVec)
    .add(new Vec3(0.0, 0.0, -glue));
  // Ground effect also pushes the nose down near the ground.
  momentBodyY += qDyn * tables.wingArea * tables.chord
    * tables.groundEffectPitch * geFactor;

  const diag: AeroDiag = {
    airspeed, alpha: alphaBody, beta: betaBody, qDyn,
    liftCoefficient: qDyn > 1e-9 ? totalLift / (qDyn * tables.wingArea) : 0.0,
    lift: totalLift, drag: totalDrag, thrust,
    groundEffect: geFactor,
    surfaces: surfaceDiags,
  };
  return { force, moment: new Vec3(momentBodyX, momentBodyY, momentBodyZ), diag };
}

/** World-frame aerodynamic + propulsion force. Returns force and diagnostics. */
export function aeroForce(velocity: Vec3, forward: Vec3, right: Vec3, up: Vec3,
                          servos: SurfacePositions, tables: AeroTables,
                          rho: number = RHO_SEA_LEVEL,
                          agl: number = Number.POSITIVE_INFINITY):
    { force: Vec3; diag: AeroDiag } {
  const evaluated = evaluateAero(velocity, forward, right, up, servos,
    tables, rho, agl);
  return { force: evaluated.force, diag: evaluated.diag };
}

/** Legacy body-frame aerodynamic moment WITHOUT damping (retained for
 *  diagnostic tools; the rigid body uses distributed surface moments). */
export function controlStabilityMoment(alpha: number, beta: number,
                                       servos: SurfacePositions,
                                       tables: AeroTables, qDyn: number): Vec3 {
  const aileron = servos.positions[0];
  const elevator = servos.positions[1];
  const rudder = servos.positions[2];
  const momentAlpha = Math.max(-2.0 * tables.alphaStall,
                               Math.min(2.0 * tables.alphaStall, alpha));
  const momentBeta = Math.max(-tables.alphaStall,
                              Math.min(tables.alphaStall, beta));
  const refMoment = qDyn * tables.wingArea * tables.chord;
  const refRoll = qDyn * tables.wingArea * tables.wingspan;
  const cx = refRoll * (-tables.clDa * aileron);
  const cy = refMoment * (tables.cm0 + tables.cmAlpha * momentAlpha
                          - tables.cmDe * elevator);
  const cz = refMoment * (tables.cnDr * rudder + tables.cnBeta * momentBeta);
  return new Vec3(cx, cy, cz);
}

/** Per-axis linear damping slopes (1/s) for implicit integration. */
export function dampingSlopePerAxis(qDyn: number, airspeed: number,
                                    tables: AeroTables,
                                    rho: number = RHO_SEA_LEVEL):
    [number, number, number] {
  const refMoment = tables.chord;
  const refRoll = tables.wingspan;
  if (airspeed < 0.5) {
    return [0.05, 0.05, 0.05];
  }
  const denom = 2.0 * airspeed;
  const kx = qDyn * tables.wingArea * refRoll * refRoll * tables.clP
    / denom / tables.inertiaX;
  const ky = qDyn * tables.wingArea * refMoment * refMoment * tables.cmQ
    / denom / tables.inertiaY;
  const kz = qDyn * tables.wingArea * refMoment * refMoment * tables.cnR
    / denom / tables.inertiaZ;
  return [kx + 0.05, ky + 0.05, kz + 0.05];
}

export { liftCoefficient };
