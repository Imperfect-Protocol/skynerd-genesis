/**
 * C172 lifting-surface aerodynamic model.
 *
 * Every aerodynamic load is derived from local air-relative velocity and the
 * orientation/aerodynamic polar of the surface. There are no bank-angle
 * thresholds or control substitutions. Ailerons are represented as deflected
 * panels; the elevator, rudder and wing flaps are hinged flaps on their
 * parent airfoil, so hinge deflection changes section circulation rather than
 * rotating the entire parent chord through the hinge angle.
 *
 * Body axes: right-handed FLU (X forward, Y left, Z up).
 */
import { Vec3 } from "../core/vec.js";
import {
  GustField, STILL_AIR, WIND_REFERENCE_HEIGHT_M, type GustSurface,
} from "./gusts.js";
import { pressureAt, RHO_SEA_LEVEL } from "./atmosphere.js";
import type { PointForce } from "./physics-model.js";
import { engineThrottleFromInput } from "./surfaces.js";

export { RHO_SEA_LEVEL } from "./atmosphere.js";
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

// C172S elevator travel, relative to the fixed stabilizer.
// Positive geometric deflection is elevator UP in this model's FLU convention.
const ELEVATOR_MIN_DEFLECTION = -23.0 * Math.PI / 180.0;
const ELEVATOR_MAX_DEFLECTION =  28.0 * Math.PI / 180.0;
/** Above this stall fraction an aileron panel is treated as separated, so
 *  the attached wing-section lift scaling is disabled. */
const AILERON_ATTACHED_STALL_LIMIT = 0.9;

// Cessna 172 elevator increments from the public PyFME C172 DATCOM model
// (Roskam / USAF Digital DATCOM estimation; not manufacturer flight-test data).
// DATCOM uses positive trailing-edge-down deflection and conventional
// nose-up-positive Cm. Our servo uses positive elevator-UP, so the lookup
// coordinate is the negative of our physical hinge deflection.
const DATCOM_ELEVATOR_DELTA_DEG = [-26, -20, -10, -5, 0, 7.5, 15, 22.5, 28] as const;
const DATCOM_ELEVATOR_CM_DELTA = [
  0.3302, 0.3065, 0.2014, 0.1007, -0.0002, -0.1511, -0.2863, -0.3109, -0.345,
] as const;
// Incremental aircraft CD due to elevator at zero parent-tail incidence.
// It is converted to an equivalent elevator-section coefficient by S/Se.
const DATCOM_ELEVATOR_CD_DELTA_ALPHA0 = [
  0.00846, 0.00738, 0.00338, 0.000931, 0.0, 0.00146, 0.00566, 0.0133, 0.0155,
] as const;

function interpolateLinearExtrapolated(
  xs: readonly number[], ys: readonly number[], x: number,
): number {
  if (xs.length !== ys.length || xs.length < 2) {
    throw new RangeError("Interpolation arrays must have matching lengths >= 2.");
  }
  let i = 0;
  if (x <= xs[0]!) i = 0;
  else if (x >= xs[xs.length - 1]!) i = xs.length - 2;
  else {
    while (i < xs.length - 2 && x > xs[i + 1]!) i++;
  }
  const x0 = xs[i]!;
  const x1 = xs[i + 1]!;
  const y0 = ys[i]!;
  const y1 = ys[i + 1]!;
  return y0 + (y1 - y0) * ((x - x0) / (x1 - x0));
}

export class AeroTables {
  readonly mass = 1157.0;
  readonly wingArea = 16.17;
  readonly wingspan = 11.0;
  /** C172-family wing dihedral estimate; 1.5 deg mean from published 172 geometry. */
  readonly wingDihedral = 1.5 * Math.PI / 180.0;
  readonly aileronArea = 0.85;
  readonly tailplaneArea = 2.00;
  readonly elevatorArea = 1.35;
  readonly finArea = 1.04;
  readonly rudderArea = 0.90;
  readonly verticalTailArea = 1.73;

  readonly inertiaX = 2424.2;
  readonly inertiaY = 2427.3;
  readonly inertiaZ = 4372.5;
  /** Signed off-diagonal inertia-tensor entries [Ixy, Ixz, Iyz], kg m². */
  readonly inertiaProducts: readonly [number, number, number] = [0.0, -161.15, 0.0];

  // C172S clean wing (NACA 2412): CLmax ~1.50 at 17 deg geometric stall
  // gives the POH clean stall of ~53 KCAS (~61.8 mph) at 2550 lb; full
  // flaps (30 deg) reach ~48 KCAS via the 0.33 incremental CL capacity.
  readonly cl0 = 0.30;
  readonly clAlpha = 5.0;
  readonly alphaStall = 0.2967;
  readonly clMin = -1.0;
  readonly clMax = 1.50;
  /** Tail/fin section CL envelope (baseline C172 value). */
  readonly tailClMax = 1.50;
  /** Post-stall lift-loss transition width (~4.6 deg of AoA) for the
   *  NACA 2412 wing. Section data shows an abrupt leading-edge stall: the
   *  attached polar breaks at ~17 deg and the separated section sheds most
   *  of its lift within the next ~5 deg; 0.08 rad is the calibrated
   *  transition width for that break. */
  readonly stallLossRangeRad = 0.08;
  /** Maximum fraction of attached lift lost after full separation. NACA
   *  2412 post-stall data retains a small residual normal force (flat-plate
   *  separated flow rather than zero lift); 0.85 leaves 15% attached lift,
   *  matching the observed sharp C172 wing break. */
  readonly wingStallMaxLoss = 0.85;
  readonly aileronAoaEffectiveness = 0.80;
  /** C172 aileron chord as a fraction of the outer wing chord. */
  readonly aileronChordFraction = 0.25;
  /** Fraction of a surface's p/r rate-damping force lost at full
   *  separation. Model closure: separated-flow normal-force slope falls to
   *  ~35% of the attached NACA 2412 slope (flat-plate limit). Applied per
   *  surface from that surface's own kinematic stall fraction; the local
   *  flow angle used for stall diagnostics is never scaled. */
  readonly separatedDampingReduction = 0.65;
  /** Effective lift multiplier for the deflection-dependent part of an
   *  aileron panel's lift. A deflected aileron changes the lift of the wing
   *  section over its span (area aileronArea / aileronChordFraction), not
   *  only the small aileron surface; thin-airfoil plain-flap theory gives
   *  the ratio dCl/dδ / (E · clAlpha). The neutral (zero-deflection) panel
   *  lift is unchanged so trim and wing loading stay continuous. */
  readonly aileronLiftScale: number;

  readonly cd0 = 0.065;
  readonly kInduced = 0.0545;
  readonly cdAlpha = 0.22;
  readonly cdControl = 0.20;
  readonly cdStall = 0.85;
  /**
   * Total section-CL envelope for the tailplane with the elevator deflected.
   * A plain-flapped symmetric tail airfoil reaches roughly clean CLmax plus
   * the plain-flap increment; beyond this the section is fully separated and
   * produces no further lift, so the DATCOM increment must not push past it.
   */
  readonly tailFlappedClLimit = 1.8;
  /** Vortex-core radius used to regularize the finite-filament Biot-Savart field. */
  readonly wingWakeCoreRadius = 0.12;

  // Reference derivatives. Sign convention here is body FLU: +My is nose-down,
  // so a conventional nose-up-positive C172 coefficient Cm enters negated.
  // Published C172 estimates (Roskam/DATCOM): Cm0 ~ +0.05, Cm_alpha ~ -0.9.
  // With the DATCOM elevator active (slope ~1.15/rad), the static margin must
  // match it or a normal pull demands alpha far past stall.
  readonly cm0 = -0.05;
  readonly cmAlpha = 0.9;
  /** DATCOM centre slope (dCm/ddelta_e); feeds the school stick feedforward. */
  readonly cmDe = 1.155;
  /**
   * C172 pitch-rate damping reference. Published C172 estimates put Cmq
   * around -12 per rad (conventional nose-up-positive convention, same sign
   * as this model's FLU convention); the local geometric tail flow supplies
   * part of the damping and this floor tops it up.
   */
  readonly cmQ = -12.4;
  readonly clDa = 0.15;
  /** C172 DATCOM roll-rate reference near alpha=0; local geometry is retained as the active model. */
  readonly clP = -0.4595;
  readonly cnDr = 0.50;
  readonly cnBeta = 0.12;
  /** C172 DATCOM yaw-rate reference near alpha=0; local geometry is retained as the active model. */
  readonly cnR = -0.0275;
  readonly cyBeta = 0.15;
  /** Fin/rudder section slope stays at the baseline C172 value; the wing
   *  slope is the high-lift trainer value above. */
  readonly finClAlpha = 5.0;
  /** Thin-airfoil plain-flap lift effectiveness for the rudder hinged on
   *  the fin, per radian of rudder deflection. */
  readonly rudderControlClPerRad = 2.0 * (
    Math.acos(1.0 - 2.0 * (this.rudderArea / (this.finArea + this.rudderArea)))
    + 2.0 * Math.sqrt((this.rudderArea / (this.finArea + this.rudderArea))
      * (1.0 - this.rudderArea / (this.finArea + this.rudderArea))));

  readonly thrustMax = 2600.0;
  readonly propFalloffSpeed = 88.0;
  readonly propFloor = 0.25;
  readonly thrustPosition: Vec3Tuple = [1.4, 0.0, -0.15];

  readonly tailLever: number;
  readonly liftingSurfaces: readonly LiftingSurfaceSpec[];
  /** Approximate C172 wing-flap planform area per side, m². */
  readonly flapArea = 1.35;
  /** Flap chord as a fraction of the wing chord. */
  readonly flapChordFraction = 0.30;
  /** Incremental flap section lift slope, per radian of trailing-edge-down
   *  deflection. Thin-airfoil plain-flap relation
   *  dCl/dδ = 2(acos(1 - 2E) + 2√(E(1 - E))). */
  readonly flapControlClPerRad = 2.0 * (
    Math.acos(1.0 - 2.0 * this.flapChordFraction)
    + 2.0 * Math.sqrt(this.flapChordFraction * (1.0 - this.flapChordFraction)));
  /** Certified C172S full-flap stop, radians. */
  readonly flapMaxDeflectionRad = 30.0 * Math.PI / 180.0;
  /** Additional flapped-section CL capacity at full deflection: POH 30 deg
   *  flap stall 48 KCAS vs clean 53 KCAS gives CLmax ~1.83 (+0.33). */
  readonly flapMaxClGain = 0.33;
  /** Incremental flap section drag coefficient at full deflection. */
  readonly cdFlap = 0.90;

  constructor() {
    const chord = this.chord;
    this.tailLever = 2.5 * chord;
    const wingPanelY = this.wingspan * 0.22;
    const aileronY = this.wingspan * 0.36;
    const fullWingPanelArea = this.wingArea * 0.5 - this.aileronArea;
    const flapY = this.wingspan * 0.18;
    const flapZ = flapY * Math.tan(this.wingDihedral);
    // Whole wing per side is wing + aileron + flap; the clean wing panel
    // carries only the remaining area. Place its station so the area-weighted
    // wing+flap centroid stays at the original whole-wing station. All wing
    // panels act on the wing quarter-chord line (x = 0): hinge deflection is a
    // section-circulation increment, not a force applied at the trailing edge.
    const wingPanelArea = fullWingPanelArea - this.flapArea;
    const wingPanelYNew = (fullWingPanelArea * wingPanelY
      - this.flapArea * flapY) / wingPanelArea;
    const wingPanelZNew = wingPanelYNew * Math.tan(this.wingDihedral);
    const stabilizerArea = this.tailplaneArea - this.elevatorArea;
    const aileronSectionClPerRad = 2.0 * (
      Math.acos(1.0 - 2.0 * this.aileronChordFraction)
      + 2.0 * Math.sqrt(this.aileronChordFraction
        * (1.0 - this.aileronChordFraction)));
    this.aileronLiftScale = aileronSectionClPerRad
      / (this.aileronChordFraction * this.clAlpha);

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
    const finClAlpha = this.finClAlpha;

    const hChord: Vec3Tuple = [1, 0, 0];
    // The C172 wing has a small positive dihedral. Apply it to both span
    // directions and normals so sideslip changes each wing's incidence from
    // its actual orientation instead of an injected Cl_beta correction.
    const dihedralSin = Math.sin(this.wingDihedral);
    const dihedralCos = Math.cos(this.wingDihedral);
    const leftWingSpan: Vec3Tuple = [0, dihedralCos, dihedralSin];
    const leftWingNormal: Vec3Tuple = [0, -dihedralSin, dihedralCos];
    // Keep each local (chord, span, normal) frame right-handed with an
    // upward normal. The right-wing span basis points inboard/down (opposite
    // the physical outboard direction); this preserves the mirrored dihedral
    // geometry without mirroring the aileron hinge rotation a second time.
    const rightWingSpan: Vec3Tuple = [0, dihedralCos, -dihedralSin];
    const rightWingNormal: Vec3Tuple = [0, dihedralSin, dihedralCos];
    const hSpan: Vec3Tuple = [0, 1, 0];
    const hNormal: Vec3Tuple = [0, 0, 1];
    const vChord: Vec3Tuple = [1, 0, 0];
    const vSpan: Vec3Tuple = [0, 0, 1];
    const vNormal: Vec3Tuple = [0, 1, 0];

    this.liftingSurfaces = [
      {
        name: "left_wing", diagnosticName: "left_wing", kind: "horizontal",
        area: wingPanelArea,
        position: [0, wingPanelYNew, wingPanelZNew],
        chordDirection: hChord, spanDirection: leftWingSpan, normalDirection: leftWingNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "none", controlSign: 0, controlEffectiveness: 0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "left_aileron", diagnosticName: "left_aileron", kind: "horizontal",
        area: this.aileronArea,
        position: [0, aileronY, aileronY * Math.tan(this.wingDihedral)],
        chordDirection: hChord, spanDirection: leftWingSpan, normalDirection: leftWingNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "aileron", controlSign: -1,
        controlEffectiveness: this.aileronAoaEffectiveness,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_wing", diagnosticName: "right_wing", kind: "horizontal",
        area: wingPanelArea,
        position: [0, -wingPanelYNew, wingPanelZNew],
        chordDirection: hChord, spanDirection: rightWingSpan, normalDirection: rightWingNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "none", controlSign: 0, controlEffectiveness: 0,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_aileron", diagnosticName: "right_aileron", kind: "horizontal",
        area: this.aileronArea,
        position: [0, -aileronY, aileronY * Math.tan(this.wingDihedral)],
        chordDirection: hChord, spanDirection: rightWingSpan, normalDirection: rightWingNormal,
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
        controlClPerRad: this.rudderControlClPerRad,
        cd0: 0.018, kInduced: this.kInduced * 0.5,
        cdAlpha: this.cdAlpha * 0.25,
      },
      {
        name: "left_flap", diagnosticName: "left_flap", gustSurface: "left_wing",
        kind: "horizontal",
        area: this.flapArea, position: [0, flapY, flapZ],
        chordDirection: hChord, spanDirection: leftWingSpan,
        normalDirection: leftWingNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "flap", controlSign: 1, controlEffectiveness: 1.0,
        controlClPerRad: this.flapControlClPerRad,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
      {
        name: "right_flap", diagnosticName: "right_flap", gustSurface: "right_wing",
        kind: "horizontal",
        area: this.flapArea, position: [0, -flapY, flapZ],
        chordDirection: hChord, spanDirection: rightWingSpan,
        normalDirection: rightWingNormal,
        cl0: this.cl0, clAlpha: this.clAlpha, alphaZero: 0,
        control: "flap", controlSign: 1, controlEffectiveness: 1.0,
        controlClPerRad: this.flapControlClPerRad,
        cd0: this.cd0, kInduced: this.kInduced, cdAlpha: this.cdAlpha,
      },
    ];
  }

  get chord(): number { return this.wingArea / this.wingspan; }
  criticalAoa(_airspeed: number): number { return this.alphaStall; }
}

export type LiftingSurfaceName = GustSurface | "left_flap" | "right_flap";

export interface LiftingSurfaceSpec {
  readonly name: LiftingSurfaceName;
  /** Gust/local-air slot; flaps sample their parent wing's airflow slot. */
  readonly gustSurface?: GustSurface;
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
  readonly control: "aileron" | "elevator" | "rudder" | "flap" | "none";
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
  /** DATCOM-equivalent whole-aircraft Cm increment from elevator deflection. */
  readonly controlDeltaCm: number;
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
  readonly flapStall: boolean;
  readonly wingLoss: number;
  readonly aileronLoss: number;
  readonly flapLoss: number;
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
  /** Local air density and static pressure used this evaluation. */
  readonly airDensity: number;
  readonly staticPressurePa: number;
  liftCoefficient: number;
  lift: number;
  drag: number;
  thrust: number;
  /** Mean image-wake induced-flow speed divided by freestream speed (dimensionless). */
  groundEffect: number;
  /** Mean world-frame induced velocity from the reflected wing wake. */
  readonly groundInducedVelocity?: Vec3;
  /** Residual pitch-rate damping moment added at the elevator force station (N m). */
  readonly pitchRateDampingMoment?: number;
  /** Effective total Cmq after matching the C172 DATCOM reference (dimensionless). */
  readonly effectiveCmq?: number;
  readonly surfaces: readonly SurfaceAeroDiag[];
  /** Actual flap deflection used by this evaluation, radians. */
  readonly flapPositionRad: number;
}

export interface SurfacePositions {
  positions: ArrayLike<number>;
  /** Actual wing-flap deflection, radians (optional; 0 when omitted). */
  flapRad?: number;
}
export interface AeroEvaluation {
  readonly force: Vec3;
  readonly moment: Vec3;
  /** Nine unique aerodynamic force stations, followed by thrust and CG. */
  readonly pointForces: readonly PointForce[];
  readonly diag: AeroDiag;
}

export function liftCoefficient(alpha: number, tables: AeroTables): number {
  return clamp(tables.cl0 + tables.clAlpha * alpha, tables.clMin, tables.clMax);
}

function diagnosticNameIsWing(spec: LiftingSurfaceSpec): boolean {
  const name = spec.diagnosticName ?? spec.name;
  return name === "left_wing" || name === "right_wing"
    || name === "left_aileron" || name === "right_aileron"
    || name === "left_flap" || name === "right_flap";
}

function attachedLiftCoefficient(spec: LiftingSurfaceSpec, alpha: number,
                                 tables: AeroTables): number {
  const linear = spec.cl0 + spec.clAlpha * alpha;
  if (diagnosticNameIsWing(spec)) {
    return clamp(linear, tables.clMin, tables.clMax);
  }
  return clamp(linear, tables.clMin, tables.tailClMax);
}

function wakeLiftCoefficient(spec: LiftingSurfaceSpec, alpha: number,
                             tables: AeroTables): number {
  return clamp(spec.cl0 + spec.clAlpha * alpha,
    tables.clMin, tables.tailClMax);
}

function gustSurfaceOf(spec: LiftingSurfaceSpec): GustSurface {
  return spec.gustSurface ?? spec.name as GustSurface;
}

function clampedFlapRad(servos: SurfacePositions, tables: AeroTables): number {
  const requested = servos.flapRad ?? 0.0;
  return Number.isFinite(requested)
    ? clamp(requested, 0.0, tables.flapMaxDeflectionRad) : 0.0;
}

function flapClLimit(controlDeflection: number, tables: AeroTables): number {
  const fraction = clamp(controlDeflection / tables.flapMaxDeflectionRad, 0.0, 1.0);
  return tables.clMax + tables.flapMaxClGain * fraction;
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
  /** Internal guard for the zero-pitch-rate reference evaluation. */
  applyPitchRateDampingCorrection: boolean = true,
  engineOn: boolean = true,
): AeroEvaluation {
  const bodyAgl = Number.isFinite(agl)
    ? Math.max(0.0, agl) : WIND_REFERENCE_HEIGHT_M;
  const globalGust = gustField === null
    ? STILL_AIR : gustField.sample(time, bodyAgl);
  const wind = globalGust.wind;
  const velocityX = velocity.dot(forward);
  const velocityY = velocity.dot(left);
  const velocityZ = velocity.dot(up);
  const vx = velocityX - wind.dot(forward);
  const vy = velocityY - wind.dot(left);
  const vz = velocityZ - wind.dot(up);
  const airspeed = Math.hypot(vx, vy, vz);
  const alphaBody = airspeed > 0.5 ? Math.atan2(-vz, vx) : 0.0;
  const betaBody = airspeed > 0.5
    ? Math.atan2(-vy, Math.hypot(vx, vz)) : 0.0;
  const qDyn = 0.5 * rho * airspeed * airspeed;
  const [p, q, r] = rates;
  const flapRad = clampedFlapRad(servos, tables);

  // Estimate total wing circulation using the same local airflow/surface-frame
  // calculation as the force pass, but without its own wake. This avoids deriving
  // circulation from a body/global AoA when the wing is sideslipping, rotating,
  // gusting or banked.
  const wakeEnabled = airspeed > 0.5;
  const groundEnabled = Number.isFinite(agl) && agl > 0.0 && wakeEnabled;
  const groundZ = groundEnabled ? bodyPosition.z - agl : Number.NaN;
  let estimatedWingLift = 0.0;
  let maxWingStallFraction = 0.0;
  const wingStallFraction = new Map<string, number>();
  for (const spec of tables.liftingSurfaces) {
    const name = spec.diagnosticName ?? spec.name;
    if (!diagnosticNameIsWing(spec)) continue;
    const position = vec(spec.position);
    const worldPosition = bodyPosition.add(forward.scale(position.x))
      .add(left.scale(position.y)).add(up.scale(position.z));
    const localAir = gustField === null
      ? { wind: Vec3.zero(), alphaBias: 0.0 }
      : gustField.localAir(worldPosition, time, gustSurfaceOf(spec),
        Number.isFinite(groundZ) ? Math.max(0.0, worldPosition.z - groundZ)
          : bodyAgl);
    const localV = new Vec3(
      velocityX + q * position.z - r * position.y
        - localAir.wind.dot(forward),
      velocityY + r * position.x - p * position.z
        - localAir.wind.dot(left),
      velocityZ + p * position.y - q * position.x
        - localAir.wind.dot(up),
    );
    const localSpeed = localV.length();
    if (localSpeed <= 0.05) continue;
    const span = vec(spec.spanDirection).normalized();
    const isFlap = spec.control === "flap";
    const controlPosition = spec.control === "aileron" ? (servos.positions[0] ?? 0.0)
      : isFlap ? flapRad : 0.0;
    const deflection = spec.controlSign * spec.controlEffectiveness * controlPosition;
    const chord = isFlap ? vec(spec.chordDirection).normalized()
      : rotateAroundAxis(vec(spec.chordDirection), span, deflection).normalized();
    const normal = isFlap ? vec(spec.normalDirection).normalized()
      : rotateAroundAxis(vec(spec.normalDirection), span, deflection).normalized();
    const flow = localV.scale(1.0 / localSpeed);
    const inPlane = flow.sub(span.scale(flow.dot(span)));
    const chordFlow = inPlane.length() > 1e-9 ? inPlane.normalized() : chord;
    const alpha = Math.atan2(-chordFlow.dot(normal), chordFlow.dot(chord));
    const effectiveAlpha = alpha - spec.alphaZero;
    const excess = Math.max(0.0, Math.abs(effectiveAlpha) - tables.criticalAoa(localSpeed));
    const stallFraction = clamp(excess / tables.stallLossRangeRad, 0.0, 1.0);
    wingStallFraction.set(name, stallFraction);
    maxWingStallFraction = Math.max(maxWingStallFraction, stallFraction);
    const parentCl = wakeLiftCoefficient(spec, effectiveAlpha, tables);
    const flapDeltaCl = isFlap ? (spec.controlClPerRad ?? 0.0) * deflection : 0.0;
    const cl = isFlap
      ? clamp(parentCl + flapDeltaCl, tables.clMin, flapClLimit(deflection, tables))
      : parentCl;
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

  const power = engineOn
    ? engineThrottleFromInput(servos.positions[3] ?? 0.0) : 0.0;
  const propFalloff = Math.max(tables.propFloor,
    1.0 - (airspeed / tables.propFalloffSpeed) ** 2);
  const densityRatio = Math.max(0.0, rho / RHO_SEA_LEVEL);
  const thrust = engineOn
    ? power * tables.thrustMax * propFalloff * densityRatio : 0.0;

  const forceStations = new Map<string, { position: Vec3; force: Vec3 }>();
  const surfaces: SurfaceAeroDiag[] = [];
  let totalLift = 0.0;
  let totalDrag = 0.0;
  let totalMoment = Vec3.zero();
  let elevatorLiftDirectionBody = new Vec3(0.0, 0.0, 1.0);
  let elevatorPositionBody = new Vec3(-tables.tailLever - 0.15, 0.0, 0.0);
  let tailAttachedFactor = 1.0;
  let elevatorCmDelta = 0.0;
  let pitchRateDampingMoment = 0.0;
  let effectiveCmq = 0.0;

  for (const spec of tables.liftingSurfaces) {
    const position = vec(spec.position);
    const worldPosition = bodyPosition
      .add(forward.scale(position.x))
      .add(left.scale(position.y))
      .add(up.scale(position.z));
    const localAir = gustField === null
      ? { wind: Vec3.zero(), alphaBias: 0.0 }
      : gustField.localAir(worldPosition, time, gustSurfaceOf(spec),
        Number.isFinite(groundZ) ? Math.max(0.0, worldPosition.z - groundZ)
          : bodyAgl);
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
    const controlPosition = spec.control === "aileron" ? (servos.positions[0] ?? 0.0)
      : spec.control === "elevator" ? (servos.positions[1] ?? 0.0)
        : spec.control === "rudder" ? (servos.positions[2] ?? 0.0)
          : spec.control === "flap" ? flapRad : 0.0;
    const requestedDeflection = spec.controlSign
      * spec.controlEffectiveness * controlPosition;
    // Mechanical travel stops are physical geometry, not an aerodynamic hack.
    // Do not rotate the C172 elevator beyond its certified hinge travel.
    const controlDeflection = spec.control === "elevator"
      ? clamp(requestedDeflection, ELEVATOR_MIN_DEFLECTION, ELEVATOR_MAX_DEFLECTION)
      : requestedDeflection;

    const span = vec(spec.spanDirection).normalized();
    const isElevator = spec.control === "elevator";
    const isFlap = spec.control === "flap";
    const isRudder = spec.control === "rudder";
    // Ailerons are represented as their own deflected panels. The elevator,
    // rudder and wing flaps are hinged flaps on their parent airfoil: hinge
    // deflection changes section circulation rather than rotating the whole
    // parent chord. Keep the parent reference frame for local AoA/stall.
    const chord = isElevator || isFlap || isRudder
      ? vec(spec.chordDirection).normalized()
      : rotateAroundAxis(vec(spec.chordDirection), span, controlDeflection).normalized();
    const normal = isElevator || isFlap || isRudder
      ? vec(spec.normalDirection).normalized()
      : rotateAroundAxis(vec(spec.normalDirection), span, controlDeflection).normalized();

    const localV = new Vec3(
      velocityX + q * position.z - r * position.y
        - localAir.wind.dot(forward) - inducedWorld.dot(forward),
      velocityY + r * position.x - p * position.z
        - localAir.wind.dot(left) - inducedWorld.dot(left),
      velocityZ + p * position.y - q * position.x
        - localAir.wind.dot(up) - inducedWorld.dot(up),
    );
    const localSpeed = localV.length();
    const criticalAlpha = tables.criticalAoa(localSpeed);
    const flowDirection = localSpeed > 1e-9
      ? localV.scale(1.0 / localSpeed) : new Vec3(1.0, 0.0, 0.0);
    const inPlaneFlow = flowDirection.sub(span.scale(flowDirection.dot(span)));
    const planeLength = inPlaneFlow.length();
    const chordwiseFlow = planeLength > 1e-9
      ? inPlaneFlow.scale(1.0 / planeLength) : chord;
    const alpha = localSpeed > 0.05
      ? Math.atan2(-chordwiseFlow.dot(normal), chordwiseFlow.dot(chord)) : 0.0;

    // Hinged surface loads use the parent-section circulation increment above,
    // but the plotted local AoA is the airfoil angle seen by the deflected
    // chord. Positive flap deflection is trailing-edge-down (negative rotation
    // about the span axis); positive elevator deflection is trailing-edge-up.
    const hingeRotation = isFlap ? -controlDeflection
      : isElevator || isRudder ? controlDeflection : 0.0;
    const hingedChord = isFlap || isElevator || isRudder
      ? rotateAroundAxis(vec(spec.chordDirection), span, hingeRotation)
        .normalized()
      : chord;
    const hingedNormal = isFlap || isElevator || isRudder
      ? rotateAroundAxis(vec(spec.normalDirection), span, hingeRotation)
        .normalized()
      : normal;
    const surfaceAlpha = (isFlap || isElevator || isRudder)
        && Math.abs(controlDeflection) > 1e-12 && localSpeed > 0.05
      ? Math.atan2(-chordwiseFlow.dot(hingedNormal),
          chordwiseFlow.dot(hingedChord))
      : alpha;
    // alphaZero is the zero-lift incidence of the fixed parent surface.
    // Aileron deflection is represented solely by its deflected panel's own
    // lift/drag/stall polar (no parent-wing incidence injection).
    const diagnosticName = spec.diagnosticName ?? spec.name;
    const effectiveAlpha = alpha - spec.alphaZero;
    // A hinged elevator changes the tail section's circulation. The calibrated
    // flap increment is applied to CL; it is NOT misinterpreted as rotating the
    // complete tail chord by the full mechanical hinge angle.
    // Convert the C172 DATCOM aircraft pitching-moment increment into an
    // equivalent elevator-section CL increment at the physical elevator arm:
    //   dMy = -q S c dCm = arm * q Se * dCL_e
    // Positive servo command is elevator-up, opposite DATCOM's positive-down
    // hinge convention. Extrapolation from -26 to the C172S -28 deg stop is small.
    const datcomDeflectionDeg = -controlDeflection * 180.0 / Math.PI;
    elevatorCmDelta = isElevator
      ? interpolateLinearExtrapolated(
          DATCOM_ELEVATOR_DELTA_DEG,
          DATCOM_ELEVATOR_CM_DELTA,
          datcomDeflectionDeg,
        ) - DATCOM_ELEVATOR_CM_DELTA[4]!
      : 0.0;
    const elevatorArm = Math.max(1e-6, Math.abs(position.x));
    const controlDeltaCl = isElevator
      ? -elevatorCmDelta * tables.wingArea * tables.chord
        / (spec.area * elevatorArm)
      : isFlap || isRudder
        ? (spec.controlClPerRad ?? 0.0) * controlDeflection : 0.0;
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

    // The kinematic local flow above sets the true stall state/diagnostics.
    // A separated surface generates less incremental normal force for the
    // same p/r rotation, so scale only the rotational part of the flow used
    // to compute the force. Wing surfaces use their own local stall
    // fraction; tail/fin surfaces also lose damping when the wing wake is
    // separated over them (wake blanking), derived from the wing stall state.
    const wakeBlankedStall = diagnosticNameIsWing(spec)
      ? stallFraction : Math.max(stallFraction, maxWingStallFraction);
    const dampingScale = 1.0
      - tables.separatedDampingReduction * wakeBlankedStall;
    const forceLocalV = dampingScale < 1.0
      ? new Vec3(
          velocityX + q * position.z - dampingScale * r * position.y
            - localAir.wind.dot(forward) - inducedWorld.dot(forward),
          velocityY + dampingScale * r * position.x
            - dampingScale * p * position.z
            - localAir.wind.dot(left) - inducedWorld.dot(left),
          velocityZ + dampingScale * p * position.y - q * position.x
            - localAir.wind.dot(up) - inducedWorld.dot(up),
        )
      : localV;
    const forceSpeed = forceLocalV.length();
    const forceQ = 0.5 * rho * forceSpeed * forceSpeed;
    const forceDirection = forceSpeed > 1e-9
      ? forceLocalV.scale(1.0 / forceSpeed) : new Vec3(1.0, 0.0, 0.0);
    const forceInPlane = forceDirection.sub(
      span.scale(forceDirection.dot(span)));
    const forcePlaneLength = forceInPlane.length();
    const forceChordwiseFlow = forcePlaneLength > 1e-9
      ? forceInPlane.scale(1.0 / forcePlaneLength) : chord;
    const forceAlpha = forceSpeed > 0.05
      ? Math.atan2(-forceChordwiseFlow.dot(normal),
          forceChordwiseFlow.dot(chord)) : 0.0;
    const forceEffectiveAlpha = forceAlpha - spec.alphaZero;
    const forceExcess = Math.max(0.0,
      Math.abs(forceEffectiveAlpha) - tables.criticalAoa(forceSpeed));
    const forceStalled = forceSpeed > 0.05 && forceExcess > 0.0;
    const forceStallFraction = clamp(
      forceExcess / tables.stallLossRangeRad, 0.0, 1.0);
    // Wing panels keep the greater of their kinematic and rate-scaled
    // separation so a developed spin cannot artificially unstall; tail/fin/
    // rudder forces use the wake-scaled flow so a separated wing wake does
    // not stall the rudder out of recovery authority.
    const appliedStallFraction = diagnosticNameIsWing(spec)
      ? Math.max(forceStallFraction, stallFraction) : forceStallFraction;
    const appliedStalled = appliedStallFraction > 0.0;
    const appliedLiftLoss = tables.wingStallMaxLoss * appliedStallFraction;

    let lift = 0.0;
    let drag = 0.0;
    let forceSurface = Vec3.zero();
    if (forceSpeed > 0.05) {
      // Scale the deflection-dependent part of the aileron's lift to the
      // wing section it cambers while both ailerons are attached; once
      // either aileron separates, the panel's own deflected-chord polar is
      // the honest (loss-limited) model.
      const anyAileronStalled =
        (wingStallFraction.get("left_aileron") ?? 0.0)
          > AILERON_ATTACHED_STALL_LIMIT
        || (wingStallFraction.get("right_aileron") ?? 0.0)
          > AILERON_ATTACHED_STALL_LIMIT;
      const liftEffectiveAlpha = spec.control === "aileron"
        && !anyAileronStalled
        ? (() => {
            const neutralAlpha = Math.atan2(
              -forceChordwiseFlow.dot(vec(spec.normalDirection).normalized()),
              forceChordwiseFlow.dot(vec(spec.chordDirection).normalized()));
            const neutralEffective = neutralAlpha - spec.alphaZero;
            return neutralEffective + tables.aileronLiftScale
              * (forceEffectiveAlpha - neutralEffective);
          })()
        : forceEffectiveAlpha;
      const parentCl = attachedLiftCoefficient(spec, liftEffectiveAlpha, tables);
      // Do not clip the DATCOM flap increment with the parent airfoil's clean
      // CLmin/CLmax, but the flapped section still has a physical CL envelope:
      // past it the tail airfoil is fully separated. Clamp the TOTAL section
      // lift, not the parent term alone.
      const clAttached = isElevator || isRudder
        ? clamp(parentCl + controlDeltaCl,
            -tables.tailFlappedClLimit, tables.tailFlappedClLimit)
        : isFlap
          ? clamp(parentCl + controlDeltaCl,
              tables.clMin, flapClLimit(controlDeflection, tables))
          : parentCl + controlDeltaCl;
      const cl = clAttached * (1.0 - appliedLiftLoss);
      const cdDeltaAircraft = isElevator
        ? interpolateLinearExtrapolated(
            DATCOM_ELEVATOR_DELTA_DEG,
            DATCOM_ELEVATOR_CD_DELTA_ALPHA0,
            -controlDeflection * 180.0 / Math.PI,
          )
        : 0.0;
      const controlDrag = isElevator
        ? cdDeltaAircraft * tables.wingArea / spec.area
        : isFlap
          ? tables.cdFlap * controlDeflection * controlDeflection
          : isRudder || spec.control === "aileron"
            ? tables.cdControl * controlDeflection * controlDeflection
            : 0.0;
      const isWingPlanform = diagnosticNameIsWing(spec);
      let cd = spec.cd0
        + (isWingPlanform ? 0.0 : spec.kInduced * clAttached * clAttached)
        + spec.cdAlpha * Math.abs(forceEffectiveAlpha) + controlDrag;
      if (appliedStalled) cd += tables.cdStall * appliedStallFraction;

      let liftDirection = normal.sub(
        forceChordwiseFlow.scale(normal.dot(forceChordwiseFlow)));
      liftDirection = liftDirection.length() > 1e-9
        ? liftDirection.normalized() : normal;
      if (isElevator) {
        elevatorLiftDirectionBody = liftDirection;
        elevatorPositionBody = position;
      }
      lift = forceQ * spec.area * cl;
      drag = forceQ * spec.area * cd;
      forceSurface = liftDirection.scale(lift)
        .sub(forceDirection.scale(drag));
    }

    const isAileron = spec.control === "aileron";
    const isWing = diagnosticName === "left_wing" || diagnosticName === "right_wing";
    const isTailplane = diagnosticName === "stabilizer" || diagnosticName === "elevator";
    const wingStall = stalled && isWing;
    const aileronStall = stalled && isAileron;
    const flapStall = stalled && isFlap;
    const tailStall = stalled && isTailplane;
    const verticalTailStall = stalled && spec.kind === "vertical";
    if (isTailplane) {
      tailAttachedFactor = Math.min(tailAttachedFactor, 1.0 - appliedLiftLoss);
    }
    surfaces.push({
      name: diagnosticName,
      alpha: surfaceAlpha,
      effectiveAlpha,
      stallEffectiveAlpha,
      controlDeltaCl,
      controlDeltaCm: isElevator ? elevatorCmDelta : 0.0,
      controlDeflection,
      wingAlpha: isWing || isFlap ? alpha : 0.0,
      aileronAlpha: isAileron ? alpha : 0.0,
      criticalAlpha,
      stalled,
      wingStall,
      aileronStall,
      tailStall,
      verticalTailStall,
      flapStall,
      wingLoss: wingStall ? liftLoss : 0.0,
      aileronLoss: aileronStall ? liftLoss : 0.0,
      flapLoss: flapStall ? liftLoss : 0.0,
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

  // The local omega x r airflow already supplies most rate damping. Compare
  // that geometry-derived pitch-rate moment with the C172 DATCOM Cmq estimate
  // and add ONLY the missing residual as a tail-normal force at the elevator
  // station. This avoids double-counting the damping already generated by the
  // lifting surfaces, and lets the residual disappear as the tail stalls.
  if (applyPitchRateDampingCorrection && Math.abs(q) > 1e-5
      && airspeed > 1.0 && qDyn > 1e-6 && tailAttachedFactor > 0.0) {
    const zeroPitchRate: readonly [number, number, number] = [p, 0.0, r];
    const noPitchRate = evaluateAero(
      velocity, forward, left, up, servos, tables, rho, agl,
      zeroPitchRate, gustField, bodyPosition, time, false, engineOn,
    );
    const normalizedPitchRate = q * tables.chord / (2.0 * airspeed);
    const referenceMomentScale = qDyn * tables.wingArea * tables.chord * normalizedPitchRate;
    if (Math.abs(referenceMomentScale) > 1e-9) {
      const geometricCmq = (totalMoment.y - noPitchRate.moment.y) / referenceMomentScale;
      const targetCmq = tables.cmQ * tailAttachedFactor;
      const residualCmq = Math.min(0.0, targetCmq - geometricCmq);
      if (residualCmq < 0.0) {
        const residualMomentY = referenceMomentScale * residualCmq;
        const momentPerNewton = elevatorPositionBody.cross(elevatorLiftDirectionBody).y;
        if (Math.abs(momentPerNewton) > 1e-6) {
          const residualForce = elevatorLiftDirectionBody.scale(
            residualMomentY / momentPerNewton,
          );
          const elevatorStation = forceStations.get("elevator");
          if (elevatorStation) {
            elevatorStation.force = elevatorStation.force.add(residualForce);
            totalMoment = totalMoment.add(elevatorPositionBody.cross(residualForce));

            // Keep the diagnostics consistent with the force actually sent to
            // the integrator: the residual is a local tail-normal aerodynamic
            // force, not an invisible moment added only to the rigid body.
            const dampingLift = residualForce.dot(elevatorLiftDirectionBody);
            totalLift += dampingLift;
            const elevatorDiagIndex = surfaces.findIndex((surface) => surface.name === "elevator");
            if (elevatorDiagIndex >= 0) {
              const elevatorDiag = surfaces[elevatorDiagIndex]!;
              surfaces[elevatorDiagIndex] = {
                ...elevatorDiag,
                lift: elevatorDiag.lift + dampingLift,
                forceBody: elevatorDiag.forceBody.add(residualForce),
              };
            }

            pitchRateDampingMoment = residualMomentY;
            effectiveCmq = geometricCmq + residualCmq;
          }
        }
      } else {
        effectiveCmq = geometricCmq;
      }
    }
  }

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
      airDensity: rho,
      staticPressurePa: pressureAt(bodyPosition.z),
      liftCoefficient: qDyn > 1e-9 ? totalLift / (qDyn * tables.wingArea) : 0.0,
      lift: totalLift, drag: totalDrag, thrust,
      groundEffect: airspeed > 1e-6 && groundVelocityCount > 0
        ? groundVelocityMagnitudeSum / (groundVelocityCount * airspeed) : 0.0,
      groundInducedVelocity: groundVelocityCount > 0
        ? groundVelocitySum.scale(1.0 / groundVelocityCount) : Vec3.zero(),
      pitchRateDampingMoment,
      effectiveCmq,
      surfaces,
      flapPositionRad: flapRad,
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
