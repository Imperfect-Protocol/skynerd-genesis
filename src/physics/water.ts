/**
 * Water contact: buoyancy + hydrodynamic drag at the hull contact points.
 * The visual water surface is the z = 0 plane; water presence/depth comes
 * from the shared collision world. Each hull point displaces its own
 * sphere-equivalent volume (rather than an equal share of a fixed total),
 * so partially submerged wingtips/belly/tail carry local buoyancy. The
 * summed C172 hull volumes displace less than MTOW, so a flooded/ditched
 * airframe sinks under its own weight; shallow water uses the shared
 * waterDepthAt column and limits immersion accordingly.
 */
import { Vec3 } from "../core/vec.js";
import type { PointForce } from "./physics-model.js";
import type { HullContactPoint } from "./contact.js";

const G = 9.80665;
/** Fresh-water density, kg/m³. */
const WATER_RHO = 1000.0;
/** Bluff-body drag coefficient for the submerged airframe (~1.2 for a
 *  flat-plate/bluff fuselage cross-section). */
const DRAG_CD = 1.20;
const WATER_SURFACE_Z = 0.0;
/**
 * Fraction of total hull-point displaced volume submerged before the
 * airframe is declared sunk. Model closure: the hull points displace
 * ~0.60 m³ total (~52% of the C172's 1157 kg weight in buoyancy), so the
 * airframe has no positive reserve buoyancy at any immersion; 65% means
 * the cabin/wing-root hull is substantially underwater and the airframe is
 * committed to sinking under its own weight. Derived from submergence,
 * not a timer.
 */
export const WATER_SUNK_SUBMERGED_FRACTION = 0.65;

export interface WaterContactResult {
  readonly pointForces: readonly PointForce[];
  readonly inWater: boolean;
  readonly immersion: number;
  readonly submergedDepth: number;
  /** Fraction of the total hull-point displaced volume underwater. */
  readonly submergedFraction: number;
  /** Total upward hydrostatic force this step, N. */
  readonly buoyancyForce: number;
}

export class WaterContact {
  constructor(readonly surfaceZ: number = WATER_SURFACE_Z) {}

  evaluate(
    position: Vec3,
    velocity: Vec3,
    forward: Vec3,
    left: Vec3,
    up: Vec3,
    rates: readonly [number, number, number],
    mass: number,
    hullPoints: readonly HullContactPoint[],
    waterWeightAt: (x: number, y: number) => number,
    waterDepthAt?: (x: number, y: number) => number,
  ): WaterContactResult {
    const omegaWorld = forward.scale(rates[0])
      .add(left.scale(rates[1])).add(up.scale(rates[2]));
    const pointForces: PointForce[] = [];
    let maxImmersion = 0.0;
    let maxDepth = 0.0;
    let submergedCount = 0;
    let displacedVolume = 0.0;
    let totalVolume = 0.0;
    let buoyancyForce = 0.0;
    for (const point of hullPoints) {
      const fullVolume = (4.0 / 3.0) * Math.PI * point.radius ** 3;
      totalVolume += fullVolume;
      const offset = forward.scale(point.positionBody.x)
        .add(left.scale(point.positionBody.y))
        .add(up.scale(point.positionBody.z));
      const worldPoint = position.add(offset);
      const water = waterWeightAt(worldPoint.x, worldPoint.y);
      if (water <= 0.05) {
        continue;
      }
      const columnDepth = waterDepthAt === undefined
        ? Number.POSITIVE_INFINITY
        : Math.max(0.0, waterDepthAt(worldPoint.x, worldPoint.y));
      const sphereBottom = worldPoint.z - point.radius;
      const sphereTop = worldPoint.z + point.radius;
      const waterBottom = this.surfaceZ - columnDepth;
      const depth = Math.max(0.0,
        Math.min(sphereTop, this.surfaceZ)
        - Math.max(sphereBottom, waterBottom));
      if (depth <= 0.0) {
        continue;
      }
      const diameter = Math.max(0.05, point.radius * 2.0);
      const immersion = Math.min(1.0, depth / diameter);
      submergedCount += 1;
      maxImmersion = Math.max(maxImmersion, immersion * water);
      maxDepth = Math.max(maxDepth, depth * water);
      const pointVelocity = velocity.add(omegaWorld.cross(offset));
      const speed = pointVelocity.length();
      const dragArea = Math.PI * point.radius * point.radius;
      const dragMag = 0.5 * WATER_RHO * DRAG_CD * dragArea
        * speed * speed * immersion * water;
      const drag = speed > 1e-6
        ? pointVelocity.scale(-dragMag / speed) : Vec3.zero();
      const volume = fullVolume * immersion * water;
      displacedVolume += volume;
      const pointBuoyancy = WATER_RHO * G * volume;
      buoyancyForce += pointBuoyancy;
      const buoyancy = new Vec3(0.0, 0.0, pointBuoyancy);
      const forceWorld = buoyancy.add(drag);
      const forceBody = new Vec3(
        forceWorld.dot(forward), forceWorld.dot(left), forceWorld.dot(up));
      pointForces.push({
        name: `water_${point.name}`,
        positionBody: point.positionBody,
        forceBody,
      });
    }
    return {
      pointForces,
      inWater: submergedCount > 0,
      immersion: maxImmersion,
      submergedDepth: maxDepth,
      submergedFraction: totalVolume > 0 ? displacedVolume / totalVolume : 0.0,
      buoyancyForce,
    };
  }
}
