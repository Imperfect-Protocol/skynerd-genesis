/**
 * Bog contact: dense viscous mud drag + buoyancy at the hull contact
 * points. Bog is terrain (not water): its surface follows the terrain
 * height and its weight comes from the shared land-use bog texture.
 * The airframe's displaced hull volume cannot support MTOW in mud, so a
 * landing in bog swallows the aircraft.
 */
import { Vec3 } from "../core/vec.js";
import type { PointForce } from "./physics-model.js";
import type { HullContactPoint } from "./contact.js";

const G = 9.80665;
/** Mud density, kg/m³ (~1.6x water for saturated silt/clay). */
const BOG_RHO = 1600.0;
/** Bluff-body drag coefficient in mud (higher than water due to yield). */
const BOG_DRAG_CD = 3.0;
/** Linear viscous drag coefficient, N per (m/s) per unit immersion: dense
 *  mud resists slow motion even when inertial drag is small. */
const BOG_VISCOSITY = 1200.0;
/** Effective mud depth, m: bog surface to firm bottom under the airframe. */
const BOG_DEPTH_M = 2.0;
/**
 * Fraction of total hull-point displaced volume in mud before the airframe
 * is declared sunk. Model closure: mud density gives ~0.83 of weight in
 * full-displacement buoyancy, and the 35% threshold corresponds to the
 * gear/belly hull being buried past the point where wheel/hull support is
 * lost and viscous drag plus weight swallow the aircraft. Derived from
 * hull submergence, not a timer.
 */
export const BOG_SUNK_SUBMERGED_FRACTION = 0.35;

export interface BogContactResult {
  readonly pointForces: readonly PointForce[];
  readonly inBog: boolean;
  readonly immersion: number;
  readonly submergedDepth: number;
  readonly submergedFraction: number;
  readonly buoyancyForce: number;
}

export class BogContact {
  evaluate(
    position: Vec3,
    velocity: Vec3,
    forward: Vec3,
    left: Vec3,
    up: Vec3,
    rates: readonly [number, number, number],
    hullPoints: readonly HullContactPoint[],
    bogWeightAt: (x: number, y: number) => number,
    surfaceHeightAt: (x: number, y: number) => number,
  ): BogContactResult {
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
      const bog = bogWeightAt(worldPoint.x, worldPoint.y);
      if (bog <= 0.05) {
        continue;
      }
      const surfaceZ = surfaceHeightAt(worldPoint.x, worldPoint.y);
      const sphereBottom = worldPoint.z - point.radius;
      const sphereTop = worldPoint.z + point.radius;
      const bogBottom = surfaceZ - BOG_DEPTH_M;
      const depth = Math.max(0.0,
        Math.min(sphereTop, surfaceZ) - Math.max(sphereBottom, bogBottom));
      if (depth <= 0.0) {
        continue;
      }
      const diameter = Math.max(0.05, point.radius * 2.0);
      const immersion = Math.min(1.0, depth / diameter);
      submergedCount += 1;
      maxImmersion = Math.max(maxImmersion, immersion * bog);
      maxDepth = Math.max(maxDepth, depth * bog);
      const pointVelocity = velocity.add(omegaWorld.cross(offset));
      const speed = pointVelocity.length();
      const dragArea = Math.PI * point.radius * point.radius;
      const dragMag = 0.5 * BOG_RHO * BOG_DRAG_CD * dragArea
        * speed * speed * immersion * bog
        + BOG_VISCOSITY * speed * immersion * bog;
      const drag = speed > 1e-6
        ? pointVelocity.scale(-dragMag / speed) : Vec3.zero();
      const volume = fullVolume * immersion * bog;
      displacedVolume += volume;
      const pointBuoyancy = BOG_RHO * G * volume;
      buoyancyForce += pointBuoyancy;
      const forceWorld = new Vec3(0.0, 0.0, pointBuoyancy).add(drag);
      const forceBody = new Vec3(
        forceWorld.dot(forward), forceWorld.dot(left), forceWorld.dot(up));
      pointForces.push({
        name: `bog_${point.name}`,
        positionBody: point.positionBody,
        forceBody,
      });
    }
    return {
      pointForces,
      inBog: submergedCount > 0,
      immersion: maxImmersion,
      submergedDepth: maxDepth,
      submergedFraction: totalVolume > 0 ? displacedVolume / totalVolume : 0.0,
      buoyancyForce,
    };
  }
}
