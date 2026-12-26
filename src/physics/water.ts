/**
 * Water contact: buoyancy + hydrodynamic drag at the hull contact points.
 * The visual water surface is the z = 0 plane; water presence/depth comes
 * from the shared collision world. Buoyancy is deliberately below aircraft
 * weight so a ditched airframe sinks and settles under real forces.
 */
import { Vec3 } from "../core/vec.js";
import type { PointForce } from "./physics-model.js";
import type { HullContactPoint } from "./contact.js";

const G = 9.80665;
const WATER_RHO = 1000.0;
const BUOYANCY_FRACTION = 0.45;
const DRAG_CD = 1.25;
const DRAG_AREA = 0.55;
const WATER_SURFACE_Z = 0.0;

export interface WaterContactResult {
  readonly pointForces: readonly PointForce[];
  readonly inWater: boolean;
  readonly immersion: number;
  readonly submergedDepth: number;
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
  ): WaterContactResult {
    const omegaWorld = forward.scale(rates[0])
      .add(left.scale(rates[1])).add(up.scale(rates[2]));
    const pointForces: PointForce[] = [];
    let maxImmersion = 0.0;
    let maxDepth = 0.0;
    let submergedCount = 0;
    const share = hullPoints.length > 0
      ? (BUOYANCY_FRACTION * mass * G) / hullPoints.length : 0.0;
    for (const point of hullPoints) {
      const offset = forward.scale(point.positionBody.x)
        .add(left.scale(point.positionBody.y))
        .add(up.scale(point.positionBody.z));
      const worldPoint = position.add(offset);
      const water = waterWeightAt(worldPoint.x, worldPoint.y);
      if (water <= 0.05) {
        continue;
      }
      const bottom = worldPoint.z - point.radius;
      const depth = this.surfaceZ - bottom;
      if (depth <= 0.0) {
        continue;
      }
      const immersion = Math.max(0.0,
        Math.min(1.0, depth / Math.max(0.05, point.radius * 2.0)));
      if (immersion <= 0.0) {
        continue;
      }
      submergedCount += 1;
      maxImmersion = Math.max(maxImmersion, immersion * water);
      maxDepth = Math.max(maxDepth, depth * water);
      const pointVelocity = velocity.add(omegaWorld.cross(offset));
      const speed = pointVelocity.length();
      const dragMag = 0.5 * WATER_RHO * DRAG_CD * DRAG_AREA
        * speed * speed * immersion * water;
      const drag = speed > 1e-6
        ? pointVelocity.scale(-dragMag / speed) : Vec3.zero();
      const buoyancy = new Vec3(0.0, 0.0, share * immersion * water);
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
    };
  }
}
