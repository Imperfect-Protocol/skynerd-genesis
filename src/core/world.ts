/**
 * World coordinates: gravity, air, terrain, bounds. Ported from the
 * coordinate/model half of `skynerd/physics/world.py` (Genesis Milestone 1).
 *
 * Terrain is flat ground plus optional smooth hills (sum of Gaussians).
 * The raycast half of the Python module belongs to the physics milestone
 * (Genesis Milestone 3) and is intentionally not here yet.
 */
import { GRAVITY, RHO_SEA_LEVEL } from "../physics/aero.js";
import type { CollisionWorld, ObstacleCollider } from "../physics/collision.js";
import { Vec3 } from "./vec.js";

export { RHO_SEA_LEVEL, GRAVITY } from "../physics/aero.js";

/** The airfield's plateau: the runway's flat ground at 95 ft — the
 *  datum the aircraft's 100 ft takeoff altitude stands on (95 ft of
 *  terrain + 5 ft of landing gear). One source of truth: the visual
 *  ground (app/land.ts) carves the very same ellipse. */
export const AIRFIELD = {
  elev: 95.0 / 3.28084,   // 95 ft in metres
  cx: 600.0,              // the ellipse's centre, world x
  rx: 1050.0,             // its semi-axis along x, m
  ry: 420.0,              // its semi-axis along y, m
};

/** The runway, in world metres: the finite 1.7 km lane along +X. One
 *  source of truth shared by the ground texture, the Drone Attack seats,
 *  and Free Flight's runway-landing check. */
export const RUNWAY = {
  near: -250.0, far: 1450.0, half: 15.0, patch: 110.0,
  threshold: 24.0, bar: 3.5, barGap: 2.0,
  dashFrom: 40.0, dash: 30.0, dashGap: 20.0,
} as const;

export function isOnRunway(x: number, y: number): boolean {
  return x >= RUNWAY.near && x <= RUNWAY.far
    && Math.abs(y) <= RUNWAY.half;
}

/** A rectangular paved taxiway in world metres (axis-aligned). Both
 *  connect a runway edge to an apron pad. */
export interface Taxiway {
  readonly id: "threshold" | "midfield";
  readonly x0: number;
  readonly x1: number;
  readonly y0: number;
  readonly y1: number;
  /** The long axis along which the centreline runs. */
  readonly axis: "x" | "y";
}

/** Two shared taxiways: one at the threshold end (north side, x -40..-16,
 *  y 15..95) and one midfield (south side, x 768..792, y -100..-15). */
export const TAXIWAYS: readonly Taxiway[] = [
  { id: "threshold", x0: -40.0, x1: -16.0, y0: 15.0, y1: 95.0, axis: "y" },
  { id: "midfield", x0: 768.0, x1: 792.0, y0: -100.0, y1: -15.0, axis: "y" },
];

/** A rectangular paved apron parking pad in world metres. */
export interface Apron {
  readonly id: "threshold" | "midfield";
  readonly x0: number;
  readonly x1: number;
  readonly y0: number;
  readonly y1: number;
}

/** Two aprons: one north of the threshold taxiway (x -120..80,
 *  y 95..185) and one south of the midfield taxiway (x 700..860,
 *  y -185..-100). Both sit clear of the control tower at (260, -95). */
export const APRONS: readonly Apron[] = [
  { id: "threshold", x0: -120.0, x1: 80.0, y0: 95.0, y1: 185.0 },
  { id: "midfield", x0: 700.0, x1: 860.0, y0: -185.0, y1: -100.0 },
];

function inRect(x: number, y: number, r: {
  x0: number; x1: number; y0: number; y1: number;
}): boolean {
  return x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1;
}

export function isOnTaxiway(x: number, y: number): boolean {
  return TAXIWAYS.some((taxiway) => inRect(x, y, taxiway));
}

export function isOnApron(x: number, y: number): boolean {
  return APRONS.some((apron) => inRect(x, y, apron));
}

/** Any paved surface: runway, taxiway or apron. */
export function isOnPaved(x: number, y: number): boolean {
  return isOnRunway(x, y) || isOnTaxiway(x, y) || isOnApron(x, y);
}

/** A smooth hill: height * exp(-d^2 / (2 sigma^2)) around (centerX, centerY). */
export class Hill {
  readonly centerX: number;
  readonly centerY: number;
  readonly height: number;
  readonly radius: number; // Gaussian sigma, metres

  constructor(centerX: number, centerY: number, height: number, radius: number) {
    this.centerX = centerX;
    this.centerY = centerY;
    this.height = height;
    this.radius = radius;
  }
}

export interface WorldOptions {
  readonly hills?: readonly Hill[];
  readonly gravity?: Vec3;
  readonly rho?: number;
  readonly halfExtent?: number;
  /** Shared visual/physics terrain collision surface (optional). */
  readonly collision?: CollisionWorld;
}

export class World {
  readonly hills: readonly Hill[];
  readonly gravity: Vec3;
  readonly rho: number;
  readonly halfExtent: number;
  private collision: CollisionWorld | null;

  constructor(options: WorldOptions = {}) {
    this.hills = options.hills ?? [];
    this.gravity = options.gravity ?? GRAVITY;
    this.rho = options.rho ?? RHO_SEA_LEVEL;
    this.halfExtent = options.halfExtent ?? 1000.0;
    this.collision = options.collision ?? null;
  }

  /** Attach the shared landscape collision surface (height map, water,
   *  object colliders). Null restores the legacy analytic ground. */
  setCollision(collision: CollisionWorld | null): void {
    this.collision = collision;
  }

  get collisionWorld(): CollisionWorld | null {
    return this.collision;
  }
  /** The terrain's height at (x, y): the airfield's flat plateau at
   *  95 ft inside its ellipse (the runway and its clear zone — exact,
   *  no rim: nothing the aircraft flies reaches the rim's blend), the
   *  smooth hills outside it. */
  terrainHeight(x: number, y: number): number {
    if (this.collision !== null) {
      return this.collision.heightAt(x, y);
    }
    const fx = (x - AIRFIELD.cx) / AIRFIELD.rx;
    const fy = y / AIRFIELD.ry;
    if (fx * fx + fy * fy < 1.0) {
      return AIRFIELD.elev;
    }
    let height = 0.0;
    for (const hill of this.hills) {
      const d2 = (x - hill.centerX) ** 2 + (y - hill.centerY) ** 2;
      height += hill.height * Math.exp(-d2 / (2.0 * hill.radius * hill.radius));
    }
    return height;
  }
  /** Local terrain surface normal at (x, y). */
  terrainNormalAt(x: number, y: number): Vec3 {
    if (this.collision !== null) {
      return this.collision.normalAt(x, y);
    }
    const eps = 0.25;
    const dhdx = (this.terrainHeight(x + eps, y)
      - this.terrainHeight(x - eps, y)) / (2.0 * eps);
    const dhdy = (this.terrainHeight(x, y + eps)
      - this.terrainHeight(x, y - eps)) / (2.0 * eps);
    return new Vec3(-dhdx, -dhdy, 1.0).normalized();
  }

  /** Water weight 0..1 at (x, y) (0 on dry ground / legacy world). */
  waterWeightAt(x: number, y: number): number {
    return this.collision === null ? 0.0
      : this.collision.waterWeightAt(x, y);
  }

  /** Water depth in metres at (x, y) (0 on dry ground / legacy world). */
  waterDepthAt(x: number, y: number): number {
    return this.collision === null ? 0.0
      : this.collision.waterDepthAt(x, y);
  }

  /** Bog weight 0..1 at (x, y) (0 on dry ground / legacy world). */
  bogWeightAt(x: number, y: number): number {
    return this.collision === null ? 0.0
      : this.collision.bogWeightAt?.(x, y) ?? 0.0;
  }

  collidersNear(x0: number, y0: number, x1: number, y1: number,
                out: ObstacleCollider[]): void {
    if (this.collision !== null) {
      this.collision.collidersNear(x0, y0, x1, y1, out);
    }
  }

  isInsideBounds(position: Vec3): boolean {
    return (
      Math.abs(position.x) <= this.halfExtent &&
      Math.abs(position.y) <= this.halfExtent &&
      position.z >= -10.0
    );
  }
}
