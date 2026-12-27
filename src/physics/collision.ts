/**
 * Deterministic collision geometry for terrain and landscape objects.
 *
 * Pure data + analytic contact queries: broadphase lives in the world's
 * collider provider, narrowphase is axis-aligned boxes, vertical cylinders
 * and spheres. All contact normals point out of the obstacle / ground and
 * penetration is measured along that normal, ready for the rigid-body
 * contact solver.
 */
import { Vec3 } from "../core/vec.js";

export type ObstacleKind =
  | "tree" | "boulder" | "house" | "tower" | "box" | "sphere" | "cylinder";

export interface BoxObstacle {
  readonly shape: "box";
  readonly id: string;
  readonly kind: ObstacleKind;
  readonly x: number;
  readonly y: number;
  readonly baseZ: number;
  readonly width: number;
  readonly depth: number;
  readonly height: number;
}

export interface SphereObstacle {
  readonly shape: "sphere";
  readonly id: string;
  readonly kind: ObstacleKind;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
}

export interface CylinderObstacle {
  readonly shape: "cylinder";
  readonly id: string;
  readonly kind: ObstacleKind;
  readonly x: number;
  readonly y: number;
  readonly baseZ: number;
  readonly radius: number;
  readonly height: number;
}

export type ObstacleCollider = BoxObstacle | SphereObstacle | CylinderObstacle;

export interface ObstacleContact {
  readonly collider: ObstacleCollider;
  readonly normal: Vec3;
  readonly penetration: number;
  readonly point: Vec3;
}

/** The collision-facing terrain surface: height, normal, water and nearby
 *  objects. Worlds without one keep the legacy analytic ground only. */
export interface CollisionWorld {
  heightAt(x: number, y: number): number;
  normalAt(x: number, y: number): Vec3;
  /** Water weight 0..1 (0 = dry). */
  waterWeightAt(x: number, y: number): number;
  /** Water depth in metres (0 = dry). */
  waterDepthAt(x: number, y: number): number;
  /** Bog weight 0..1 (optional: worlds without bog are dry land). */
  bogWeightAt?(x: number, y: number): number;
  /** Append broadphase candidates whose bounds overlap the query box. */
  collidersNear(x0: number, y0: number, x1: number, y1: number,
                out: ObstacleCollider[]): void;
}

export function boxObstacle(id: string, kind: ObstacleKind, x: number,
                            y: number, baseZ: number, width: number,
                            depth: number, height: number): BoxObstacle {
  return { shape: "box", id, kind, x, y, baseZ, width, depth, height };
}

export function sphereObstacle(id: string, kind: ObstacleKind, x: number,
                               y: number, z: number,
                               radius: number): SphereObstacle {
  return { shape: "sphere", id, kind, x, y, z, radius };
}

export function cylinderObstacle(id: string, kind: ObstacleKind, x: number,
                                 y: number, baseZ: number, radius: number,
                                 height: number): CylinderObstacle {
  return { shape: "cylinder", id, kind, x, y, baseZ, radius, height };
}

function safeUnit(v: Vec3, fallback: Vec3): Vec3 {
  const n = v.length();
  return n > 1e-9 ? v.scale(1.0 / n) : fallback;
}

function boxContact(box: BoxObstacle, point: Vec3,
                    radius: number): ObstacleContact | null {
  const minX = box.x - box.width * 0.5;
  const maxX = box.x + box.width * 0.5;
  const minY = box.y - box.depth * 0.5;
  const maxY = box.y + box.depth * 0.5;
  const minZ = box.baseZ;
  const maxZ = box.baseZ + box.height;
  const inside = point.x >= minX && point.x <= maxX
    && point.y >= minY && point.y <= maxY
    && point.z >= minZ && point.z <= maxZ;
  if (inside) {
    const dxLow = point.x - minX;
    const dxHigh = maxX - point.x;
    const dyLow = point.y - minY;
    const dyHigh = maxY - point.y;
    const dzLow = point.z - minZ;
    const dzHigh = maxZ - point.z;
    const min = Math.min(dxLow, dxHigh, dyLow, dyHigh, dzLow, dzHigh);
    let normal: Vec3;
    let depth: number;
    if (min === dxLow) {
      normal = new Vec3(-1, 0, 0); depth = dxLow;
    } else if (min === dxHigh) {
      normal = new Vec3(1, 0, 0); depth = dxHigh;
    } else if (min === dyLow) {
      normal = new Vec3(0, -1, 0); depth = dyLow;
    } else if (min === dyHigh) {
      normal = new Vec3(0, 1, 0); depth = dyHigh;
    } else if (min === dzLow) {
      normal = new Vec3(0, 0, -1); depth = dzLow;
    } else {
      normal = new Vec3(0, 0, 1); depth = dzHigh;
    }
    return {
      collider: box, normal, penetration: depth + radius,
      point: point.sub(normal.scale(radius)),
    };
  }
  const cx = Math.max(minX, Math.min(maxX, point.x));
  const cy = Math.max(minY, Math.min(maxY, point.y));
  const cz = Math.max(minZ, Math.min(maxZ, point.z));
  const closest = new Vec3(cx, cy, cz);
  const delta = point.sub(closest);
  const distance = delta.length();
  if (distance >= radius) {
    return null;
  }
  const normal = safeUnit(delta, new Vec3(0, 0, 1));
  return {
    collider: box, normal, penetration: radius - distance,
    point: point.sub(normal.scale(radius)),
  };
}

function sphereContact(sphere: SphereObstacle, point: Vec3,
                       radius: number): ObstacleContact | null {
  const delta = point.sub(new Vec3(sphere.x, sphere.y, sphere.z));
  const distance = delta.length();
  const sum = radius + sphere.radius;
  if (distance >= sum) {
    return null;
  }
  const normal = safeUnit(delta, new Vec3(0, 0, 1));
  return {
    collider: sphere, normal, penetration: sum - distance,
    point: point.sub(normal.scale(radius)),
  };
}

function cylinderContact(cylinder: CylinderObstacle, point: Vec3,
                         radius: number): ObstacleContact | null {
  const top = cylinder.baseZ + cylinder.height;
  const dx = point.x - cylinder.x;
  const dy = point.y - cylinder.y;
  const radial = Math.hypot(dx, dy);
  if (point.z > top) {
    if (radial > cylinder.radius + radius) {
      return null;
    }
    const penetration = radius - (point.z - top);
    if (penetration <= 0) {
      return null;
    }
    const normal = new Vec3(0, 0, 1);
    return {
      collider: cylinder, normal, penetration,
      point: point.sub(normal.scale(radius)),
    };
  }
  if (point.z < cylinder.baseZ - radius) {
    return null;
  }
  if (radial >= cylinder.radius + radius) {
    return null;
  }
  const normal = radial > 1e-9
    ? new Vec3(dx / radial, dy / radial, 0)
    : new Vec3(1, 0, 0);
  const radialPenetration = cylinder.radius + radius - radial;
  if (point.z >= cylinder.baseZ) {
    return {
      collider: cylinder, normal, penetration: radialPenetration,
      point: point.sub(normal.scale(radius)),
    };
  }
  // Below the base: the top rim/cap pushes upward rather than sideways.
  const capPenetration = radius - (cylinder.baseZ - point.z);
  if (capPenetration > radialPenetration) {
    const capNormal = new Vec3(0, 0, 1);
    return {
      collider: cylinder, normal: capNormal, penetration: capPenetration,
      point: point.sub(capNormal.scale(radius)),
    };
  }
  return {
    collider: cylinder, normal, penetration: radialPenetration,
    point: point.sub(normal.scale(radius)),
  };
}

/** Narrowphase point-vs-obstacle query. */
export function colliderContact(collider: ObstacleCollider, point: Vec3,
                                radius: number): ObstacleContact | null {
  switch (collider.shape) {
    case "box": return boxContact(collider, point, radius);
    case "sphere": return sphereContact(collider, point, radius);
    case "cylinder": return cylinderContact(collider, point, radius);
  }
}
