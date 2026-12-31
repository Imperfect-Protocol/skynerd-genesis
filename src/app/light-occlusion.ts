/**
 * Feather-occluded sight tests shared by the CPU scenery fallback and
 * the airport light post-effects. Terrain is queried through the same
 * marching ray caster as the ground; solid objects use the collision
 * primitives (box, sphere, cylinder) so trees, houses and the tower
 * block light just as they block the aircraft.
 */
import type { ObstacleCollider } from "../physics/collision.js";

export type SightVec3 = readonly [number, number, number];
export type SightRayBlocked = (
  origin: SightVec3, direction: SightVec3, maxDistance: number) => boolean;
export type SightIntersectRay = (
  ox: number, oy: number, oz: number,
  dx: number, dy: number, dz: number) => number | null;

const FEATHER_RES = 5;
const FEATHER_BLEED = 1.15;
const KERNEL = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16] as const;

function normalize(v: SightVec3): SightVec3 {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-12 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 1];
}

function cross(a: SightVec3, b: SightVec3): SightVec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/** Feather a visibility mask the way the lens-flare terrain stencil does:
 *  a small gaussian blur plus a slight edge bleed, so a light crossing a
 *  hill/tree silhouette fades rather than popping. 1 = fully visible,
 *  0 = fully occluded. */
function featherMask(mask: Float32Array): number {
  const res = FEATHER_RES;
  const temp = new Float32Array(res * res);
  const blurred = new Float32Array(res * res);
  for (let y = 0; y < res; y++) {
    for (let x = 0; x < res; x++) {
      let sum = 0;
      for (let k = -2; k <= 2; k++) {
        const sx = Math.max(0, Math.min(res - 1, x + k));
        sum += mask[y * res + sx]! * KERNEL[k + 2]!;
      }
      temp[y * res + x] = sum;
    }
  }
  let total = 0;
  for (let y = 0; y < res; y++) {
    for (let x = 0; x < res; x++) {
      let sum = 0;
      for (let k = -2; k <= 2; k++) {
        const sy = Math.max(0, Math.min(res - 1, y + k));
        sum += temp[sy * res + x]! * KERNEL[k + 2]!;
      }
      blurred[y * res + x] = sum;
      total += sum;
    }
  }
  const average = total / (res * res);
  return Math.max(0, Math.min(1, average * FEATHER_BLEED));
}

/** Visibility of a target disc/glow of world radius `radius` through a
 *  ray blocker, sampled on a small screen-facing grid and feathered. */
export function occludedMaskOf(
    eye: SightVec3, target: SightVec3, radius: number,
    rayBlocked: SightRayBlocked): number {
  const delta: SightVec3 = [
    target[0] - eye[0], target[1] - eye[1], target[2] - eye[2],
  ];
  const distance = Math.hypot(delta[0], delta[1], delta[2]);
  if (distance < 1e-6) {
    return 1;
  }
  const dir = normalize(delta);
  const ref: SightVec3 = Math.abs(dir[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
  const u = normalize(cross(dir, ref));
  const v = cross(dir, u);
  const r = Math.max(radius, 0.05);
  const res = FEATHER_RES;
  const mask = new Float32Array(res * res);
  for (let py = 0; py < res; py++) {
    const fy = (py / (res - 1)) * 2 - 1;
    for (let px = 0; px < res; px++) {
      const fx = (px / (res - 1)) * 2 - 1;
      const point: SightVec3 = [
        target[0] + (u[0] * fx + v[0] * fy) * r,
        target[1] + (u[1] * fx + v[1] * fy) * r,
        target[2] + (u[2] * fx + v[2] * fy) * r,
      ];
      const ray: SightVec3 = [
        point[0] - eye[0], point[1] - eye[1], point[2] - eye[2],
      ];
      const len = Math.hypot(ray[0], ray[1], ray[2]);
      if (len < 1e-6) {
        mask[py * res + px] = 1;
        continue;
      }
      const unit: SightVec3 = [ray[0] / len, ray[1] / len, ray[2] / len];
      const blocked = rayBlocked(eye, unit, Math.max(0.1, len - 0.5));
      mask[py * res + px] = blocked ? 0 : 1;
    }
  }
  return featherMask(mask);
}

/** True when terrain lies between the eye and a target point. */
export function segmentTerrainOccluded(
    eye: SightVec3, target: SightVec3, intersectRay: SightIntersectRay,
    margin = 0.75): boolean {
  const delta: SightVec3 = [
    target[0] - eye[0], target[1] - eye[1], target[2] - eye[2],
  ];
  const distance = Math.hypot(delta[0], delta[1], delta[2]);
  if (distance < 0.25) {
    return false;
  }
  const dir = normalize(delta);
  const hit = intersectRay(eye[0], eye[1], eye[2],
    dir[0], dir[1], dir[2]);
  return hit !== null && hit > 0.05 && hit < distance - margin;
}

function boxHit(ox: number, oy: number, oz: number,
                dx: number, dy: number, dz: number, maxDist: number,
                c: Extract<ObstacleCollider, { shape: "box" }>): boolean {
  const min = [c.x - c.width * 0.5, c.y - c.depth * 0.5, c.baseZ];
  const max = [c.x + c.width * 0.5, c.y + c.depth * 0.5,
    c.baseZ + c.height];
  const o = [ox, oy, oz];
  const d = [dx, dy, dz];
  let tMin = 0.05;
  let tMax = maxDist;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(d[i]!) < 1e-9) {
      if (o[i]! < min[i]! || o[i]! > max[i]!) {
        return false;
      }
      continue;
    }
    let t1 = (min[i]! - o[i]!) / d[i]!;
    let t2 = (max[i]! - o[i]!) / d[i]!;
    if (t1 > t2) {
      const swap = t1;
      t1 = t2;
      t2 = swap;
    }
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) {
      return false;
    }
  }
  return tMax >= tMin;
}

function sphereHit(ox: number, oy: number, oz: number,
                   dx: number, dy: number, dz: number, maxDist: number,
                   c: Extract<ObstacleCollider, { shape: "sphere" }>):
    boolean {
  const ocx = ox - c.x, ocy = oy - c.y, ocz = oz - c.z;
  const b = ocx * dx + ocy * dy + ocz * dz;
  const cc = ocx * ocx + ocy * ocy + ocz * ocz - c.radius * c.radius;
  const disc = b * b - cc;
  if (disc < 0) {
    return false;
  }
  const root = Math.sqrt(disc);
  const t1 = -b - root;
  const t2 = -b + root;
  if (t2 < 0.05) {
    return false;
  }
  const hit = t1 > 0.05 ? t1 : t2;
  return hit < maxDist;
}

function cylinderHit(ox: number, oy: number, oz: number,
                     dx: number, dy: number, dz: number, maxDist: number,
                     c: Extract<ObstacleCollider, { shape: "cylinder" }>):
    boolean {
  const px = ox - c.x, py = oy - c.y;
  const a = dx * dx + dy * dy;
  const top = c.baseZ + c.height;
  if (a > 1e-12) {
    const b = px * dx + py * dy;
    const cc = px * px + py * py - c.radius * c.radius;
    const disc = b * b - a * cc;
    if (disc >= 0) {
      const root = Math.sqrt(disc);
      for (const t of [(-b - root) / a, (-b + root) / a]) {
        if (t < 0.05 || t > maxDist) {
          continue;
        }
        const z = oz + dz * t;
        if (z >= c.baseZ && z <= top) {
          return true;
        }
      }
    }
  }
  if (Math.abs(dz) > 1e-9) {
    for (const zPlane of [c.baseZ, top]) {
      const t = (zPlane - oz) / dz;
      if (t < 0.05 || t > maxDist) {
        continue;
      }
      const x = ox + dx * t - c.x;
      const y = oy + dy * t - c.y;
      if (x * x + y * y <= c.radius * c.radius) {
        return true;
      }
    }
  }
  return false;
}

/** True when a unit-direction segment hits a collision primitive before
 *  `maxDist`. */
export function segmentBlockedByCollider(
    ox: number, oy: number, oz: number,
    dx: number, dy: number, dz: number, maxDist: number,
    collider: ObstacleCollider): boolean {
  switch (collider.shape) {
    case "box":
      return boxHit(ox, oy, oz, dx, dy, dz, maxDist, collider);
    case "sphere":
      return sphereHit(ox, oy, oz, dx, dy, dz, maxDist, collider);
    case "cylinder":
      return cylinderHit(ox, oy, oz, dx, dy, dz, maxDist, collider);
  }
}
