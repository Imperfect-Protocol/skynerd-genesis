/**
 * Hull / object contact solver: spring-damper normal reactions plus
 * tangential friction at the nose/prop, fuselage, wingtips, tail and fin,
 * and at gear hardpoints against deterministic obstacle colliders. All
 * forces are body-frame point loads integrated by RigidBody.step(); damage
 * is accumulated from impact speed, penetration and attitude.
 */
import { Vec3 } from "../core/vec.js";
import type { PointForce } from "./physics-model.js";
import {
  colliderContact, type CollisionWorld, type ObstacleCollider,
  type ObstacleKind,
} from "./collision.js";
import type { CrashCause, DamageModel } from "./damage.js";
import type { WheelContactDiag } from "./gear.js";

const G = 9.80665;
// Effective structural contact compliance for the 100 Hz fixed step. The
// C172 airframe is a semi-monocoque aluminium shell; these stiffness/damping
// values are model closure for a non-penetrating 100 Hz contact solve (not
// published airframe constants) and are applied at the physical hull points.
// A 1 cm hull penetration produces ~6 kN normal force (about half weight),
// and the damping ratio ~0.9 keeps the explicit 100 Hz solve non-oscillatory.
const HULL_STIFFNESS = 600000.0;
const HULL_DAMPING = 35000.0;
const HULL_FRICTION = 0.50;         // aluminium/terrain sliding friction
const OBSTACLE_STIFFNESS = 800000.0;
const OBSTACLE_DAMPING = 40000.0;
const OBSTACLE_FRICTION = 0.45;
const TERRAIN_EPS = 0.25;

// Damage closure: normalized impact energy above a structural crush
// threshold. The airframe/gear absorbs small impacts up to the threshold;
// above it, damage grows with the square of excess impact speed (kinetic
// energy) and linearly with penetration depth. The scales are calibrated so
// a ~20 m/s terrain impact or ~8 m/s obstacle impact reaches unit damage
// (DAMAGE_CRASH_THRESHOLD) after the contact point's damage weight.
const TERRAIN_IMPACT_THRESHOLD_MPS = 2.5;
const TERRAIN_IMPACT_SCALE_MPS = 16.0;
const TERRAIN_PENETRATION_DAMAGE = 0.6;
const OBSTACLE_IMPACT_THRESHOLD_MPS = 1.0;
const OBSTACLE_IMPACT_SCALE_MPS = 7.0;
const OBSTACLE_PENETRATION_DAMAGE = 0.8;
const WHEEL_HARD_LANDING_MPS = 4.0;   // ~800 fpm sink: gear crush stroke limit
const WHEEL_HARD_LANDING_SCALE_MPS = 10.0;
const WHEEL_OVERLOAD_LIMIT = 3.0;     // 3x static wheel load = 3 g gear limit
const WHEEL_OVERLOAD_DAMAGE = 0.05;
const SLOPE_NORMAL_LIMIT = 0.97;      // ~14 deg side slope at hull contact
const SLOPE_DAMAGE_SCALE = 1.5;
const ROLLOVER_UP_LIMIT = 0.35;       // ~70 deg bank at contact
const ROLLOVER_DAMAGE_SCALE = 0.9;

export interface HullContactPoint {
  readonly name: string;
  readonly positionBody: Vec3;
  readonly radius: number;
  readonly damageWeight: number;
}

export const DEFAULT_HULL_CONTACT_POINTS: readonly HullContactPoint[] = [
  { name: "prop", positionBody: new Vec3(3.4, 0.0, 0.15), radius: 0.25,
    damageWeight: 1.6 },
  { name: "nose", positionBody: new Vec3(2.7, 0.0, -0.15), radius: 0.35,
    damageWeight: 1.25 },
  { name: "belly", positionBody: new Vec3(0.0, 0.0, -1.05), radius: 0.35,
    damageWeight: 0.85 },
  { name: "tail", positionBody: new Vec3(-4.2, 0.0, 0.30), radius: 0.30,
    damageWeight: 1.0 },
  { name: "fin", positionBody: new Vec3(-4.3, 0.0, 1.65), radius: 0.20,
    damageWeight: 0.85 },
  { name: "wingtip_left", positionBody: new Vec3(-0.2, 5.4, 0.20),
    radius: 0.15, damageWeight: 1.4 },
  { name: "wingtip_right", positionBody: new Vec3(-0.2, -5.4, 0.20),
    radius: 0.15, damageWeight: 1.4 },
];

export interface HullContactDiag {
  readonly point: string;
  readonly kind: "terrain" | "obstacle";
  readonly target: string;
  readonly penetration: number;
  readonly normalForce: number;
  readonly impactSpeed: number;
  readonly damage: number;
}

export interface HullContactResult {
  readonly pointForces: readonly PointForce[];
  readonly contacts: readonly HullContactDiag[];
  readonly damage: number;
  readonly cause: CrashCause;
  readonly terrainContact: boolean;
  readonly obstacleContact: boolean;
}

interface SurfaceSampler {
  heightAt(x: number, y: number): number;
  normalAt(x: number, y: number): Vec3;
  waterWeightAt(x: number, y: number): number;
  bogWeightAt?(x: number, y: number): number;
  collidersNear(x0: number, y0: number, x1: number, y1: number,
                out: ObstacleCollider[]): void;
}

function normalFromHeight(heightAt: (x: number, y: number) => number,
                          x: number, y: number): Vec3 {
  const dhdx = (heightAt(x + TERRAIN_EPS, y)
    - heightAt(x - TERRAIN_EPS, y)) / (2.0 * TERRAIN_EPS);
  const dhdy = (heightAt(x, y + TERRAIN_EPS)
    - heightAt(x, y - TERRAIN_EPS)) / (2.0 * TERRAIN_EPS);
  return new Vec3(-dhdx, -dhdy, 1.0).normalized();
}

function samplerOf(world: CollisionWorld | null,
                   terrainHeight?: (x: number, y: number) => number):
    SurfaceSampler | null {
  if (world !== null) {
    return world;
  }
  if (terrainHeight === undefined) {
    return null;
  }
  const heightAt = terrainHeight;
  return {
    heightAt,
    normalAt: (x, y) => normalFromHeight(heightAt, x, y),
    waterWeightAt: () => 0.0,
    bogWeightAt: () => 0.0,
    collidersNear: () => {},
  };
}

function kindCause(kind: ObstacleKind): CrashCause {
  switch (kind) {
    case "tree": return "tree";
    case "boulder": return "boulder";
    case "house": return "house";
    case "tower": return "tower";
    default: return "obstacle";
  }
}

function kindWeight(kind: ObstacleKind): number {
  switch (kind) {
    case "tree": return 1.7;
    case "tower": return 1.9;
    case "house": return 1.45;
    case "boulder": return 1.25;
    default: return 1.2;
  }
}

function frictionForce(velocity: Vec3, normal: Vec3, normalForce: number,
                       mu: number, damping: number): Vec3 {
  const vn = normal.scale(velocity.dot(normal));
  const tangent = velocity.sub(vn);
  const speed = tangent.length();
  if (speed <= 1e-9 || normalForce <= 0.0) {
    return Vec3.zero();
  }
  const magnitude = Math.min(mu * normalForce, damping * speed);
  return tangent.scale(-magnitude / speed);
}

export class ContactSolver {
  readonly hullPoints: readonly HullContactPoint[];
  readonly obstaclePoints: readonly HullContactPoint[];
  readonly mass: number;

  constructor(mass: number,
              hullPoints: readonly HullContactPoint[] =
                DEFAULT_HULL_CONTACT_POINTS,
              gearPoints: readonly HullContactPoint[] = []) {
    this.mass = mass;
    this.hullPoints = hullPoints;
    this.obstaclePoints = [...hullPoints, ...gearPoints];
  }

  evaluate(
    position: Vec3,
    velocity: Vec3,
    forward: Vec3,
    left: Vec3,
    up: Vec3,
    rates: readonly [number, number, number],
    world: CollisionWorld | null,
    terrainHeight: ((x: number, y: number) => number) | undefined,
    damage: DamageModel,
    wheelContacts: readonly WheelContactDiag[] = [],
  ): HullContactResult {
    const sampler = samplerOf(world, terrainHeight);
    if (sampler === null) {
      return {
        pointForces: [], contacts: [], damage: 0.0, cause: null,
        terrainContact: false, obstacleContact: false,
      };
    }
    const omegaWorld = forward.scale(rates[0])
      .add(left.scale(rates[1])).add(up.scale(rates[2]));
    const pointForces: PointForce[] = [];
    const contacts: HullContactDiag[] = [];
    let totalDamage = 0.0;
    let cause: CrashCause = null;
    let terrainContact = false;
    let obstacleContact = false;
    const addDamage = (amount: number, why: CrashCause,
                       impact: number): void => {
      if (!(amount > 0.0) || why === null) {
        return;
      }
      totalDamage += amount;
      if (cause === null) {
        cause = why;
      }
      damage.apply(amount, why, impact);
    };
    const pushForce = (name: string, positionBody: Vec3,
                       forceWorld: Vec3): void => {
      const forceBody = new Vec3(forceWorld.dot(forward),
        forceWorld.dot(left), forceWorld.dot(up));
      pointForces.push({ name, positionBody, forceBody });
    };

    for (const point of this.hullPoints) {
      const offset = forward.scale(point.positionBody.x)
        .add(left.scale(point.positionBody.y))
        .add(up.scale(point.positionBody.z));
      const worldPoint = position.add(offset);
      const water = sampler.waterWeightAt(worldPoint.x, worldPoint.y);
      const bog = sampler.bogWeightAt?.(worldPoint.x, worldPoint.y) ?? 0.0;
      if (water > 0.5 || bog > 0.5) {
        continue;                       // water/bog handled by fluid contact
      }
      const groundZ = sampler.heightAt(worldPoint.x, worldPoint.y);
      const normal = sampler.normalAt(worldPoint.x, worldPoint.y);
      const groundPoint = new Vec3(worldPoint.x, worldPoint.y, groundZ);
      const distance = worldPoint.sub(groundPoint).dot(normal);
      if (distance >= point.radius) {
        continue;
      }
      const penetration = point.radius - distance;
      const pointVelocity = velocity.add(omegaWorld.cross(offset));
      const normalVelocity = pointVelocity.dot(normal);
      const normalForce = Math.max(0.0,
        HULL_STIFFNESS * penetration - HULL_DAMPING * normalVelocity);
      if (normalForce <= 0.0) {
        continue;
      }
      const friction = frictionForce(pointVelocity, normal, normalForce,
        HULL_FRICTION, 12000.0);
      pushForce(`hull_${point.name}`, point.positionBody,
        normal.scale(normalForce).add(friction));
      terrainContact = true;
      const impact = Math.max(0.0, -normalVelocity);
      const amount = point.damageWeight * (
        Math.pow(Math.max(0.0, impact - TERRAIN_IMPACT_THRESHOLD_MPS)
          / TERRAIN_IMPACT_SCALE_MPS, 2)
        + penetration * TERRAIN_PENETRATION_DAMAGE);
      addDamage(amount, "terrain", impact);
      contacts.push({
        point: point.name, kind: "terrain", target: "terrain",
        penetration, normalForce, impactSpeed: impact, damage: amount,
      });
    }

    const colliders: ObstacleCollider[] = [];
    sampler.collidersNear(position.x - 25.0, position.y - 25.0,
      position.x + 25.0, position.y + 25.0, colliders);
    for (const point of this.obstaclePoints) {
      const offset = forward.scale(point.positionBody.x)
        .add(left.scale(point.positionBody.y))
        .add(up.scale(point.positionBody.z));
      const worldPoint = position.add(offset);
      const pointVelocity = velocity.add(omegaWorld.cross(offset));
      for (const collider of colliders) {
        const hit = colliderContact(collider, worldPoint, point.radius);
        if (hit === null) {
          continue;
        }
        const normalVelocity = pointVelocity.dot(hit.normal);
        const normalForce = Math.max(0.0,
          OBSTACLE_STIFFNESS * hit.penetration
          - OBSTACLE_DAMPING * normalVelocity);
        if (normalForce <= 0.0) {
          continue;
        }
        const friction = frictionForce(pointVelocity, hit.normal,
          normalForce, OBSTACLE_FRICTION, 12000.0);
        pushForce(`obstacle_${point.name}_${collider.id}`, point.positionBody,
          hit.normal.scale(normalForce).add(friction));
        obstacleContact = true;
        const impact = Math.max(0.0, -normalVelocity);
        const weight = kindWeight(collider.kind)
          * Math.max(0.5, point.damageWeight);
        const amount = weight * (
          Math.pow(Math.max(0.0, impact - OBSTACLE_IMPACT_THRESHOLD_MPS)
            / OBSTACLE_IMPACT_SCALE_MPS, 2)
          + hit.penetration * OBSTACLE_PENETRATION_DAMAGE);
        addDamage(amount, kindCause(collider.kind), impact);
        contacts.push({
          point: point.name, kind: "obstacle", target: collider.id,
          penetration: hit.penetration, normalForce, impactSpeed: impact,
          damage: amount,
        });
      }
    }

    // Hard landing / rough-ground gear damage from the real wheel contact.
    // Wheel sink above the gear crush-stroke threshold damages the gear
    // quadratically with excess sink; static overload beyond 3x static load
    // (3 g) accumulates fatigue/overload damage linearly.
    for (const wheel of wheelContacts) {
      const impact = Math.max(0.0, -wheel.pointVelocityWorld.z);
      if (impact > WHEEL_HARD_LANDING_MPS) {
        addDamage(Math.pow(
          (impact - WHEEL_HARD_LANDING_MPS) / WHEEL_HARD_LANDING_SCALE_MPS,
          2) * 1.2, "terrain", impact);
      }
      const overload = wheel.compression / wheel.staticCompression
        - WHEEL_OVERLOAD_LIMIT;
      if (overload > 0.0) {
        addDamage(overload * WHEEL_OVERLOAD_DAMAGE, "terrain", impact);
      }
    }

    const bodyWater = sampler.waterWeightAt(position.x, position.y);
    const bodyBog = sampler.bogWeightAt?.(position.x, position.y) ?? 0.0;
    const bodyNormal = sampler.normalAt(position.x, position.y);
    if ((terrainContact || wheelContacts.length > 0) && bodyWater <= 0.5
        && bodyBog <= 0.5 && bodyNormal.z < SLOPE_NORMAL_LIMIT) {
      addDamage((SLOPE_NORMAL_LIMIT - bodyNormal.z) * SLOPE_DAMAGE_SCALE,
        "terrain", 0.0);
    }
    if ((terrainContact || obstacleContact) && up.z < ROLLOVER_UP_LIMIT) {
      addDamage((ROLLOVER_UP_LIMIT - up.z) * ROLLOVER_DAMAGE_SCALE,
        "rollover", 0.0);
    }

    return {
      pointForces, contacts, damage: totalDamage, cause,
      terrainContact, obstacleContact,
    };
  }
}

/** Mass helper used by tests and diagnostics. */
export function impactEnergy(mass: number, speed: number): number {
  return 0.5 * mass * speed * speed;
}

/** Standard gravitational acceleration for contact tuning tests. */
export const CONTACT_GRAVITY = G;
