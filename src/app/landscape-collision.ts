/**
 * The shared landscape as a physics collision world: the visual land-use
 * height/water map plus deterministic Flora trees, boulders and hamlet
 * houses, and the control tower boxes. One source of truth for rendering
 * and rigid-body contacts.
 */
import { Vec3 } from "../core/vec.js";
import {
  boxObstacle, cylinderObstacle, sphereObstacle,
  type BoxObstacle, type CollisionWorld, type ObstacleCollider,
} from "../physics/collision.js";
import { Flora, LandUse } from "./land.js";
import {
  CONTROL_TOWER_BOXES, CONTROL_TOWER_POSITION,
} from "./tower.js";

export class LandscapeCollision implements CollisionWorld {
  readonly land = new LandUse();
  readonly flora = new Flora(this.land);
  private readonly towerColliders: readonly BoxObstacle[];

  constructor() {
    const towerZ = this.land.heightAt(CONTROL_TOWER_POSITION.x,
      CONTROL_TOWER_POSITION.y);
    this.towerColliders = CONTROL_TOWER_BOXES.map((box) =>
      boxObstacle(`tower_${box.id}`, "tower", box.x, box.y,
        towerZ + box.baseZ, box.width, box.depth, box.height));
  }

  heightAt(x: number, y: number): number {
    return this.land.heightAt(x, y);
  }

  normalAt(x: number, y: number): Vec3 {
    const n = this.land.normalAt(x, y);
    return new Vec3(n[0], n[1], n[2]);
  }

  waterWeightAt(x: number, y: number): number {
    return this.land.waterWeightAt(x, y);
  }

  waterDepthAt(x: number, y: number): number {
    return this.land.waterDepthAt(x, y) * 10.0;
  }

  bogWeightAt(x: number, y: number): number {
    return this.land.bogWeightAt(x, y);
  }

  collidersNear(x0: number, y0: number, x1: number, y1: number,
                out: ObstacleCollider[]): void {
    const trees = [] as Parameters<Flora["treesNear"]>[4];
    this.flora.treesNear(x0, y0, x1, y1, trees);
    let index = 0;
    for (const tree of trees) {
      const baseZ = this.land.heightAt(tree.x, tree.y);
      const id = `tree_${tree.x.toFixed(2)}_${tree.y.toFixed(2)}`;
      const trunkRadius = Math.max(0.35, Math.min(0.8, tree.r * 0.16));
      out.push(cylinderObstacle(`${id}_trunk`, "tree", tree.x, tree.y,
        baseZ, trunkRadius, tree.h * 0.65));
      out.push(sphereObstacle(`${id}_canopy`, "tree", tree.x, tree.y,
        baseZ + tree.h * 0.68, tree.r * 0.85));
      index += 1;
      if (index > 256) {
        break;
      }
    }
    const boulders = [] as Parameters<Flora["bouldersNear"]>[4];
    this.flora.bouldersNear(x0, y0, x1, y1, boulders);
    for (const boulder of boulders) {
      const baseZ = this.land.heightAt(boulder.x, boulder.y);
      out.push(sphereObstacle(
        `boulder_${boulder.x.toFixed(2)}_${boulder.y.toFixed(2)}`,
        "boulder", boulder.x, boulder.y,
        baseZ + boulder.h * 0.5,
        Math.max(0.6, Math.min(boulder.r, boulder.h))));
    }
    const houses = [] as Parameters<Flora["housesNear"]>[4];
    this.flora.housesNear(x0, y0, x1, y1, houses);
    for (const house of houses) {
      const baseZ = this.land.heightAt(house.x, house.y);
      out.push(boxObstacle(
        `house_${Math.round(house.x)}_${Math.round(house.y)}`, "house",
        house.x, house.y, baseZ, house.w, house.d,
        house.wallH + house.roofH));
    }
    for (const tower of this.towerColliders) {
      if (tower.x + tower.width * 0.5 < x0
          || tower.x - tower.width * 0.5 > x1
          || tower.y + tower.depth * 0.5 < y0
          || tower.y - tower.depth * 0.5 > y1) {
        continue;
      }
      out.push(tower);
    }
  }
}

export function landscapeCollision(): LandscapeCollision {
  return new LandscapeCollision();
}
