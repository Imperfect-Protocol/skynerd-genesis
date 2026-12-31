/**
 * T17: physics-first terrain/object collisions, damage outcomes and water.
 */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import { Vec3 } from "../src/core/vec.js";
import { World } from "../src/core/world.js";
import { RigidBody } from "../src/physics/rigid-body.js";
import { SurfacesState } from "../src/physics/surfaces.js";
import { GEAR_DATUM_HEIGHT_M } from "../src/physics/gear.js";
import {
  boxObstacle, colliderContact, cylinderObstacle, sphereObstacle,
  type CollisionWorld, type ObstacleCollider,
} from "../src/physics/collision.js";
import { DamageModel } from "../src/physics/damage.js";
import {
  ContactSolver, DEFAULT_HULL_CONTACT_POINTS,
} from "../src/physics/contact.js";
import {
  WaterContact, WATER_SUNK_SUBMERGED_FRACTION,
} from "../src/physics/water.js";
import { BOG_SUNK_SUBMERGED_FRACTION } from "../src/physics/bog.js";
import { LandscapeCollision } from "../src/app/landscape-collision.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { SYLLABUS } from "../src/learning/school.js";
import { EpisodeOutcome, classifyOutcome } from "../src/learning/instruments.js";
import { CONTROL_TOWER_BOXES } from "../src/app/tower.js";

function flatWorld(colliders: readonly ObstacleCollider[],
                   heightAt: (x: number, y: number) => number =
                     () => 0): CollisionWorld {
  return {
    heightAt,
    normalAt: () => new Vec3(0, 0, 1),
    waterWeightAt: () => 0,
    waterDepthAt: () => 0,
    collidersNear: (_x0, _y0, _x1, _y1, out) => {
      for (const c of colliders) out.push(c);
    },
  };
}

function stepBody(body: RigidBody, world: CollisionWorld, ticks: number,
                  commands = Float64Array.of(0, 0, 0, 0)):
    { sawObstacle: boolean; sawTerrain: boolean } {
  const servos = new SurfacesState();
  servos.command(commands, 0.01);
  let sawObstacle = false;
  let sawTerrain = false;
  for (let i = 0; i < ticks; i++) {
    const agl = body.position.z
      - world.heightAt(body.position.x, body.position.y);
    body.step(servos, 0.01, undefined, undefined, agl, undefined,
      (x, y) => world.heightAt(x, y), world);
    if (body.lastContactDiag.some((c) => c.kind === "obstacle")) {
      sawObstacle = true;
    }
    if (body.lastContactDiag.some((c) => c.kind === "terrain")) {
      sawTerrain = true;
    }
  }
  return { sawObstacle, sawTerrain };
}

section("T17 collision geometry and terrain contacts");
{
  const box = boxObstacle("b", "house", 0, 0, 0, 4, 4, 3);
  const outside = colliderContact(box, new Vec3(2.2, 0, 1), 0.5);
  const inside = colliderContact(box, new Vec3(0, 0, 1.5), 0.2);
  const sphere = sphereObstacle("s", "boulder", 0, 0, 1, 1.5);
  const sph = colliderContact(sphere, new Vec3(1.7, 0, 1), 0.4);
  const cyl = cylinderObstacle("c", "tree", 0, 0, 0, 0.5, 4);
  const cylHit = colliderContact(cyl, new Vec3(0.6, 0, 1), 0.3);
  check("box/sphere/cylinder narrowphase returns outward normals and penetration",
    outside !== null && outside.normal.x > 0.99
    && Math.abs(outside.penetration - 0.3) < 1e-9
    && inside !== null && inside.penetration > 1.5
    && sph !== null && sph.normal.x > 0.99 && sph.penetration > 0
    && cylHit !== null && cylHit.normal.x > 0.99 && cylHit.penetration > 0);

  const damage = new DamageModel();
  damage.apply(0.4, "terrain", 8);
  const notYet = !damage.crashed && Math.abs(damage.damage - 0.4) < 1e-12;
  damage.apply(0.7, "tree", 12);
  check("damage accumulates from impacts and crashes at threshold",
    notYet && damage.crashed && damage.cause === "tree"
    && damage.damage >= 1.0 && damage.peakImpact === 12);

  // Hull contact on a slope: normal force leans with terrain gradient.
  const slopeWorld: CollisionWorld = {
    heightAt: (x) => 0.05 * x,
    normalAt: () => new Vec3(-0.05, 0, 1).normalized(),
    waterWeightAt: () => 0, waterDepthAt: () => 0,
    collidersNear: () => {},
  };
  const solver = new ContactSolver(1157);
  const slopeDamage = new DamageModel();
  const slopeResult = solver.evaluate(
    new Vec3(0, 0, 1.2), Vec3.zero(), new Vec3(1, 0, 0),
    new Vec3(0, 1, 0), new Vec3(0, 0, 1), [0, 0, 0],
    slopeWorld, undefined, slopeDamage);
  const bellyForce = slopeResult.pointForces.reduce((sum, p) =>
    sum.add(p.forceBody), Vec3.zero());
  check("hull contact samples terrain normal and applies a slope force",
    slopeResult.terrainContact && bellyForce.x < -100
    && bellyForce.z > 100);
}

section("T17 grass landing, hard/nose impacts and object collisions");
{
  const landscape = new LandscapeCollision();
  const grassZ = landscape.heightAt(0, 50);
  const gentle = new RigidBody(
    new Vec3(0, 50, grassZ + GEAR_DATUM_HEIGHT_M), Vec3.zero());
  stepBody(gentle, landscape, 100);
  check("gentle grass landing survives on wheels without damage",
    !gentle.crashed && !gentle.sunk && gentle.damage < 0.05
    && gentle.onGround && gentle.lastGearDiag.length === 3);

  const hard = new RigidBody(
    new Vec3(0, 50, grassZ + GEAR_DATUM_HEIGHT_M + 5),
    new Vec3(0, 0, -8));
  stepBody(hard, landscape, 150);
  check("hard grass impact crashes from physics damage",
    hard.crashed && hard.crashCause === "terrain" && hard.damage >= 1);

  const nose = new RigidBody(
    new Vec3(0, 50, grassZ + 8), new Vec3(28, 0, -14), 0, 0.8, 0);
  stepBody(nose, landscape, 150);
  check("nose-down terrain impact crashes via hull contact",
    nose.crashed && nose.crashCause === "terrain");

  // Tree hit with gear / airframe: deterministic collider on flat ground.
  const treeWorld = flatWorld([
    cylinderObstacle("tree_trunk", "tree", 6, 0, 0, 0.5, 5),
    sphereObstacle("tree_canopy", "tree", 6, 0, 5, 2.5),
  ]);
  const treeBody = new RigidBody(
    new Vec3(0, 0, GEAR_DATUM_HEIGHT_M), new Vec3(15, 0, 0));
  const treeHits = stepBody(treeBody, treeWorld, 120);
  check("tree collider hit produces response and crashes",
    treeBody.crashed && treeBody.crashCause === "tree" && treeHits.sawObstacle);

  // House box wingtip impact.
  const houseWorld = flatWorld([boxObstacle("house", "house", 0, 6, 0,
    4, 4, 4)]);
  const wingBody = new RigidBody(
    new Vec3(0, 0, 1.6), new Vec3(12, 0, 0));
  const houseHits = stepBody(wingBody, houseWorld, 120);
  check("house collider impacts wing and accumulates building damage",
    wingBody.crashed && wingBody.crashCause === "house"
    && houseHits.sawObstacle);

  // Boulder collider.
  const boulderWorld = flatWorld([sphereObstacle("boulder", "boulder",
    5, 0, 1.5, 1.5)]);
  const boulderBody = new RigidBody(
    new Vec3(0, 0, 1.6), new Vec3(14, 0, 0));
  const boulderHits = stepBody(boulderBody, boulderWorld, 120);
  check("boulder collider hits and damages the airframe",
    boulderBody.crashed && boulderBody.crashCause === "boulder"
    && boulderHits.sawObstacle);

  // Control tower boxes are real colliders in the shared landscape.
  const towerColliders: ObstacleCollider[] = [];
  const tower = CONTROL_TOWER_BOXES[0]!;
  landscape.collidersNear(tower.x - 20, tower.y - 20,
    tower.x + 20, tower.y + 20, towerColliders);
  check("landscape broadphase exposes control tower colliders",
    towerColliders.some((c) => c.id === "tower_base" && c.kind === "tower"));
}

section("T17 water buoyancy, sinking and sunk outcome");
{
  const landscape = new LandscapeCollision();
  let water: { x: number; y: number } | null = null;
  for (let x = -3000; x <= 3000 && water === null; x += 64) {
    for (let y = -3000; y <= 3000; y += 64) {
      if (landscape.waterWeightAt(x, y) > 0.9
          && landscape.waterDepthAt(x, y) > 2.0) {
        water = { x, y };
        break;
      }
    }
  }
  check("shared landscape exposes water depth for physics", water !== null);
  {
    const solver = new WaterContact();
    const hull = DEFAULT_HULL_CONTACT_POINTS;
    const pose = new Vec3(0, 0, 0.2);
    const deep = solver.evaluate(pose, Vec3.zero(), new Vec3(1, 0, 0),
      new Vec3(0, 1, 0), new Vec3(0, 0, 1), [0, 0, 0], 1157, hull,
      () => 1, () => 100);
    const shallow = solver.evaluate(pose, Vec3.zero(), new Vec3(1, 0, 0),
      new Vec3(0, 1, 0), new Vec3(0, 0, 1), [0, 0, 0], 1157, hull,
      () => 1, () => 0.15);
    check("water uses hull displaced volumes and shallow-water depth",
      deep.buoyancyForce > shallow.buoyancyForce
      && deep.submergedFraction > shallow.submergedFraction
      && deep.buoyancyForce < 1157 * 9.81);
  }
  if (water !== null) {
    const body = new RigidBody(new Vec3(water.x, water.y, 10),
      new Vec3(0, 0, -4));
    stepBody(body, landscape, 160);
    check("water buoyancy/drag sinks the aircraft and marks it sunk",
      body.waterContact && body.sunk && body.position.z < 1.0
      && classifyOutcome(body,
        new World({ collision: landscapeWorldFor(landscape) }), 0) ===
        EpisodeOutcome.SUNK);
  }

  const show = FlightSchoolShow.withFreshPolicy();
  show.enterFreeFlight();
  const flight = (show as unknown as {
    flight: { aircraft: { body: RigidBody }; freeFlightFailureReason: string | null };
  }).flight;
  const body = flight.aircraft.body;
  const wp = water ?? { x: -3000, y: -1752 };
  body.position = new Vec3(wp.x, wp.y, 10);
  body.velocity = new Vec3(0, 0, -4);
  for (let i = 0; i < 160 && !show.moment.finished; i++) show.step();
  check("Free Flight reports blue sunk outcome and narration",
    show.moment.finished && flight.freeFlightFailureReason === "sunk"
    && show.moment.sunk && show.moment.narration.includes("sunk")
    && show.aircraftEntry.dead === true
    && show.aircraftEntry.sunk === true);

  // Grass landing in Free Flight: remove the old off-runway crash override.
  const showGrass = FlightSchoolShow.withFreshPolicy();
  showGrass.enterFreeFlight();
  const grassFlight = (showGrass as unknown as {
    flight: {
      aircraft: { body: RigidBody };
      freeFlightState: string;
      freeFlightCheckpointReached: boolean;
      freeFlightLanded: boolean;
    };
  }).flight;
  const gb = grassFlight.aircraft.body;
  const clear = (x: number, y: number, z: number, vx: number, vy: number) => {
    gb.position = new Vec3(x, y, z);
    gb.velocity = new Vec3(vx, vy, 0);
  };
  clear(0, 0, SYLLABUS.runwayM, SYLLABUS.rotateMps + 2, 0);
  showGrass.step();
  clear(0, 0, SYLLABUS.runwayM + 3, SYLLABUS.rotateMps + 2, 0);
  showGrass.step();
  clear(0, 0, SYLLABUS.climbToM + 1, 20, 0);
  showGrass.step();
  let grassLanded = false;
  for (let i = 0; i < 120; i++) {
    clear(0, 50, SYLLABUS.runwayM, 0, 0);
    showGrass.step();
    if (showGrass.moment.finished) {
      grassLanded = true;
      break;
    }
  }
  check("gentle off-runway grass landing succeeds in Free Flight",
    grassLanded && grassFlight.freeFlightLanded
    && !gb.crashed && showGrass.moment.narration.includes("landed"));

  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const cockpitSource = readFileSync(
    new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");
  const style = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  // Bog swallows the aircraft: bog terrain has no wheel/hull support,
  // dense mud drag + buoyancy let the airframe sink and mark it sunk.
  let bogSpot: { x: number; y: number; z: number } | null = null;
  for (let x = -3000; x <= 3000 && bogSpot === null; x += 64) {
    for (let y = -3000; y <= 3000; y += 64) {
      const z = landscape.heightAt(x, y);
      if (landscape.bogWeightAt(x, y) > 0.8 && z > 0.1 && z < 20) {
        bogSpot = { x, y, z };
        break;
      }
    }
  }
  check("shared landscape exposes bog terrain for physics",
    bogSpot !== null);
  if (bogSpot !== null) {
    const bogBody = new RigidBody(
      new Vec3(bogSpot.x, bogSpot.y, bogSpot.z + GEAR_DATUM_HEIGHT_M + 0.5),
      new Vec3(0, 0, -2));
    stepBody(bogBody, landscape, 200);
    check("landing in bog swallows the aircraft and marks it sunk",
      bogBody.bogContact && bogBody.sunk && bogBody.sunkByBog
      && !bogBody.crashed
      && classifyOutcome(bogBody,
        new World({ collision: landscapeWorldFor(landscape) }), 0) ===
        EpisodeOutcome.SUNK);

    const showBog = FlightSchoolShow.withFreshPolicy();
    showBog.enterFreeFlight();
    const bogFlight = (showBog as unknown as {
      flight: { aircraft: { body: RigidBody }; freeFlightFailureReason: string | null };
    }).flight;
    bogFlight.aircraft.body.position =
      new Vec3(bogSpot.x, bogSpot.y, bogSpot.z + 10);
    bogFlight.aircraft.body.velocity = new Vec3(0, 0, -4);
    for (let i = 0; i < 200 && !showBog.moment.finished; i++) showBog.step();
    check("Free Flight reports bog swallowing as sunk",
      showBog.moment.finished
      && bogFlight.freeFlightFailureReason === "sunk"
      && showBog.moment.sunk
      && showBog.aircraftEntry.sunk === true);
  }

  check("sunk uses blue text distinct from red crashed text",
    mainSource.includes("#4aa8ff") && cockpitSource.includes("SUNK")
    && cockpitSource.includes("#4aa8ff")
    && style.includes("#narration.stage-sunk"));
  const rigidSource = readFileSync(
    new URL("../../src/physics/rigid-body.ts", import.meta.url).pathname,
    "utf8");
  const contactSource = readFileSync(
    new URL("../../src/physics/contact.ts", import.meta.url).pathname, "utf8");
  check("sunk follows hull submergence and contact uses per-wheel compression",
    rigidSource.includes("waterSubmergedFraction")
    && !rigidSource.includes("waterSeconds")
    && contactSource.includes("wheel.staticCompression")
    && !contactSource.includes("? 0.035 : 0.035"));
}

section("T23 contact/damage/water/bog calibrated closure");
{
  const contactSource = readFileSync(
    new URL("../../src/physics/contact.ts", import.meta.url).pathname, "utf8");
  check("contact/damage closure is documented and has no tree damage floor",
    !contactSource.includes("Math.max(amount, 0.35)")
    && contactSource.includes("TERRAIN_IMPACT_THRESHOLD_MPS")
    && contactSource.includes("OBSTACLE_IMPACT_THRESHOLD_MPS")
    && contactSource.includes("WHEEL_HARD_LANDING_MPS")
    && contactSource.includes("WHEEL_OVERLOAD_LIMIT")
    && contactSource.includes("SLOPE_NORMAL_LIMIT")
    && contactSource.includes("ROLLOVER_UP_LIMIT")
    && contactSource.includes("normalized impact energy"));

  const treeWorld = flatWorld([
    cylinderObstacle("tree_trunk", "tree", 0, 0, 0, 0.5, 5),
  ]);
  const damage = new DamageModel();
  const solver = new ContactSolver(1157);
  const treeResult = solver.evaluate(
    new Vec3(-1.86, 0, 2), new Vec3(-2, 0, 0),
    new Vec3(1, 0, 0), new Vec3(0, 1, 0), new Vec3(0, 0, 1),
    [0, 0, 0], treeWorld, undefined, damage);
  check("slow tree contact damage is energy-derived, not a fixed 0.35 floor",
    treeResult.obstacleContact && treeResult.damage > 0
    && treeResult.damage < 0.35 && !damage.crashed);

  const waterSource = readFileSync(
    new URL("../../src/physics/water.ts", import.meta.url).pathname, "utf8");
  const bogSource = readFileSync(
    new URL("../../src/physics/bog.ts", import.meta.url).pathname, "utf8");
  const hull = DEFAULT_HULL_CONTACT_POINTS;
  const hullVolume = hull.reduce((sum, point) =>
    sum + (4 / 3) * Math.PI * point.radius ** 3, 0);
  const weight = 1157 * 9.81;
  check("water/bog sunk thresholds are submergence-derived and documented",
    WATER_SUNK_SUBMERGED_FRACTION === 0.65
    && BOG_SUNK_SUBMERGED_FRACTION === 0.35
    && waterSource.includes("WATER_SUNK_SUBMERGED_FRACTION")
    && waterSource.includes("submergence")
    && bogSource.includes("BOG_SUNK_SUBMERGED_FRACTION")
    && bogSource.includes("hull submergence")
    && 1000 * 9.81 * hullVolume < weight
    && 1600 * 9.81 * hullVolume < weight
    && WATER_SUNK_SUBMERGED_FRACTION > BOG_SUNK_SUBMERGED_FRACTION);
}

function landscapeWorldFor(landscape: LandscapeCollision): CollisionWorld {
  return {
    heightAt: (x, y) => landscape.heightAt(x, y),
    normalAt: (x, y) => landscape.normalAt(x, y),
    waterWeightAt: (x, y) => landscape.waterWeightAt(x, y),
    waterDepthAt: (x, y) => landscape.waterDepthAt(x, y),
    bogWeightAt: (x, y) => landscape.bogWeightAt(x, y),
    collidersNear: (x0, y0, x1, y1, out) =>
      landscape.collidersNear(x0, y0, x1, y1, out),
  };
}

finish("terrain-collision.test");
