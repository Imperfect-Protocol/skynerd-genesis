/**
 * T22 — Taxiways, aprons, airport night lighting and aircraft headlights.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  AIRFIELD, APRONS, RUNWAY, TAXIWAYS, isOnApron, isOnPaved, isOnRunway,
  isOnTaxiway,
} from "../src/core/world.js";
import { CONTROL_TOWER_BOXES } from "../src/app/tower.js";
import { Flora } from "../src/app/flora.js";
import { LandUse, type BoulderSpot, type HouseSpot, type TreeSpot }
  from "../src/app/land.js";
import { Ground } from "../src/app/ground.js";
import {
  AIRPORT_FLOOD_POLES, AIRPORT_LIGHTS, C172_HEADLIGHT_MOUNTS,
  aircraftHeadlightLevel, airportLightLevel, headlightSpot,
} from "../src/app/airport-lights.js";
import { Aircraft } from "../src/physics/aircraft.js";
import { RigidBody } from "../src/physics/rigid-body.js";
import { Vec3 } from "../src/core/vec.js";
import { droneViewOf } from "../src/app/cockpit.js";
import { PLAYER_CONTROL_CODES } from "../src/learning/player-pilot.js";

const rectsOverlap = (a: { x0: number; x1: number; y0: number; y1: number },
                      b: { x0: number; x1: number; y0: number; y1: number }):
    boolean => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

section("T22 shared taxiway/apron geometry");
{
  const threshold = TAXIWAYS.find((t) => t.id === "threshold")!;
  const midfield = TAXIWAYS.find((t) => t.id === "midfield")!;
  const apronT = APRONS.find((a) => a.id === "threshold")!;
  const apronM = APRONS.find((a) => a.id === "midfield")!;
  const insideField = (x: number, y: number): boolean => {
    const fx = (x - AIRFIELD.cx) / AIRFIELD.rx;
    const fy = y / AIRFIELD.ry;
    return fx * fx + fy * fy < 1.0;
  };
  check("two taxiways connect both runway edges to two aprons",
    TAXIWAYS.length >= 2 && APRONS.length >= 2
    && threshold.x1 - threshold.x0 === 24
    && midfield.x1 - midfield.x0 === 24
    && threshold.y0 === RUNWAY.half
    && midfield.y1 === -RUNWAY.half
    && threshold.y1 === apronT.y0
    && midfield.y0 === apronM.y1
    && threshold.x0 >= apronT.x0 && threshold.x1 <= apronT.x1
    && midfield.x0 >= apronM.x0 && midfield.x1 <= apronM.x1
    && insideField(threshold.x0, threshold.y0)
    && insideField(threshold.x1, threshold.y1)
    && insideField(midfield.x0, midfield.y0)
    && insideField(midfield.x1, midfield.y1)
    && insideField(apronT.x0, apronT.y1)
    && insideField(apronM.x1, apronM.y0));
  const towerRects = CONTROL_TOWER_BOXES.map((box) => ({
    x0: box.x - box.width / 2, x1: box.x + box.width / 2,
    y0: box.y - box.depth / 2, y1: box.y + box.depth / 2,
  }));
  check("taxiways and aprons stay clear of the control tower",
    [...TAXIWAYS, ...APRONS].every((surface) =>
      towerRects.every((tower) => !rectsOverlap(surface, tower))));
  check("paved-surface helpers distinguish runway, taxiway and apron",
    isOnTaxiway(-28, 55) && isOnTaxiway(780, -55)
    && isOnApron(-20, 140) && isOnApron(780, -140)
    && !isOnRunway(-28, 55) && !isOnRunway(780, -55)
    && isOnRunway(100, 0)
    && isOnPaved(100, 0) && isOnPaved(-28, 55) && isOnPaved(-20, 140)
    && !isOnPaved(500, 300));
  const land = new LandUse();
  const flora = new Flora(land);
  const trees: TreeSpot[] = [];
  const boulders: BoulderSpot[] = [];
  const houses: HouseSpot[] = [];
  flora.treesNear(-200, -250, 950, 250, trees);
  flora.bouldersNear(-200, -250, 950, 250, boulders);
  flora.housesNear(-200, -250, 950, 250, houses);
  check("no trees, boulders or houses spawn on paved airfield surfaces",
    trees.every((t) => !isOnPaved(t.x, t.y))
    && boulders.every((b) => !isOnPaved(b.x, b.y))
    && houses.every((h) => !isOnPaved(h.x, h.y)));
}

section("T22 paved ground rendering (CPU + GPU parity)");
{
  const ground = new Ground();
  const taxiCentre = ground.sample(-28, 55, 1, 0, 0, 1, 100, 50);
  const apron = ground.sample(-20, 140, 1, 0, 0, 1, 100, 50);
  const grass = ground.sample(-28, 220, 1, 0, 0, 1, 100, 50);
  const runway = ground.sample(100, 0, 1, 0, 0, 1, 100, 50);
  check("CPU ground paints yellow taxiway centreline and apron tarmac",
    taxiCentre[0] > 200 && taxiCentre[1] > 170 && taxiCentre[2] < 110
    && JSON.stringify(taxiCentre) !== JSON.stringify(grass)
    && JSON.stringify(apron) !== JSON.stringify(grass)
    && JSON.stringify(runway) !== JSON.stringify(apron));
  const wgsl = readFileSync(
    new URL("../../imperfect-graphics/src/core/wgsl.ts",
      import.meta.url).pathname, "utf8");
  const groundSource = readFileSync(
    new URL("../../src/app/ground.ts", import.meta.url).pathname, "utf8");
  check("GPU shader mirrors taxiway/apron geometry, colours and markings",
    wgsl.includes("const TAXI_T = vec4f(-40.0, -16.0, 15.0, 95.0);")
    && wgsl.includes("const TAXI_M = vec4f(768.0, 792.0, -100.0, -15.0);")
    && wgsl.includes("const APRON_T = vec4f(-120.0, 80.0, 95.0, 185.0);")
    && wgsl.includes("const APRON_M = vec4f(700.0, 860.0, -185.0, -100.0);")
    && wgsl.includes("fn taxiwayShade(")
    && wgsl.includes("fn apronShade(")
    && wgsl.includes("const TAXI_YELLOW = vec3f(232.0, 197.0, 71.0)")
    && wgsl.includes("const APRON_WHITE = vec3f(220.0, 224.0, 220.0)")
    && wgsl.includes("pavedRectCoverage(p, wU, wV, TAXI_T)")
    && wgsl.includes("pavedRectCoverage(p, wU, wV, APRON_M)")
    && groundSource.includes("private static taxiwayShade(")
    && groundSource.includes("private static apronShade(")
    && groundSource.includes("for (const taxiway of TAXIWAYS)")
    && groundSource.includes("for (const apron of APRONS)"));
}

section("T22 airport lights and aircraft headlights");
{
  const kinds = new Set(AIRPORT_LIGHTS.map((light) => light.kind));
  const blue = AIRPORT_LIGHTS.filter((l) => l.kind === "taxi-edge");
  const green = AIRPORT_LIGHTS.filter((l) => l.kind === "taxi-center");
  const pools = AIRPORT_LIGHTS.filter((l) => l.kind === "apron-flood"
    && l.radius !== undefined);
  check("deterministic airport lights cover taxiway, runway and apron kinds",
    kinds.has("taxi-edge") && kinds.has("taxi-center")
    && kinds.has("runway-edge") && kinds.has("runway-threshold")
    && kinds.has("runway-end") && kinds.has("apron-flood")
    && blue.length > 0 && green.length > 0
    && blue.every((l) => l.color[2] > l.color[0])
    && green.every((l) => l.color[1] > l.color[0])
    && pools.length === AIRPORT_FLOOD_POLES.length
    && pools.every((l) => (l.radius ?? 0) >= 30)
    && AIRPORT_LIGHTS === AIRPORT_LIGHTS);
  check("floodlight poles are clear of paved aircraft paths",
    AIRPORT_FLOOD_POLES.length >= 4
    && AIRPORT_FLOOD_POLES.every((pole) =>
      !isOnPaved(pole.x, pole.y)
      && !isOnTaxiway(pole.x, pole.y)
      && !isOnApron(pole.x, pole.y)
      && !isOnRunway(pole.x, pole.y)));
  check("lights are lit at night/dusk/dawn and off/subtle at noon",
    airportLightLevel("night") > 0.8
    && airportLightLevel("dusk") > 0.5
    && airportLightLevel("dawn") > 0.5
    && airportLightLevel("noon") <= 0.05
    && airportLightLevel("sunrise") > 0
    && airportLightLevel("sunset") > 0
    && aircraftHeadlightLevel("night") > 0.8
    && aircraftHeadlightLevel("dusk") > 0.5
    && aircraftHeadlightLevel("dawn") > 0.5
    && aircraftHeadlightLevel("noon") > 0 && aircraftHeadlightLevel("noon") <= 0.25);
  const body = new RigidBody(new Vec3(0, 0, 0), new Vec3(0, 0, 0));
  const aircraft = new Aircraft(body);
  const before = body.position.z;
  const turnedOn = aircraft.toggleHeadlights();
  const stateOn = aircraft.headlightsOn;
  const entry = {
    label: "Aircraft", aircraft, hand: { choices: null, fresh: false },
    trail: [], flying: true, dead: false,
  };
  const viewOn = droneViewOf(entry);
  const turnedOff = aircraft.toggleHeadlights();
  const stateOff = aircraft.headlightsOn;
  const viewOff = droneViewOf(entry);
  const fresh = new Aircraft(new RigidBody(new Vec3(0, 0, 0),
    new Vec3(0, 0, 0)));
  check("H headlight state lives on the aircraft, resets on respawn and reaches DroneView",
    Boolean(turnedOn) && stateOn
    && viewOn.headlightsOn
    && !turnedOff && !stateOff
    && !viewOff.headlightsOn
    && !fresh.headlightsOn
    && body.position.z === before);
  const spot = headlightSpot({
    x: 0, y: 0, z: 5, fwdX: 1, fwdY: 0, pitch: 0,
  }, () => 0);
  const highSpot = headlightSpot({
    x: 0, y: 0, z: 500, fwdX: 1, fwdY: 0, pitch: 0,
  }, () => 0);
  const landing = C172_HEADLIGHT_MOUNTS.find((m) => m.id === "landing")!;
  const taxi = C172_HEADLIGHT_MOUNTS.find((m) => m.id === "taxi")!;
  check("headlight cone projects a ground spot ahead along the nose",
    spot !== null && spot.x > 10 && Math.abs(spot.y) < 1e-6
    && Math.abs(spot.z) < 1e-6 && spot.radius >= 2.5
    && highSpot !== null && highSpot.x > spot.x
    && headlightSpot({ x: 0, y: 0, z: 5, fwdX: 1, fwdY: 0, pitch: 0 },
      () => 0, 1) === null);
  check("C172 dual spot lights mount in the left wing leading edge per POH",
    C172_HEADLIGHT_MOUNTS.length === 2
    && landing.y > 2.54 && landing.y < taxi.y && taxi.y <= 3.0
    && landing.x > 0.3 && taxi.x === landing.x
    && Math.abs(landing.z - landing.y * Math.tan(1.5 * Math.PI / 180)) < 1e-9
    && Math.abs(taxi.z - taxi.y * Math.tan(1.5 * Math.PI / 180)) < 1e-9
    && landing.downTilt < taxi.downTilt
    && landing.maxRange > taxi.maxRange);
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const cockpit = readFileSync(
    new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  check("H key handling and cockpit beam/indicator are wired",
    PLAYER_CONTROL_CODES.includes("KeyH")
    && main.includes('event.code === "KeyH"')
    && main.includes("!event.repeat")
    && main.includes("toggleHeadlights()")
    && cockpit.includes("function drawAirportLights(")
    && cockpit.includes("function drawAircraftHeadlight(")
    && cockpit.includes("headlightSpot(")
    && cockpit.includes("C172_HEADLIGHT_MOUNTS")
    && cockpit.includes("airportLightLevel(RENDER_STATE.tod)")
    && cockpit.includes("aircraftHeadlightLevel(RENDER_STATE.tod)")
    && cockpit.includes("LIGHTS ON")
    && html.includes("H headlights"));
}

finish("taxiways-aprons.test");
