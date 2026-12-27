/**
 * Player flaps and wheel brakes: separate flap lifting surfaces with wing
 * area conservation, four-detent actuator/Vfe limits, main-wheel braking
 * through the shared tyre friction circle, and aircraft-level ground/flight
 * integration.
 */
import { check, finish, section } from "./harness.js";
import { Vec3 } from "../src/core/vec.js";
import { AeroTables, evaluateAero } from "../src/physics/aero.js";
import { densityAt } from "../src/physics/atmosphere.js";
import { Aircraft } from "../src/physics/aircraft.js";
import {
  GEAR_DATUM_HEIGHT_M, GearContact,
  NOSE_WHEEL_STEER_MAX_RAD, NOSE_WHEEL_STEER_WITH_BRAKE_MAX_RAD,
} from "../src/physics/gear.js";
import { RigidBody } from "../src/physics/rigid-body.js";
import { SurfacesState } from "../src/physics/surfaces.js";
import {
  FLAP_POSITIONS_DEG, FLAP_SLEW_RATE_RAD_S, FLAP_VFE_MPS, FlapActuator,
} from "../src/physics/flaps.js";
import {
  WHEEL_BRAKE_SLEW_RATE_PER_S, WheelBrakeActuator,
} from "../src/physics/wheel-brakes.js";
import {
  NEUTRAL_AUXILIARY_TARGETS,
  type AuxiliaryControlTargets,
} from "../src/physics/auxiliary-controls.js";
import {
  PLAYER_CONTROL_CODES, PlayerInput, PlayerPilot, PlayerOverlay,
} from "../src/learning/player-pilot.js";
import type { PilotSighting } from "../src/learning/pilot-contracts.js";
import { surfaceAoAsFromDiag } from "../src/app/control-trace.js";

const DEG = Math.PI / 180.0;
const KNOTS = 0.514444;

function aeroAt(flapRad: number, alpha = 0.05, speed = 24.0) {
  const tables = new AeroTables();
  const forward = new Vec3(1, 0, 0);
  const left = new Vec3(0, 1, 0);
  const up = new Vec3(0, 0, 1);
  const velocity = new Vec3(speed * Math.cos(alpha), 0,
    -speed * Math.sin(alpha));
  return evaluateAero(velocity, forward, left, up, {
    positions: [0, 0.05, 0, 0.5], flapRad,
  }, tables);
}

section("flap actuator detents, slew rate and Vfe limits");
{
  const actuator = new FlapActuator();
  check("flap selector begins at the clean detent",
    actuator.selector === 0 && actuator.positionDegrees === 0);
  actuator.command(1, 0.01, 0.0);
  check("flap actuator slews at its bounded motor rate",
    Math.abs(actuator.positionDegrees
      - FLAP_SLEW_RATE_RAD_S * 0.01 / DEG) < 1e-9
    && actuator.positionDegrees < FLAP_POSITIONS_DEG[1]!);
  for (let tick = 0; tick < 200; tick++) actuator.command(1, 0.01, 0.0);
  check("actuator settles on the selected 10 degree detent",
    Math.abs(actuator.positionDegrees - 10.0) < 1e-9
    && actuator.selectedDegrees === 10.0);
  actuator.command(99, 0.01, 0.0);
  check("selector clamps to the four physical detents",
    actuator.selector === 3);
  actuator.command(-4, 0.01, 0.0);
  check("selector clamps below to the clean detent",
    actuator.selector === 0);

  const fast = new FlapActuator();
  const aboveVfe10 = FLAP_VFE_MPS[1]! + 4.0;
  for (let tick = 0; tick < 300; tick++) {
    fast.command(1, 0.01, aboveVfe10);
  }
  check("flap extension is inhibited above 10 degree Vfe",
    fast.selector === 1 && fast.positionDegrees < 1e-9);
  for (let tick = 0; tick < 300; tick++) {
    fast.command(2, 0.01, 50.0);   // ~97 kt: allows 10°, not 20°
  }
  check("20 degree extension is inhibited between 110 and 85 KIAS",
    fast.selector === 2 && Math.abs(fast.positionDegrees - 10.0) < 1e-6);
  for (let tick = 0; tick < 400; tick++) {
    fast.command(2, 0.01, 40.0);   // below 85 kt
  }
  check("20 degree detent extends once below 85 KIAS",
    Math.abs(fast.positionDegrees - 20.0) < 1e-6);
  for (let tick = 0; tick < 300; tick++) {
    fast.command(3, 0.01, 50.0);
  }
  check("30 degree extension is also blocked above 85 KIAS from 20°",
    Math.abs(fast.positionDegrees - 20.0) < 1e-6);
  for (let tick = 0; tick < 400; tick++) {
    fast.command(0, 0.01, 60.0);
  }
  check("flap retraction remains available above Vfe",
    fast.selector === 0 && fast.positionDegrees < 1e-9);
  check("Vfe table uses 110 KIAS (10°) and 85 KIAS (20°/30°)",
    Math.abs(FLAP_VFE_MPS[1]! - 110 * KNOTS) < 1e-9
    && Math.abs(FLAP_VFE_MPS[2]! - 85 * KNOTS) < 1e-9
    && Math.abs(FLAP_VFE_MPS[3]! - 85 * KNOTS) < 1e-9);
}

section("flap aerodynamics: separate points and conserved wing area");
{
  const tables = new AeroTables();
  const specs = tables.liftingSurfaces;
  const areaOf = (name: string): number =>
    specs.find((spec) => spec.name === name)?.area ?? 0.0;
  const leftTotal = areaOf("left_wing") + areaOf("left_aileron")
    + areaOf("left_flap");
  const rightTotal = areaOf("right_wing") + areaOf("right_aileron")
    + areaOf("right_flap");
  check("whole wing area is wing + aileron + flap on each side",
    Math.abs(leftTotal - tables.wingArea * 0.5) < 1e-9
    && Math.abs(rightTotal - tables.wingArea * 0.5) < 1e-9
    && areaOf("left_wing") < tables.wingArea * 0.5 - tables.aileronArea
    && areaOf("right_wing") < tables.wingArea * 0.5 - tables.aileronArea);
  const leftWingSpec = specs.find((spec) => spec.name === "left_wing")!;
  const leftFlapSpec = specs.find((spec) => spec.name === "left_flap")!;
  const panelArea = leftWingSpec.area + leftFlapSpec.area;
  const panelCentroidX = (leftWingSpec.area * leftWingSpec.position[0]
    + leftFlapSpec.area * leftFlapSpec.position[0]) / panelArea;
  const panelCentroidY = (leftWingSpec.area * leftWingSpec.position[1]
    + leftFlapSpec.area * leftFlapSpec.position[1]) / panelArea;
  check("flap station preserves the wing centroid on the wing line",
    Math.abs(panelCentroidX) < 1e-12
    && Math.abs(panelCentroidY - tables.wingspan * 0.22) < 1e-9);
  const neutral = aeroAt(0.0);
  const omitted = evaluateAero(
    new Vec3(24.0 * Math.cos(0.05), 0, -24.0 * Math.sin(0.05)),
    new Vec3(1, 0, 0), new Vec3(0, 1, 0), new Vec3(0, 0, 1),
    { positions: [0, 0.05, 0, 0.5] }, tables,
  );
  check("neutral flap evaluation is independent of helper path",
    neutral.diag.lift === omitted.diag.lift
    && neutral.diag.drag === omitted.diag.drag
    && neutral.pointForces.length === 11
    && neutral.pointForces.map((point) => point.name).join("|")
      === "left_wing|left_aileron|right_wing|right_aileron|stabilizer|elevator|vertical_stabilizer|left_flap|right_flap|thrust|cg");
  const names = neutral.diag.surfaces.map((surface) => surface.name);
  check("ten lifting surfaces are diagnosed, including both flaps",
    neutral.diag.surfaces.length === 10
    && names.includes("left_flap") && names.includes("right_flap"));
  const neutralFlap = neutral.diag.surfaces.find(
    (surface) => surface.name === "left_flap")!;
  check("neutral flap carries its wing share with zero flap increment",
    neutralFlap.lift > 0 && neutralFlap.controlDeltaCl === 0
    && neutralFlap.controlDeflection === 0);
  const ten = aeroAt(10 * DEG);
  const thirty = aeroAt(30 * DEG);
  const tenFlap = ten.diag.surfaces.find(
    (surface) => surface.name === "left_flap")!;
  const thirtyFlap = thirty.diag.surfaces.find(
    (surface) => surface.name === "left_flap")!;
  check("deflected flaps add lift, drag and a nose-up pitching moment",
    ten.diag.lift > neutral.diag.lift
    && thirty.diag.lift > ten.diag.lift
    && thirty.diag.drag > ten.diag.drag
    && ten.diag.drag > neutral.diag.drag
    && ten.moment.y < neutral.moment.y
    && thirty.moment.y < ten.moment.y);
  check("left and right flap forces are separate wing-station point loads",
    tenFlap.lift > neutralFlap.lift
    && Math.abs(tenFlap.controlDeflection - 10 * DEG) < 1e-9
    && thirtyFlap.controlDeflection > tenFlap.controlDeflection
    && ten.pointForces.some((point) => point.name === "left_flap"
      && point.forceBody.length() > 0)
    && ten.pointForces.some((point) => point.name === "right_flap"
      && point.forceBody.length() > 0));
  const plotNeutral = surfaceAoAsFromDiag(neutral.diag);
  const plotThirty = surfaceAoAsFromDiag(thirty.diag);
  check("deflected flap local AoA follows the flap chord for plotting",
    thirtyFlap.alpha > tenFlap.alpha + 18 * DEG
    && plotNeutral.left_flap !== undefined
    && plotThirty.left_flap !== undefined
    && plotThirty.left_wing !== undefined
    && plotThirty.left_flap > plotThirty.left_wing + 0.25);
  const stalled = aeroAt(30 * DEG, 0.40);
  const stalledFlap = stalled.diag.surfaces.find(
    (surface) => surface.name === "left_flap")!;
  check("a stalled wing flap sheds lift and reports flap stall loss",
    stalledFlap.stalled && stalledFlap.flapStall
    && stalledFlap.flapLoss > 0);
}

section("wheel brake actuator and contact-patch forces");
{
  const brakes = new WheelBrakeActuator();
  brakes.command(1.0, 0.0, 0.01);
  check("wheel brake actuator ramps at its bounded slew rate",
    Math.abs(brakes.left - WHEEL_BRAKE_SLEW_RATE_PER_S * 0.01) < 1e-9
    && brakes.right === 0);
  for (let tick = 0; tick < 100; tick++) brakes.command(1.0, 0.25, 0.01);
  check("brake demands clamp to 0..1 independently",
    Math.abs(brakes.left - 1.0) < 1e-9
    && Math.abs(brakes.right - 0.25) < 1e-9);
  brakes.reset();
  check("brake actuator reset releases both wheels",
    brakes.left === 0 && brakes.right === 0);

  const gear = new GearContact();
  const forward = new Vec3(1, 0, 0);
  const left = new Vec3(0, 1, 0);
  const up = new Vec3(0, 0, 1);
  const position = new Vec3(0, 0, GEAR_DATUM_HEIGHT_M);
  const evaluate = (velocity: Vec3, brakeLeft: number, brakeRight: number) =>
    gear.evaluate(position, velocity, forward, left, up,
      [0, 0, 0], GEAR_DATUM_HEIGHT_M, brakeLeft, brakeRight);
  const leftOnly = evaluate(new Vec3(10, 0, 0), 1.0, 0.0);
  const leftWheel = leftOnly.wheels.find(
    (wheel) => wheel.name === "gear_main_left")!;
  const rightWheel = leftOnly.wheels.find(
    (wheel) => wheel.name === "gear_main_right")!;
  const noseWheel = leftOnly.wheels.find(
    (wheel) => wheel.name === "gear_nose")!;
  const yawMomentOf = (
    result: ReturnType<GearContact["evaluate"]>,
  ): number => result.pointForces.reduce(
    (sum, point) => sum + point.positionBody.cross(point.forceBody).z, 0.0);
  check("left brake pushes backwards only at the left main contact patch",
    leftWheel.brakeDemand === 1 && rightWheel.brakeDemand === 0
    && noseWheel.brakeDemand === 0
    && leftWheel.brakeForce < -0.8 * leftWheel.brakingFrictionLimit
    && rightWheel.brakeForce === 0 && noseWheel.brakeForce === 0
    && Math.abs(leftWheel.brakeForce)
      <= leftWheel.brakingFrictionLimit + 1e-6);
  check("left-only braking creates a left-yaw point-force moment",
    yawMomentOf(leftOnly) > 1000);
  const rightOnly = evaluate(new Vec3(10, 0, 0), 0.0, 1.0);
  check("right-only braking mirrors the yaw moment",
    yawMomentOf(rightOnly) < -1000);
  const both = evaluate(new Vec3(10, 0, 0), 1.0, 1.0);
  check("symmetric braking cancels yaw and brakes both main wheels",
    Math.abs(yawMomentOf(both)) < 1e-6
    && both.wheels.filter((wheel) => wheel.name.startsWith("gear_main"))
      .every((wheel) => wheel.brakeForce < -1000));
  const sliding = evaluate(new Vec3(10, 1.0, 0), 1.0, 1.0);
  check("braking and lateral forces share the tyre friction circle",
    sliding.wheels.filter((wheel) => wheel.name.startsWith("gear_main"))
      .every((wheel) => {
        const total = Math.hypot(wheel.longitudinalForce,
          wheel.lateralForce);
        const limit = wheel.brakingFrictionLimit;
        return wheel.frictionUtilization <= 1.0 + 1e-9
          && total <= limit + 1e-6
          && wheel.brakeForce !== 0;
      }));
  check("no-brake contact keeps the original rolling contact model",
    evaluate(new Vec3(10, 0, 0), 0.0, 0.0).wheels.every(
      (wheel) => wheel.brakeForce === 0));

  // Per-wheel spring/damper contact on the height map.
  const flat = (_x: number, _y: number): number => 0;
  const atDatum = gear.evaluate(position, Vec3.zero(), forward, left, up,
    [0, 0, 0], GEAR_DATUM_HEIGHT_M, 0, 0, 0, flat);
  const lowered = gear.evaluate(
    new Vec3(0, 0, GEAR_DATUM_HEIGHT_M - 0.02), Vec3.zero(),
    forward, left, up, [0, 0, 0], GEAR_DATUM_HEIGHT_M, 0, 0, 0, flat);
  const raised = gear.evaluate(
    new Vec3(0, 0, GEAR_DATUM_HEIGHT_M + 0.05), Vec3.zero(),
    forward, left, up, [0, 0, 0], GEAR_DATUM_HEIGHT_M, 0, 0, 0, flat);
  const normalSum = atDatum.wheels.reduce((sum, wheel) =>
    sum + wheel.normalForce, 0);
  const loweredSum = lowered.wheels.reduce((sum, wheel) =>
    sum + wheel.normalForce, 0);
  check("gear springs carry static load and compress/extend with height",
    atDatum.wheels.length === 3 && normalSum > 0
    && Math.abs(normalSum - gear.config.mass * 9.80665) < 1.0
    && lowered.wheels.every((wheel, index) =>
      wheel.compression > atDatum.wheels[index]!.compression)
    && loweredSum > normalSum + 100
    && raised.wheels.length === 0);
  check("C172S nosewheel steering is 10 deg pedals / 30 deg with brake",
    Math.abs(NOSE_WHEEL_STEER_MAX_RAD - 10 * DEG) < 1e-12
    && Math.abs(NOSE_WHEEL_STEER_WITH_BRAKE_MAX_RAD - 30 * DEG) < 1e-12);
  check("wheel contact diagnostics carry each wheel's static compression",
    atDatum.wheels.every((wheel, index) =>
      Math.abs(wheel.staticCompression
        - gear.wheels[index]!.staticCompression) < 1e-12));
  const slope = (x: number, _y: number): number => 0.05 * x;
  const sloped = gear.evaluate(position, Vec3.zero(), forward, left, up,
    [0, 0, 0], GEAR_DATUM_HEIGHT_M, 0, 0, 0, slope);
  const slopedNose = sloped.wheels.find((wheel) => wheel.name === "gear_nose")!;
  const slopedMain = sloped.wheels.find((wheel) =>
    wheel.name === "gear_main_left")!;
  const slopedForce = sloped.pointForces.reduce((sum, point) =>
    sum.add(point.forceBody), Vec3.zero());
  check("each wheel samples the terrain height map and local ground normal",
    sloped.wheels.length === 3
    && slopedNose.compression > slopedMain.compression
    && Math.abs(slopedForce.x) > 100
    && Math.abs(slopedForce.z - normalSum) < 200);

  // Stationary rudder must not rotate the aircraft; rolling steering does.
  const stationary = new RigidBody(
    new Vec3(0, 0, GEAR_DATUM_HEIGHT_M), Vec3.zero());
  stationary.engineOn = false;
  const stationaryServos = new SurfacesState();
  for (let tick = 0; tick < 200; tick++) {
    stationaryServos.command(Float64Array.of(0, 0, 1.0, 0), 0.01);
    stationary.step(stationaryServos, 0.01, undefined, undefined,
      GEAR_DATUM_HEIGHT_M, undefined, flat);
  }
  const stationaryHeading = Math.atan2(
    stationary.bodyAxes[0].y, stationary.bodyAxes[0].x);
  check("stationary rudder input produces no yaw or turn",
    Math.abs(stationaryHeading) < 1e-4
    && Math.abs(stationary.rateR) < 1e-4
    && Math.abs(stationary.position.x) < 1e-4
    && Math.abs(stationary.position.y) < 1e-4);
  const steerHeading = (rudder: number): number => {
    const rolling = new RigidBody(
      new Vec3(0, 0, GEAR_DATUM_HEIGHT_M), new Vec3(10, 0, 0));
    const servos = new SurfacesState();
    for (let tick = 0; tick < 100; tick++) {
      servos.command(Float64Array.of(0, 0, rudder, 0), 0.01);
      rolling.step(servos, 0.01, undefined, undefined,
        GEAR_DATUM_HEIGHT_M, undefined, flat);
    }
    return Math.atan2(rolling.bodyAxes[0].y, rolling.bodyAxes[0].x);
  };
  check("rolling nose-wheel steering turns through tyre contact forces",
    steerHeading(0.2) < -0.01 && steerHeading(-0.2) > 0.01);
}

section("aircraft-level taxi, takeoff, flight and landing");
{
  const dt = 0.01;
  const neutralRun = (brakes: AuxiliaryControlTargets, ticks: number) => {
    const body = new RigidBody(
      new Vec3(0, 0, GEAR_DATUM_HEIGHT_M), new Vec3(8, 0, 0));
    const aircraft = new Aircraft(body);
    const commands = Float64Array.of(0, 0, 0, 0);
    for (let tick = 0; tick < ticks; tick++) {
      aircraft.command(commands, dt, brakes);
      aircraft.step(dt, body.position.z);
    }
    return aircraft;
  };
  const coast = neutralRun(NEUTRAL_AUXILIARY_TARGETS, 100);
  const braked = neutralRun({
    flapSelector: 0, brakeLeft: 1.0, brakeRight: 1.0,
  }, 100);
  check("runway braking decelerates faster than coasting",
    braked.body.velocity.x < coast.body.velocity.x - 1.0
    && braked.body.lastGearDiag.length === 3
    && braked.body.lastGearDiag.filter((wheel) =>
      wheel.name.startsWith("gear_main"))
      .every((wheel) => wheel.brakeForce < 0));
  const leftDiff = neutralRun({
    flapSelector: 0, brakeLeft: 1.0, brakeRight: 0.0,
  }, 80);
  const rightDiff = neutralRun({
    flapSelector: 0, brakeLeft: 0.0, brakeRight: 1.0,
  }, 80);
  const headingOf = (aircraft: Aircraft): number =>
    Math.atan2(aircraft.body.bodyAxes[0].y, aircraft.body.bodyAxes[0].x);
  check("independent braking yaws the aircraft in opposite directions",
    leftDiff.body.rateR > 0 && rightDiff.body.rateR < 0
    && headingOf(leftDiff) > headingOf(rightDiff) + 0.01);

  const takeoff = new RigidBody(
    new Vec3(0, 0, GEAR_DATUM_HEIGHT_M), new Vec3(0, 0, 0));
  const takeoffAircraft = new Aircraft(takeoff);
  for (let tick = 0; tick < 200; tick++) {
    takeoffAircraft.command(Float64Array.of(0, 0, 0, 1.0), dt, {
      flapSelector: 1, brakeLeft: 0, brakeRight: 0,
    });
    takeoffAircraft.step(dt, takeoff.position.z);
  }
  check("takeoff roll accelerates and extends the selected flap detent",
    takeoff.velocity.x > 1.0
    && takeoffAircraft.flapSelector === 1
    && takeoffAircraft.flapPositionDegrees > 9.0
    && takeoffAircraft.flapPositionDegrees <= 10.0 + 1e-9);

  const flight = new RigidBody(
    new Vec3(0, 0, 300), new Vec3(30, 0, 0));
  const flightAircraft = new Aircraft(flight);
  for (let tick = 0; tick < 600; tick++) {
    flightAircraft.command(Float64Array.of(0, 0.04, 0, 0.5), dt, {
      flapSelector: 3, brakeLeft: 0, brakeRight: 0,
    });
    flightAircraft.step(dt, 1000);
  }
  const flapDiag = flightAircraft.body.lastDiag?.surfaces.find(
    (surface) => surface.name === "left_flap");
  check("flaps reach 30° in flight and add wing-station force",
    Math.abs(flightAircraft.flapPositionDegrees - 30.0) < 1e-6
    && flapDiag !== undefined && flapDiag.lift > 0
    && flapDiag.controlDeltaCl > 0);

  const cruiseSpeed = 80.0 / 2.23694;
  const cruiseTables = new AeroTables();
  const cruiseAlpha = (2.0 * cruiseTables.mass * 9.81)
    / (densityAt(1000) * cruiseSpeed * cruiseSpeed * cruiseTables.wingArea);
  const trimmedFlapRun = (selector: number): Aircraft => {
    const body = new RigidBody(
      new Vec3(0, 0, 1000), new Vec3(cruiseSpeed, 0, 0),
      0, -(cruiseAlpha - cruiseTables.cl0) / cruiseTables.clAlpha, 0);
    const aircraft = new Aircraft(body);
    const commands = Float64Array.of(0, 0.05, 0, 0.8);
    for (let tick = 0; tick < 300; tick++) {
      aircraft.command(commands, dt, {
        flapSelector: selector, brakeLeft: 0, brakeRight: 0,
      });
      aircraft.step(dt, 1000);
    }
    return aircraft;
  };
  const cruiseNeutral = trimmedFlapRun(0);
  const cruiseFlaps = trimmedFlapRun(3);
  check("extending flaps balloons the trimmed aircraft: VSI rises and nose stays up",
    cruiseFlaps.body.velocity.z > cruiseNeutral.body.velocity.z + 1.0
    && cruiseFlaps.body.velocity.z > 0.5
    && cruiseFlaps.pitch > cruiseNeutral.pitch);

  const fastFlight = new RigidBody(
    new Vec3(0, 0, 300), new Vec3(60, 0, 0));
  const fastAircraft = new Aircraft(fastFlight);
  for (let tick = 0; tick < 100; tick++) {
    fastAircraft.command(Float64Array.of(0, 0, 0, 0.5), dt, {
      flapSelector: 3, brakeLeft: 0, brakeRight: 0,
    });
    fastAircraft.step(dt, 1000);
  }
  check("flaps will not extend above Vfe in fast flight",
    fastAircraft.flapSelector === 3
    && fastAircraft.flapPositionDegrees < 1e-9);

  const landing = new RigidBody(
    new Vec3(0, 0, GEAR_DATUM_HEIGHT_M), new Vec3(15, 0, 0));
  const landingAircraft = new Aircraft(landing);
  for (let tick = 0; tick < 200; tick++) {
    landingAircraft.command(Float64Array.of(0, 0, 0, 0), dt, {
      flapSelector: 2, brakeLeft: 1.0, brakeRight: 1.0,
    });
    landingAircraft.step(dt, landing.position.z);
  }
  check("landing roll brakes hard through the main-wheel contact patches",
    landing.velocity.x < 11.5
    && landingAircraft.body.lastGearDiag.filter((wheel) =>
      wheel.name.startsWith("gear_main"))
      .every((wheel) => wheel.brakeForce < 0
        && wheel.frictionUtilization <= 1.0 + 1e-9));

  const neutralAux = new Aircraft(new RigidBody(
    new Vec3(0, 0, 50), new Vec3(10.5, 0, 0)));
  const directBody = new RigidBody(
    new Vec3(0, 0, 50), new Vec3(10.5, 0, 0));
  const servos = new SurfacesState();
  const commands = Float64Array.of(0, 0, 0, 0.15);
  for (let tick = 0; tick < 100; tick++) {
    neutralAux.command(commands, 0.02);
    neutralAux.step(0.02, Number.POSITIVE_INFINITY);
    servos.command(commands, 0.02);
    directBody.step(servos, 0.02, undefined,
      densityAt(directBody.position.z));
  }
  check("neutral auxiliary controls match the legacy direct body step",
    neutralAux.body.position.x === directBody.position.x
    && neutralAux.body.position.y === directBody.position.y
    && neutralAux.body.position.z === directBody.position.z
    && neutralAux.body.velocity.x === directBody.velocity.x
    && neutralAux.body.velocity.y === directBody.velocity.y
    && neutralAux.body.velocity.z === directBody.velocity.z);
}

section("player keyboard binds flaps and independent wheel brakes");
{
  const input = new PlayerInput();
  const pilot = new PlayerPilot(input);
  const sighting = { dt: 0.01 } as PilotSighting;
  let commands = Float64Array.of(0, 0, 0, 0.5);
  const step = (ticks: number): void => {
    for (let tick = 0; tick < ticks; tick++) {
      commands = pilot.step(sighting, commands);
    }
  };
  check("new player keys are captured control codes",
    ["KeyF", "KeyG", "KeyC", "KeyV", "KeyD", "KeyE"]
      .every((code) => PLAYER_CONTROL_CODES.includes(code))
    && !PLAYER_CONTROL_CODES.includes("KeyR"));
  input.setKey("KeyF", true);
  step(1);
  check("F selects the next flap detent on a press edge",
    pilot.auxiliaryTargets.flapSelector === 1);
  step(100);
  check("holding F does not skip flap detents",
    pilot.auxiliaryTargets.flapSelector === 1);
  input.setKey("KeyF", false);
  step(1);
  input.setKey("KeyF", true);
  step(1);
  input.setKey("KeyF", false);
  step(1);
  input.setKey("KeyF", true);
  step(1);
  input.setKey("KeyF", false);
  step(1);
  input.setKey("KeyF", true);
  step(1);
  input.setKey("KeyF", false);
  step(1);
  check("F steps through all four detents and clamps at 30°",
    pilot.auxiliaryTargets.flapSelector === 3);
  input.setKey("KeyG", true);
  step(1);
  input.setKey("KeyG", false);
  step(1);
  check("G selects the previous flap detent",
    pilot.auxiliaryTargets.flapSelector === 2);
  input.setKey("KeyC", true);
  step(1);
  check("C commands the left wheel brake only",
    pilot.auxiliaryTargets.brakeLeft === 1
    && pilot.auxiliaryTargets.brakeRight === 0);
  input.setKey("KeyV", true);
  step(1);
  check("C and V command both independent wheel brakes",
    pilot.auxiliaryTargets.brakeLeft === 1
    && pilot.auxiliaryTargets.brakeRight === 1);
  input.clear();
  step(1);
  check("releasing C/V releases both wheel brakes",
    pilot.auxiliaryTargets.brakeLeft === 0
    && pilot.auxiliaryTargets.brakeRight === 0);

  const overlayInput = new PlayerInput();
  const overlay = new PlayerOverlay(overlayInput);
  let output = Float64Array.of(0, 0, 0, 0.5);
  overlayInput.setKey("KeyF", true);
  overlayInput.setKey("KeyC", true);
  output = overlay.step(sighting, output);
  check("Pair: Player overlay also receives flap/brake targets",
    overlay.auxiliaryTargets.flapSelector === 1
    && overlay.auxiliaryTargets.brakeLeft === 1
    && overlay.auxiliaryTargets.brakeRight === 0
    && output.length === 4);
  overlayInput.clear();
  overlay.reset();
  check("Pair: Player reset clears auxiliary selection",
    overlay.auxiliaryTargets.flapSelector === 0
    && overlay.auxiliaryTargets.brakeLeft === 0);
}

finish("auxiliary-controls.test");
