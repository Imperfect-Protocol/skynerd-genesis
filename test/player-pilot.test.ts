/**
 * Solo: Player — keyboard yoke, rudder and throttle.
 */
import { check, section, finish } from "./harness.js";
import {
  PLAYER_CONTROL_CODES, PlayerInput, PlayerOverlay, PlayerPilot, playerInput,
} from "../src/learning/player-pilot.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { SURFACE_LIMITS } from "../src/physics/surfaces.js";
import type { PilotSighting } from "../src/learning/pilot-contracts.js";

section("Solo: Player keyboard axes");
{
  const input = new PlayerInput();
  const pilot = new PlayerPilot(input);
  const sighting = { dt: 0.01 } as PilotSighting;
  let commands = Float64Array.from([0, 0, 0, 0.5]);
  const hold = (code: string, ticks: number = 120): void => {
    input.setKey(code, true);
    for (let tick = 0; tick < ticks; tick++) {
      commands = pilot.step(sighting, commands);
    }
    input.setKey(code, false);
    for (let tick = 0; tick < ticks; tick++) {
      commands = pilot.step(sighting, commands);
    }
  };

  hold("ArrowLeft");
  check("left arrow moves yoke left then returns to neutral",
    Math.abs(commands[0]!) < 0.05);
  input.setKey("ArrowLeft", false);
  // Without Shift the yoke keys command HALF the mechanical deflection.
  input.setKey("ArrowRight", true);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  const [ailMin, ailMax] = SURFACE_LIMITS[0]!;
  check("right arrow moves aileron right at half deflection",
    commands[0]! > 0.4 * ailMax && commands[0]! < 0.6 * ailMax);
  input.setKey("ShiftLeft", true);
  for (let tick = 0; tick < 150; tick++) commands = pilot.step(sighting, commands);
  check("Shift unlocks full aileron deflection",
    commands[0]! > 0.95 * ailMax);
  input.setKey("ShiftLeft", false);
  input.setKey("AltLeft", true);
  for (let tick = 0; tick < 200; tick++) commands = pilot.step(sighting, commands);
  check("Alt/Option gives fine quarter aileron deflection",
    commands[0]! > 0.15 * ailMax && commands[0]! < 0.35 * ailMax);
  input.setKey("AltLeft", false);
  input.setKey("ArrowRight", false);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("released yoke returns to neutral", Math.abs(commands[0]!) < 0.05);

  input.setKey("ArrowDown", true);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("down arrow pulls yoke back at half deflection (nose up)",
    commands[1]! > 0.4 * SURFACE_LIMITS[1]![1]
    && commands[1]! < 0.6 * SURFACE_LIMITS[1]![1]);
  check("down arrow lights the elevator-up direction",
    pilot.directions[1] === 1);
  input.setKey("ShiftRight", true);
  for (let tick = 0; tick < 150; tick++) commands = pilot.step(sighting, commands);
  check("Shift unlocks full elevator deflection",
    commands[1]! > 0.95 * SURFACE_LIMITS[1]![1]);
  input.setKey("ShiftRight", false);
  input.setKey("ArrowDown", false);
  input.setKey("ArrowUp", true);
  for (let tick = 0; tick < 150; tick++) commands = pilot.step(sighting, commands);
  check("up arrow pushes yoke forward (nose down)", commands[1]! < -0.2);
  check("up arrow lights the elevator-down direction",
    pilot.directions[1] === -1);
  input.setKey("ArrowUp", false);

  input.setKey("KeyZ", true);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("Z applies left rudder", commands[2]! < -0.25);
  input.setKey("KeyZ", false);
  input.setKey("KeyX", true);
  for (let tick = 0; tick < 150; tick++) commands = pilot.step(sighting, commands);
  check("X applies right rudder", commands[2]! > 0.25);
  input.setKey("KeyX", false);

  input.setKey("KeyQ", true);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("Q increases throttle", commands[3]! > 0.8);
  input.setKey("KeyQ", false);
  const heldThrottle = commands[3]!;
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("throttle holds when Q/A are released",
    Math.abs(commands[3]! - heldThrottle) < 1e-9);
  input.setKey("KeyA", true);
  for (let tick = 0; tick < 180; tick++) commands = pilot.step(sighting, commands);
  check("A decreases throttle", commands[3]! < 0.2);
  input.setKey("KeyA", false);
}

section("D/E add persistent elevator trim");
{
  const input = new PlayerInput();
  const pilot = new PlayerPilot(input);
  const sighting = { dt: 0.01 } as PilotSighting;
  let commands = Float64Array.from([0, 0, 0, 0.5]);
  input.setKey("KeyD", true);
  for (let tick = 0; tick < 200; tick++) commands = pilot.step(sighting, commands);
  check("D trims nose up (negative tab deflection)",
    pilot.trim < 0.0 && commands[1]! > 0.02);
  input.setKey("KeyD", false);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("trim persists after release",
    pilot.trim < 0.0 && commands[1]! > 0.02);
  input.setKey("KeyE", true);
  for (let tick = 0; tick < 300; tick++) commands = pilot.step(sighting, commands);
  check("E trims nose down (positive tab deflection pushes nose down)",
    pilot.trim > 0.0 && commands[1]! < 0.0);
  check("D and E are captured player keys",
    PLAYER_CONTROL_CODES.includes("KeyD") && PLAYER_CONTROL_CODES.includes("KeyE"));
}

section("PlayerPilot reseat preserves airborne trim");
{
  const input = new PlayerInput();
  const pilot = new PlayerPilot(input);
  const sighting = { dt: 0.01 } as PilotSighting;
  const trimmed = Float64Array.of(0.0, 0.02485, 0.0, 0.8);
  pilot.reseat(trimmed);
  let commands = Float64Array.from(trimmed);
  for (let tick = 0; tick < 50; tick++) {
    commands = pilot.step(sighting, commands);
  }
  check("reseat recovers trim from the current lever state",
    Math.abs(commands[0]!) < 1e-9
    && Math.abs(commands[1]! - trimmed[1]!) < 1e-9
    && Math.abs(commands[2]!) < 1e-9
    && Math.abs(commands[3]! - trimmed[3]!) < 1e-9
    && pilot.trim < 0.0);
}

section("Solo: Player drives the flight-school aircraft");
{
  const show = FlightSchoolShow.withFreshPolicy();
  show.flyLesson("level_cruise");
  show.setControlsMode("player");
  playerInput.clear();
  playerInput.setKey("ArrowRight", true);
  for (let tick = 0; tick < 120; tick++) show.step();
  const aileron = show.aircraftEntry.aircraft.aileron;
  // No Shift held: half deflection, but clearly right of neutral.
  check("the keyboard moves the machine's aileron",
    aileron > 0.1 && aileron < 0.6 * SURFACE_LIMITS[0]![1]);
  const last = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("the player's controls appear on the live trace",
    last !== undefined && last.pic[0]! > 0.1);
  check("player keys light the cockpit AERT direction",
    show.aircraftEntry.hand.playerDirections?.[0] === 1);
  playerInput.clear();
  for (let tick = 0; tick < 120; tick++) show.step();
  check("releasing the arrow returns the aileron",
    Math.abs(show.aircraftEntry.aircraft.aileron) < 0.05);
}

section("Pair: Player adds the keyboard on top of the AI");
{
  const input = new PlayerInput();
  const overlay = new PlayerOverlay(input);
  const sighting = { dt: 0.01 } as PilotSighting;
  const base = Float64Array.of(0.10, 0.05, -0.05, 0.50);
  let output = overlay.step(sighting, base);
  check("with no keys Pair: Player leaves the AI controls untouched",
    Math.abs(output[0]! - base[0]!) < 1e-9
    && Math.abs(output[1]! - base[1]!) < 1e-9
    && Math.abs(output[2]! - base[2]!) < 1e-9
    && Math.abs(output[3]! - base[3]!) < 1e-9);
  input.setKey("ArrowRight", true);
  input.setKey("ArrowDown", true);
  input.setKey("KeyX", true);
  input.setKey("KeyQ", true);
  for (let tick = 0; tick < 100; tick++) output = overlay.step(sighting, base);
  check("player keys add aileron, elevator, rudder and throttle on top",
    output[0]! > base[0]! + 0.1
    && output[1]! > base[1]! + 0.1
    && output[2]! > base[2]! + 0.1
    && output[3]! > base[3]! + 0.2
    && output[0]! <= SURFACE_LIMITS[0]![1] + 1e-9
    && output[1]! <= SURFACE_LIMITS[1]![1] + 1e-9
    && output[2]! <= SURFACE_LIMITS[2]![1] + 1e-9
    && overlay.directions.join(",") === "1,1,1,1");
  input.clear();
  for (let tick = 0; tick < 150; tick++) output = overlay.step(sighting, base);
  check("released yoke and rudder spring back while throttle offset holds",
    Math.abs(output[0]! - base[0]!) < 1e-9
    && Math.abs(output[1]! - base[1]!) < 1e-9
    && Math.abs(output[2]! - base[2]!) < 1e-9
    && output[3]! > base[3]! + 0.2);

  const show = FlightSchoolShow.withFreshPolicy();
  show.flyLesson("level_cruise");
  show.setSeating("ai", "player");
  playerInput.clear();
  for (let tick = 0; tick < 40; tick++) show.step();
  const baseAileron = show.aircraftEntry.aircraft.handCommands[0]!;
  playerInput.setKey("ArrowRight", true);
  let peakAileron = -Infinity;
  for (let tick = 0; tick < 100; tick++) {
    show.step();
    peakAileron = Math.max(peakAileron,
      show.aircraftEntry.aircraft.handCommands[0]!);
  }
  // The player's offset must reach the aircraft (the ramp peak). The net
  // hand command may settle back near the AI's own counter-roll command:
  // the wings-level AI cancels a held full-deflection player input.
  check("Second Seat Player drives the AI aircraft with the keyboard on top",
    show.moment.controlsMode === "ai"
    && show.moment.secondSeatLabel === "Player"
    && peakAileron > baseAileron + 0.05
    && show.aircraftEntry.hand.playerDirections?.[0] === 1);
  playerInput.clear();
  for (let tick = 0; tick < 300; tick++) show.step();
  check("Pair: Player hands control back to the AI when keys release",
    Math.abs(show.aircraftEntry.aircraft.handCommands[0]! - baseAileron) < 0.05);
}

section("Player flaps and wheel brakes reach only the player's aircraft");
{
  const show = FlightSchoolShow.withFreshPolicy();
  show.flyLesson("level_cruise");
  show.setControlsMode("player");
  playerInput.clear();
  playerInput.setKey("KeyF", true);
  playerInput.setKey("KeyC", true);
  playerInput.setKey("KeyV", true);
  for (let tick = 0; tick < 200; tick++) show.step();
  const aircraft = show.aircraftEntry.aircraft;
  check("Solo: Player selects flaps and applies both wheel brakes",
    aircraft.flapSelector === 1
    && aircraft.flapPositionDegrees > 9.0
    && aircraft.brakeLeft > 0.9 && aircraft.brakeRight > 0.9
    && show.aircraftEntry.hand.flapSelector === 1
    && show.aircraftEntry.hand.brakeLeft === 1
    && show.aircraftEntry.hand.brakeRight === 1);
  playerInput.clear();
  for (let tick = 0; tick < 80; tick++) show.step();
  check("releasing brake keys releases the wheel brakes but holds flap detent",
    aircraft.brakeLeft < 0.05 && aircraft.brakeRight < 0.05
    && aircraft.flapSelector === 1
    && aircraft.flapPositionDegrees > 9.0);
  playerInput.setKey("KeyG", true);
  for (let tick = 0; tick < 20; tick++) show.step();
  playerInput.clear();
  check("G selects the previous flap detent on the aircraft",
    aircraft.flapSelector === 0);

  const pairShow = FlightSchoolShow.withFreshPolicy();
  pairShow.flyLesson("level_cruise");
  pairShow.setSeating("ai", "player");
  playerInput.clear();
  playerInput.setKey("KeyF", true);
  playerInput.setKey("KeyV", true);
  for (let tick = 0; tick < 40; tick++) pairShow.step();
  const pairAircraft = pairShow.aircraftEntry.aircraft;
  check("Pair: Player overlay drives the same machine's flaps and right brake",
    pairAircraft.flapSelector === 1
    && pairAircraft.brakeRight > 0.25
    && pairAircraft.brakeLeft < 0.05);
  playerInput.clear();

  const aiShow = FlightSchoolShow.withFreshPolicy();
  aiShow.flyLesson("level_cruise");
  aiShow.setControlsMode("instructor");
  for (let tick = 0; tick < 100; tick++) aiShow.step();
  const instructorAircraft = aiShow.aircraftEntry.aircraft;
  check("AI/instructor aircraft leaves flaps retracted and brakes released",
    instructorAircraft.flapSelector === 0
    && instructorAircraft.flapPositionDegrees === 0
    && instructorAircraft.brakeLeft === 0
    && instructorAircraft.brakeRight === 0);
}

finish("player-pilot.test");
