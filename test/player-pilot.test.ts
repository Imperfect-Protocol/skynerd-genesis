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
  input.setKey("ArrowRight", true);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("right arrow moves aileron right", commands[0]! > 0.2);
  input.setKey("ArrowRight", false);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("released yoke returns to neutral", Math.abs(commands[0]!) < 0.05);

  input.setKey("ArrowDown", true);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("down arrow pulls yoke back (nose up)", commands[1]! > 0.25);
  check("down arrow lights the elevator-up direction",
    pilot.directions[1] === 1);
  input.setKey("ArrowDown", false);
  input.setKey("ArrowUp", true);
  for (let tick = 0; tick < 150; tick++) commands = pilot.step(sighting, commands);
  check("up arrow pushes yoke forward (nose down)", commands[1]! < -0.25);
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
  check("D trims nose up", pilot.trim > 0.0 && commands[1]! > 0.08);
  input.setKey("KeyD", false);
  for (let tick = 0; tick < 100; tick++) commands = pilot.step(sighting, commands);
  check("trim persists after release",
    pilot.trim > 0.0 && commands[1]! > 0.05);
  input.setKey("KeyE", true);
  for (let tick = 0; tick < 300; tick++) commands = pilot.step(sighting, commands);
  check("E trims nose down", pilot.trim < 0.0 && commands[1]! < 0.0);
  check("D and E are captured player keys",
    PLAYER_CONTROL_CODES.includes("KeyD") && PLAYER_CONTROL_CODES.includes("KeyE"));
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
  check("the keyboard moves the machine's aileron",
    aileron > 0.2 && aileron <= SURFACE_LIMITS[0]![1] + 1e-9);
  const last = show.controlTrace.frames[show.controlTrace.frames.length - 1];
  check("the player's controls appear on the live trace",
    last !== undefined && last.ai[0]! > 0.2);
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
  show.setControlsMode("both-player");
  playerInput.clear();
  for (let tick = 0; tick < 40; tick++) show.step();
  const baseAileron = show.aircraftEntry.aircraft.handCommands[0]!;
  playerInput.setKey("ArrowRight", true);
  for (let tick = 0; tick < 100; tick++) show.step();
  check("Pair: Player drives the AI aircraft with the keyboard on top",
    show.moment.controlsMode === "both-player"
    && show.aircraftEntry.aircraft.handCommands[0]! > baseAileron + 0.05
    && show.aircraftEntry.hand.playerDirections?.[0] === 1);
  playerInput.clear();
  for (let tick = 0; tick < 300; tick++) show.step();
  check("Pair: Player hands control back to the AI when keys release",
    Math.abs(show.aircraftEntry.aircraft.handCommands[0]! - baseAileron) < 0.05);
}

finish("player-pilot.test");
