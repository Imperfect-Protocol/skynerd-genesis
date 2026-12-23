/**
 * THE PILOTS — compatibility facade for the pilot domain.
 *
 * The machine (physics/aircraft.ts) is SEALED: a pilot never touches
 * its components. The only path to its levers is the machine's
 * control-input method; a pilot reads the machine through the sighting
 * the flight hands it and produces the next tick's control inputs.
 */
export { InstructorHand } from "./instructor-hand.js";
export { InstructorPilot } from "./instructor-pilot.js";
export { AiPilot } from "./ai-pilot.js";
export {
  PlayerInput, PlayerOverlay, PlayerPilot, playerInput,
  PLAYER_CONTROL_CODES,
} from "./player-pilot.js";
export type {
  AiBrainState, AiPilotOptions, AiBrainCounts, AiIntent,
} from "./ai-pilot.js";
export type { Pilot, PilotSighting } from "./pilot-contracts.js";
