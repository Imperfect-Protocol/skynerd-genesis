/**
 * Per-scenario default sky mood and lens-flare family. Applied whenever the
 * user (or auto-advance) switches scenario so each scenario always starts
 * with its authored time-of-day and flare defaults.
 */
import type { TimeOfDay } from "imperfect-graphics";
import type { LensFlare } from "./render-state.js";
import {
  FREE_FLIGHT_1500_SCENARIO, FREE_FLIGHT_SCENARIO, WAVES_SCENARIO,
  isFreeFlightScenario,
} from "./scenario-options.js";
import { DEFAULT_PIC, DEFAULT_SECOND_SEAT } from "./seating.js";

export const SCENARIO_TIME_OF_DAY: Readonly<Record<string, TimeOfDay>> = {
  takeoff: "dawn",
  level_cruise: "night",
  climb_to_5000: "noon",
  descend_to_1000: "sunset",
  turn_left_180: "sunset",
  turn_right_180: "sunrise",
  head_to: "night",
  climbing_turn_left_180: "noon",
  climbing_turn_right_180: "night",
  descending_turn_left_180: "dusk",
  descending_turn_right_180: "dawn",
  steep_turn_left_180: "sunset",
  steep_turn_right_180: "sunrise",
  steep_climbing_turn_left_180: "noon",
  steep_climbing_turn_right_180: "night",
  steep_descending_turn_left_180: "dusk",
  steep_descending_turn_right_180: "dawn",
  stall_recovery: "noon",
  spin_recovery_left: "sunrise",
  spin_recovery_right: "sunset",
  comprehensive: "noon",
  [WAVES_SCENARIO]: "dusk",
  [FREE_FLIGHT_SCENARIO]: "dawn",
  [FREE_FLIGHT_1500_SCENARIO]: "noon",
};

export const MOOD_DEFAULT_FLARE: Readonly<Record<TimeOfDay, LensFlare>> = {
  dawn: "panavision",
  sunrise: "michaelbay",
  noon: "panavision",
  sunset: "michaelbay",
  dusk: "panavision",
  night: "none",
};

/** Per-scenario flare overrides (otherwise the mood's default flare). */
export const SCENARIO_FLARE: Readonly<Record<string, LensFlare>> = {
  [FREE_FLIGHT_1500_SCENARIO]: "michaelbay",
};

export interface ScenarioDefaults {
  readonly tod: TimeOfDay;
  readonly flare: LensFlare;
  readonly pic: string;
  readonly secondSeat: string;
}

export function scenarioDefaultsFor(scenario: string): ScenarioDefaults {
  const tod = SCENARIO_TIME_OF_DAY[scenario] ?? "sunset";
  const freeFlight = isFreeFlightScenario(scenario);
  return {
    tod,
    flare: SCENARIO_FLARE[scenario] ?? MOOD_DEFAULT_FLARE[tod],
    pic: freeFlight ? "player" : DEFAULT_PIC,
    secondSeat: freeFlight ? "none" : DEFAULT_SECOND_SEAT,
  };
}

export interface SeatingChoice {
  readonly pic: string;
  readonly secondSeat: string;
}

/** Apply scenario seating defaults only to seats the user has not changed. */
export function resolveSeatingDefaults(
  defaults: ScenarioDefaults,
  current: SeatingChoice,
  picChanged: boolean,
  secondSeatChanged: boolean,
): SeatingChoice {
  return {
    pic: picChanged ? current.pic : defaults.pic,
    secondSeat: secondSeatChanged ? current.secondSeat : defaults.secondSeat,
  };
}
