/**
 * Per-scenario default sky mood and lens-flare family. Applied whenever the
 * user (or auto-advance) switches scenario so each scenario always starts
 * with its authored time-of-day and flare defaults.
 */
import type { TimeOfDay } from "imperfect-graphics";
import type { LensFlare } from "./render-state.js";
import { FREE_FLIGHT_SCENARIO, WAVES_SCENARIO } from "./scenario-options.js";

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
};

export const MOOD_DEFAULT_FLARE: Readonly<Record<TimeOfDay, LensFlare>> = {
  dawn: "panavision",
  sunrise: "michaelbay",
  noon: "none",
  sunset: "michaelbay",
  dusk: "panavision",
  night: "none",
};

export interface ScenarioDefaults {
  readonly tod: TimeOfDay;
  readonly flare: LensFlare;
}

export function scenarioDefaultsFor(scenario: string): ScenarioDefaults {
  const tod = SCENARIO_TIME_OF_DAY[scenario] ?? "sunset";
  return { tod, flare: MOOD_DEFAULT_FLARE[tod] };
}
