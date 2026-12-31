# free-flight-1500ft

## Goal

- Rename "Free Flight" to "Free Flight: Runway".
- Add "Free Flight: 1500ft".

## Changes

- `scenario-options.ts`: added `FREE_FLIGHT_1500_SCENARIO`
  (`"free-flight-1500"`), `isFreeFlightScenario()`, renamed the runway
  label to `Scenario 2: Free Flight: Runway`, and added
  `Scenario 3: Free Flight: 1500ft`.
- `scenario-defaults.ts`: added dawn mood and Player/None seating defaults
  for the 1500 ft free flight.
- `learning/school.ts`: added `makeFreeFlight1500Lesson()` starting
  airborne at 1500 ft (`SYLLABUS.climb1500M`), trimmed cruise speed, with
  the free-flight checkpoint already reached; `SoloFlight` initializes
  airborne free flights in `air-time`.
- `school-show.ts`: supports `enterFreeFlight("runway" | "1500")`, keeps
  the selected kind across restarts, and updates narration/wiki/goal text.
- `main.ts`: scenario switching, restart, next-button guards and status
  labels handle both free-flight scenarios.

## Outcome

Completed 2026-12-27. Scenario dropdown shows Free Flight: Runway and Free
Flight: 1500ft; 1500 ft starts airborne in cruise trim and lands/stops like
the runway mission. Full suite 654 checks green.
