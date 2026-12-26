# seating-defaults-only-if-untouched

## Goal

Apply scenario seating defaults (PIC and Second Seat) only to seats the user
has not manually changed; once the user changes a dropdown, keep that
selection across scenario switches.

## Changes

- `src/app/scenario-defaults.ts`: add pure `resolveSeatingDefaults()` that
  keeps a changed seat and applies the scenario default to an untouched one.
- `src/app/main.ts`: track whether PIC / Second Seat were changed by the user;
  use the resolver on scenario switches and preserve touched selections when
  seating dropdowns are rebuilt.
- `test/nexus-medium.test.ts`: cover the touched/untouched resolver and main
  wiring.

## Outcome

Completed 2026-12-26. Scenario seating defaults now only replace PIC / Second
Seat values the user has not manually changed; touched selections persist
across scenario switches and dropdown rebuilds. Added resolver tests; full
suite 627 checks green.
