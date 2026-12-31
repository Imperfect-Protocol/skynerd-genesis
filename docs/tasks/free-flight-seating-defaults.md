# free-flight-seating-defaults

## Goal

Make the Free Flight scenario default to `PIC = Player` and
`Second Seat = None`, applied whenever Free Flight is entered.

## Changes

- `src/app/scenario-defaults.ts`: expose per-scenario PIC / Second Seat
  defaults (Free Flight -> Player / None; other scenarios keep the global
  AI / Instructor defaults).
- `src/app/main.ts`: apply those seating defaults on scenario switches and
  auto-advance (leaving Drone Attack's own seat handling alone).
- `test/nexus-medium.test.ts`: cover the Free Flight seating defaults.

## Outcome

Completed 2026-12-26. Entering Free Flight now defaults to `PIC = Player` and
`Second Seat = None`; other scenarios apply the AI / Instructor defaults.
Added scenario-default coverage in `test/nexus-medium.test.ts`.
