# taxiways-aprons-airport-lights

## Goal

Implement T22: add two taxiways (threshold and midfield) with apron parking
pads, tarmac/markings in CPU+GPU ground, night/dusk/dawn airport lighting and
H-toggled aircraft headlights.

## Changes

- `src/core/world.ts`: shared TAXIWAYS/APRONS rectangles and
  isOnTaxiway/isOnApron/isOnPaved helpers; `land.ts` re-exports geometry/types;
  Flora excludes paved surfaces and houses stay off the airfield/paving.
- `src/app/ground.ts` + `imperfect-graphics/src/core/wgsl.ts`: mirrored
  taxiway/apron tarmac coverage and markings (yellow centreline/edges,
  hold-short bars, apron lead-in/stand/bay lines).
- `src/app/airport-lights.ts`: deterministic light/pole layout and
  time-of-day visibility law; `cockpit.ts` draws lights/pools/poles and the
  aircraft headlight beam in center and side panes for CPU and GPU paths.
- `src/physics/rigid-body.ts`, `aircraft.ts`, `cockpit.ts` (DroneView),
  `player-pilot.ts`, `main.ts`, `index.html`: H toggle state, help text and
  cockpit indicator; no physics side effects.
- Tests: `test/taxiways-aprons.test.ts`.

## Outcome

Completed 2026-12-28. Airfield has two connected taxiways/aprons, matching
CPU/GPU markings, night lighting and H headlights.
