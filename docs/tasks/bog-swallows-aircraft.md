# bog-swallows-aircraft

## Goal

Landing in bog should swallow the aircraft.

## Changes

- Added `LandUse.bogWeightAt()` and optional `CollisionWorld.bogWeightAt`,
  exposed through `World` and `LandscapeCollision`.
- Added `src/physics/bog.ts` (`BogContact`): dense viscous mud drag
  (`BOG_RHO = 1600`, quadratic + linear viscosity) and mud buoyancy at hull
  points against the local bog terrain surface.
- `GearContact` and `ContactSolver` skip ground support on bog (> 0.5
  weight), so wheels/hull cannot taxi or rest on bog; engine thrust is cut
  while in bog.
- `RigidBody` tracks `bogContact`, `bogImmersion`,
  `bogSubmergedFraction` and `sunkByBog`; once 35% of the hull displacement
  is swallowed by mud, `sunk` latches and the flight ends as SUNK.
- Updated the sunk footer text to mention bog or water and added physics and
  Free Flight regression checks.

## Outcome

Completed 2026-12-27. Landing in bog swallows the aircraft, ends Free Flight
as SUNK, and reports blue SUNK status; full suite 646 checks green.
