# mid-air-outcome-accounting

## Goal

Remove scripted mid-air deaths and make flight-end outcomes follow physics
contact/water/bog state. Treat out-of-bounds as a bounded mission end (not a
crash), and preserve sunk as a distinct blue outcome through Drone Attack's
chain phase.

## Current behaviour

- `classifyOutcome()` in `src/learning/instruments.ts` marks an aircraft
  `STALLED` after groundspeed stays under `4 m/s` for `1.5 s`. This is a
  scripted timer that can fire mid-air.
- `waves-show.ts` treats `STALLED` and `OUT_OF_BOUNDS` as dead/crashed, so the
  panel says "crashed — the flight ended on the ground" and the map draws a red
  X for a mid-air out-of-bounds end.
- `mission.ts` chain phase maps any `!flying` end to `CRASHED`, collapsing
  `sunk` into `CRASHED` and losing the blue sunk outcome.

## Expected result

- Only physics contact/water/bog state (`body.crashed` / `body.sunk`) can end a
  flight as crashed or sunk. Stall remains an aerodynamic state, never a
  scripted crash.
- `OUT_OF_BOUNDS` ends the sortie as a bounded non-dead end in both Drone
  Attack and Free Flight; the panel labels it as out of area rather than
  crashed, and no red crash X is drawn.
- Chain-phase `sunk` reports `EpisodeOutcome.SUNK`; `CRASHED` is reserved for
  damage/contact crashes.
- Deterministic regression tests cover mid-air level flight across the
  landscape, slow mid-air non-death, Drone Attack non-dead out-of-bounds and
  slow outcomes, and keep Free Flight bound checks green.

## Constraints

- Do not add scripted overrides or teleports; keep the existing physics-driven
  damage/water/bog outcomes intact.
- Keep Free Flight's 9000 m world bound, non-dead out-of-bounds and
  `body.onGround` landing invariants.
- Keep the blue sunk presentation distinct from red crashed.

## Changes

- Removed `EpisodeOutcome.STALLED`, the groundspeed slow timer in
  `classifyOutcome()` and `RigidBody.slowSeconds`; only `body.crashed` /
  `body.sunk` end a flight as crashed/sunk, with out-of-bounds still a separate
  bounded outcome.
- `MissionFlight` chain phase now reports `EpisodeOutcome.SUNK` when the
  airframe sank, and `CRASHED` only for physical damage.
- `WavesShow` `died()` treats only crashed/sunk as dead; out-of-bounds sets
  `SceneAircraft.outOfBounds` (non-dead). `FlightSchoolShow` marks Free Flight
  out-of-bounds the same way. `DroneView`/panel show `OUT OF AREA` and
  "left mission area — the flight ended in bounds" instead of crash text.
- Added regression tests in `test/nexus-medium.test.ts` for level flight across
  the landscape, slow mid-air non-death, non-dead Drone Attack out-of-bounds,
  and chain-phase sunk preservation.

## Files likely involved

- `src/learning/instruments.ts`
- `src/physics/rigid-body.ts`
- `src/learning/mission.ts`
- `src/learning/ai-pilot.ts`
- `src/app/waves-show.ts`
- `src/app/school-show.ts`
- `src/app/scene.ts`
- `src/app/cockpit.ts`
- `src/app/main.ts`
- `test/nexus-medium.test.ts`
