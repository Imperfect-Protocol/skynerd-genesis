# terrain-object-collision-physics

## Goal

Implement T17 physics-first terrain/object collisions:

- Every aircraft contact samples the shared visual terrain height map and
  local gradient; wheel/hull/wing/tail/nose/prop contact points apply
  spring/damper/friction impulses through the rigid-body solver.
- Deterministic colliders for trees, houses, tower boxes and boulders;
  collisions produce real response and damage.
- Physics-driven damage model distinguishes landing (gentle upright wheel
  contact, including grass), crash (damage/catastrophic contact) and water
  `sunk` (blue text, buoyancy/drag sinking).
- Remove scripted off-runway crash overrides; outcomes derive from contact
  physics while preserving mission/Free Flight flows.
- Add pure deterministic tests and update T6 check 21.

## Current State

- `World.terrainHeight()` is coarse analytic; visual terrain/water uses
  `ground.heightAt`/`Land` height map.
- `GearContact` samples height field per wheel but no hull/wing/tail/prop
  contacts and no object colliders.
- `FlightSchool.grounded()` and Free Flight off-runway crash are scripted.
- No water sinking or crash/sunk distinction in UI.

## Files

- `src/physics/gear.ts`, `rigid-body.ts`, `aircraft.ts`, new collision/contact
  modules
- `src/core/world.ts`, `src/app/land.ts`, `src/app/ground.ts`, `src/app/flora.ts`,
  `src/app/cockpit.ts` (`CONTROL_TOWER_BOXES`)
- `src/app/school-show.ts`, `src/app/main.ts`, `web/style.css`
- `src/learning/school.ts`, `src/learning/mission.ts`
- tests

## Acceptance

- Real contact forces/impulses; deterministic.
- Nose/tree/building/wingtip/rollover crashes; gentle grass landing survives.
- Water reports blue `sunk` and sinks physically.
- No scripted off-runway crash override.

## Outcome

Completed 2026-12-26.

- Added `physics/collision.ts` (box/cylinder/sphere colliders and
  narrowphase), `physics/contact.ts` (hull/gear/object spring-damper-friction
  contacts), `physics/damage.ts` (impact/penetration/rollover damage model),
  `physics/water.ts` (buoyancy/drag) and `app/landscape-collision.ts` (shared
  LandUse height/water map + Flora trees/boulders/houses + tower boxes).
- `World` accepts a `CollisionWorld`; `RigidBody`/`Aircraft`/`stepMachine`
  pass it through, apply hull/object/water forces in the same integrator and
  expose damage, water immersion, `sunk`, and ground-contact state.
- Gear skips water, hull contacts skip water, water disables thrust and sinks
  the airframe; contact damage distinguishes terrain/tree/building/tower/
  boulder/rollover causes.
- Free Flight removes the off-runway instant crash, supports gentle grass
  landings to a stop, and reports a new `sunk` failure with blue `SUNK`
  overlay/map/narration text (red `CRASHED` retained).
- Wired shared landscape collision into the classroom/free-flight and drone
  attack worlds; added `test/terrain-collision.test.ts` covering geometry,
  grass/hard/nose/tree/house/boulder/tower/water physics, Free Flight grass
  and sunk outcomes, and blue/red text; full suite 591 checks green.
