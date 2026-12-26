# physics-first-gear-stall-spin-repair

## Goal

Remove the physics bypasses and ad-hoc flight-model edits from the T13
worktree, restore the baseline gear/aerodynamic model, and implement the
requested ground, stall and spin behaviour through coherent physical
contact/aerodynamic laws with regression tests.

## Files

- `src/learning/school.ts` (removed runway-pin attitude/position/velocity/rate
  rewrites and `holdGroundDeck`; instructor takeoff rotation/cross-track bank,
  gust compensation, level-hold damping and capture tuning; no fake overrides)
- `src/physics/gear.ts` (per-wheel terrain height-map sampling, local ground
  normal, spring/damper normal force, tangent-plane tyre friction, nose-wheel
  steering that only rotates rolling direction — zero speed gives zero force)
- `src/physics/rigid-body.ts`, `src/physics/aircraft.ts` (terrain-height
  callback propagation, physical rudder-to-nose-wheel linkage, engineOn)
- `src/physics/aero.ts` (removed `spinRateScale`, `gustAlphaScale`,
  `addRollYawMoment`, `wingClMax`/`highAlphaLiftBoost`, thrust bump; fixed
  local-air wind double-count; high-lift wing CL envelope/curvature preserving
  low-alpha slope; dynamic aileron-to-wing stall coupling; separated-flow
  damping reduction; fin/rudder geometry)
- `src/learning/mission.ts` (terrain height map passed into gear contact)
- `reference/c172-physics-frozen.json` (intentionally regenerated through
  `tools/freeze-physics.mjs` for the reviewed aerodynamic changes)
- `weights/instructor-phase-ticks.json` (regenerated through
  `tools/create-instructor.mjs`)
- tests: `test/auxiliary-controls.test.ts`, `test/nexus-medium.test.ts`

## Verification

- Stationary rudder input produces no yaw/turn; rolling nose-wheel steering
  turns through tyre contact; gear springs carry static load, compress/extend
  with height, and sample per-wheel terrain height/local normal.
- Source audit confirms no attitude teleport, runway-pin rewrite or named
  gear/aero hacks remain.
- Instructor takeoff stays centered (calm, crosswind-left/right,
  gusty-headwind) and rotates at 62 mph; steep climbing turns hold 60° bank,
  full opposite rudder and positive VSI in calm/gusty air; stall sequence
  reaches 40–45 mph with neutral nose drop → neutral dive to 80 mph → gentle
  pull to 0° → full throttle; gust-only neutral stall does not spin; full
  aileron enters a persistent spin; opposite rudder stops rotation.
- Node/web builds, full suite 562 checks green, docs-check green.

## Outcome

Completed 2026-12-26. Restored physics-first gear/aero behaviour with no fake
overrides, regenerated the intentionally changed frozen physics reference and
instructor phase ticks, and added the required ground/stall/spin regressions.
