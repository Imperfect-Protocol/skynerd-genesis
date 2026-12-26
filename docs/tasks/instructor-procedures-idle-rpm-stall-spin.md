# instructor-procedures-idle-rpm-stall-spin

## Goal

Fix instructor takeoff, steep-turn and stall procedures; make idle RPM 700
with one lit RPM bar and engine shutdown/restart on runway; and tune stall/spin
physics so gusts do not trivially spin, full aileron at stall can enter spin,
and developed spins persist until recovered.

## Files

- `src/learning/school.ts` (takeoff centerline/rotation, shared
  `runwaySteeringRudder`, steep turn laws, stall sequence, engine
  shutdown/restart controls)
- `src/learning/gust-compensation.ts` (pure gust/wind disturbance estimate,
  local wing roll/alpha compensation, consistent lateral/vertical signs)
- `src/physics/gear.ts`, `src/physics/rigid-body.ts` (bounded nosewheel/
  ground steering without attitude teleport or yaw-rate zeroing)
- `src/app/units.ts`, `src/learning/instruments.ts` (idle RPM source of truth)
- `src/app/cockpit.ts` (RPM bar mapping and engine-off display)
- `src/physics/aero.ts`, `src/physics/gusts.ts`, `src/physics/aircraft.ts`
  (stall/spin tuning and engine state)
- `src/learning/player-pilot.ts`, `src/app/main.ts`, `src/app/scene.ts`
  (engine state propagation/display)
- tests: `test/units.test.ts`, `test/physics.test.ts`,
  `test/school.test.ts`, `test/player-pilot.test.ts`, `test/nexus-medium.test.ts`

## Verification

- Acceptance checks for takeoff centerline/rotation (calm + crosswind),
  steep climbing turn 60° bank/full opposite rudder/positive VSI (calm +
  gusty), stall sequence 40–45 mph neutral nose drop to 80 mph then gentle
  pull and full throttle, idle 700 RPM and one bar, engine shutdown guards/
  restart, gust/aileron/spin persistence regressions, and gust compensation
  sign/strength.
- Regenerated `weights/instructor-phase-ticks.json` after control-law changes.
- Node/web builds and test suite green.

## Outcome

Completed 2026-12-26. Removed the `stepMachine()` attitude teleport/yaw-rate
zeroing in favour of bounded nosewheel/rudder ground steering; unified the
lateral gust sign via shared `runwaySteeringRudder()`; added local wing
roll/alpha compensation and stronger bounded trims; validated calm/crosswind
takeoff and calm/gusty steep climbing turns; regenerated instructor phase
ticks. Node/web builds clean; full suite 562 checks green (including
previously failing `brain-control-chart.test`).
