# lesson-waypoints-goals-timeouts

## Goal

Rewrite the 21 lesson waypoint chains, goals and per-waypoint timeouts so every
waypoint is named, timed and graded accurately, and level flight must be held
for 3 seconds before a lesson can complete.

## Current behaviour

- `LEVEL_FLIGHT_TOLERANCES.holdTicks` is 1000 (10 s), used by level-off,
  cruise and settle waypoints.
- Roll-in, settle and stall/spin entry phases have no goals; takeoff/recovery
  climb goals are mislabeled "recovery pitch"; level-off goals only inspect the
  last sample.
- No waypoint times out; `ClassroomFlight.steps` is one total attempt cap and
  `PhaseCursor.ticks` never fails a waypoint.
- Turn lessons are four phases (roll in / turn / roll out / settle) instead of
  three waypoints (bank / keep turn / level off).
- Stall recovery has separate wait and break phases instead of one wait/break
  waypoint.

## Expected result

- `holdTicks = 300` (3 s); sustained-level goal helper requires 15 consecutive
  0.2 s samples.
- Every `FlightElement` has `label`/`waypointLabel`, `timeoutS` and accurate
  goals; default timeout 10 s with physically-derived/configured budgets for
  long roll/climb/descent/keep-turn/roll-out/recovery waypoints.
- `PhaseCursor` tracks `waypointTicks`/`timeoutTicks`, resets on every phase
  advance, and exposes `timedOut`.
- A waypoint timeout marks the flight failed with reason `waypoint-timeout`
  and the waypoint label; surfaced in ExamFlight/SoloFlight/FlightSchoolShow
  and SchoolSession, and never scored as a pass.
- Takeoff has roll → rotate → climb → level off (3 s at 1000 ft); turn lessons
  have bank → keep turn → level off (3 s); stall recovery has stall entry →
  wait/break → push → climb → level off (3 s); spin recovery and comprehensive
  keep all explicit waypoints with goals.
- Regenerate `weights/instructor-phase-ticks.json`; add regression tests.

## Constraints

- Preserve T25's `synchronousDryRun`/fallback hunks in `school.ts`.
- Keep Free Flight (synthetic, no timeout) and Drone Attack mission behavior.
- Do not add fake physics overrides; this is lesson metadata/timeout/goal logic.

## Decision taken

Implemented the **recommended** timeout policy: a 10 s default for short
transition waypoints, with physically derived/configured budgets for long
roll/rotate/climb/descent/keep-turn/roll-out/recovery waypoints. Every timer
resets on each waypoint transition. Strict 10 s for every waypoint would make
the current C172 takeoff, turns and spin-recovery climbs impossible.

## Changes

- `LEVEL_FLIGHT_TOLERANCES.holdTicks = 300` (3 s); added
  `GoalChecks.sustained` (15 consecutive 0.2 s samples) and
  `levelFlightSampleOk`.
- Added `FlightElement.label`/`waypointLabel`/`timeoutS`; added
  `PhaseCursor.waypointTicks`/`timeoutTicks`/`timedOut` with reset on every
  phase advance; `ClassroomFlight` records `failureReason = "waypoint-timeout"`
  and `failedWaypoint`, surfaces in `ExamFlight`/`SoloFlight`/
  `FlightSchoolShow`/`SchoolSession`, and scores timed-out repeats as 0.
- Rewrote lesson waypoint chains: turn lessons are bank → keep turn → level off
  (3 phases, 3 s hold); head_to is bank/turn → capture → level off;
  stall_recovery is stall entry → wait/break → push → climb → level off;
  spin recovery keeps all 9 explicit waypoints; comprehensive has 39 graded
  waypoints. Every phase has goals and accurate labels (no "recovery pitch").
- Steep turn roll-in holds wings level at full power until 95% entry speed
  before banking (fixes comprehensive steep-turn entry); RollIn no longer
  carries the previous maneuver's turn accumulator.
- Fixed SoloFlight double-stepping the instructor twin each tick.
- Regenerated `weights/instructor-phase-ticks.json`; raised `DEMO_MAX_TICKS`
  to 300000 for the comprehensive flight's gentle 10° recovery climbs.
- Decoupled `EmergencyLatch`'s 10 s level-flight window from lesson holdTicks.
- Added T26 regression tests in `test/nexus-medium.test.ts`.

## Files likely involved

- `src/learning/school.ts`
- `src/app/school-show.ts`
- `test/nexus-medium.test.ts`
- `test/lesson-switch-readiness.test.ts`
- `tools/create-instructor.mjs`
- `weights/instructor-phase-ticks.json`
