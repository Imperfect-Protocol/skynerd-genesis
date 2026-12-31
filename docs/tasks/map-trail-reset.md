# map-trail-reset

## Goal

Clear the map flight trail whenever the simulation restarts, switches
scenario/lesson, advances to the next maneuver, or starts a fresh attempt.

## Implementation

- Add a fixed snapshot `trailEpoch` counter, incremented by the Physics
  Thread on scenario/restart/next commands and on trace discontinuities
  (new attempts/selected drone).
- Publish the trace before writing each snapshot so the new epoch is in the
  same snapshot as the fresh world.
- Render-side `RemoteSceneShow` clears its per-label trail buffers whenever
  `trailEpoch` changes.

## Verification

- T35 physics-thread tests include `trailEpoch` round-trip and wiring checks.
- Embedded browser: restart/new lesson clears the map trail; plots and
  physics continue normally.
