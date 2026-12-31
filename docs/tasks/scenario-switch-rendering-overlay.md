# scenario-switch-rendering-overlay

## Goal

The long delay when switching from Free Flight: 1500ft to a lesson is
caused by the scenario switch rebuilding flight state and, because lesson
moods differ from Noon, the next frame regenerating the GPU shadow field.
Show the Rendering overlay across that activity.

## Changes

- Split `setScenario` into synchronous `applyScenario` and an async wrapper
  that calls `showFlightLoading()` + `await nextPaint()` before applying the
  switch, then `completeFlightEntry()` so the overlay stays until the first
  frame after the switch renders (with token protection against rapid
  repeated switches).
- Boot/training paths await `setScenario`; dropdown listeners void it.
- The time-of-day dropdown uses the same overlay-wrapped path since a mood
  change triggers the same shadow-field regeneration.

## Outcome

Completed 2026-12-27. Switching scenarios/time-of-day shows "Rendering the
world…" while the activity runs and hides it when the next frame is ready.
