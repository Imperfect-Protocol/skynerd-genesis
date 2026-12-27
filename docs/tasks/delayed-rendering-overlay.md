# delayed-rendering-overlay

## Goal

Only show the Rendering overlay when a scenario/time switch actually takes
longer than a short reveal delay; quick switches should not flash it.

## Changes

- Added `FLIGHT_LOADING_SHOW_DELAY_MS = 150`.
- Scenario/time switches schedule a delayed overlay reveal instead of
  showing it immediately; the first frame after the switch cancels the timer
  if it renders within the delay, otherwise the overlay shows until that
  frame completes and is released.
- Removed the old `await nextPaint()` pre-switch delay from `setScenario`.

## Outcome

Completed 2026-12-27. Quick switches stay overlay-free; slow switches still
show "Rendering the world…" for their duration.
