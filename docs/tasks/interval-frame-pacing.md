# interval-frame-pacing

## Goal

T34: capped FPS uses `setInterval(() => prepareNextFrame(renderFrame), 1000 / fps)`;
`prepareNextFrame` runs fixed-step `doPhysics()` then requests one rAF render.
Off has no interval and recursively calls `prepareNextFrame(renderFrame)` after
each rendered frame.

## Changes

- `doPhysics()` owns fixed 100 Hz physics (`PHYSICS_DT = 0.01`), wall-time
  accumulator, speed multiplier, 100-step cap with backlog drop.
- `renderFrame()` contains only drawing/UI work.
- `prepareNextFrame(f)` calls `doPhysics()`, guards overlapping rAF requests,
  requests `requestAnimationFrame(f)`, and re-arms only in Off mode.
- Intervals are cleared on cap/visibility changes; rAF callbacks are
  generation-guarded against stale pending requests.
- Update frame-pacing and performance-plot wiring tests.
