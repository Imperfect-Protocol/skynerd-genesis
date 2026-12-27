# fixed-haze-x4-range

## Goal

Keep the haze distance at its current x1 value when the range slider is
raised (e.g. x2 should not push haze farther), and allow the range slider
to go up to x4.

## Changes

- Removed render-range scaling from haze in terrain, flora, boulders and
  the sky backdrop; haze now uses the fixed x1 distance thresholds.
- CPU `drawWorld` keeps `hazeFrom`/`hazeSpan` at the x1 draw-distance values
  while still scaling detail range and ray-march culling.
- Slider maximum raised from 1.5x to 4x (minimum remains 0.5x).

## Outcome

Completed 2026-12-27. Haze stays at the x1 distance for every slider value;
terrain and texture detail distances still scale up to x4.
