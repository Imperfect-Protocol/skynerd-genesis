# restore-old-water

## Goal

Bring back the original water rendering path that had no tiled/gapped
appearance.

## Changes

- Removed `surfaceWaterGate` and the remaining water material gating from
  WGSL, CPU ground rendering and terrain fragment shader.
- Restored `smoothGroundColour(p: vec2f)` and `let wWater = sw.water` so
  water surface blending uses the original smooth-weight path.
- Reverted curved-pane terrain reconstruction to the original pane-ray +
  forward-depth reconstruction (`v.depth / along`); removed the exact
  ray-triangle q-corner varyings that caused tile-edge artifacts.
- Kept the procedural underwater mud/bog terrain-texture bottom mix and the
  original depth opacity law (opaque at >5 m bed depth, gradually
  transparent near shore).

## Outcome

Completed 2026-12-27. Water rendering is back on the original path with no
tile gaps; full suite 648 checks green.
