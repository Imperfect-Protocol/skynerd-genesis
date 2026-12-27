# remove-checker-add-render-range

## Goal

Remove the checkerboard terrain pattern completely and replace the Checker
checkbox with a slider that scales the rendering range: the distance of
high-detail terrain, texture detail and haze.

## Changes

- Removed the Checker checkbox from the toolbar and all checker plumbing:
  `RenderFeatures.checker`, `RENDER_STATE.checker`, `groundRender.checker`,
  CPU `Ground` checker/mip-pyramid/mottle code and the WGSL checker law
  (`WGSL_CHECKER` renamed to `WGSL_GROUND`; `checkerRamp`, `checkerMip`,
  `checkerColour`, `groundColour` removed).
- Added a `range` slider (0.5x to 1.5x, default 1.00x) that sets a shared
  render-range scale. On GPU it rides `Frame.extras.x`; on CPU it is
  `RENDER_STATE.renderRange` / `groundRender.renderRange`.
- The scale multiplies the terrain near/far grid cell sizes and extents
  (keeping the aligned 16:1 far/near LOD and seam ring), the terrain
  texture detail distances (`rangeDist` in WGSL: biome noise, water detail,
  land mottle, road/runway fades, far average), haze distance (terrain,
  flora, boulders, sky backdrop), and the CPU ground ray-march/haze range.
- Trees/boulders keep their fixed 20 m world planting lattice; the 1.5x
  cap keeps the near field inside the 1536 m flora region.

## Outcome

Completed 2026-12-27. No checkerboard code or UI remains; the range slider
scales high-detail terrain, texture detail and haze distances across GPU
and CPU rendering.
