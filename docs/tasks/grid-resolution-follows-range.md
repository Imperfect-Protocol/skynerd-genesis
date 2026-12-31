# grid-resolution-follows-range

## Goal

Make the terrain grid resolution/coverage follow the render-range slider
without changing tile cell world sizes.

## Changes

- Near cells stay 12 m and far cells stay 192 m in world metres.
- The near grid buffer is allocated for the x4 maximum (642x642 slots) and
  its active grid columns/count change with the slider: near core half-extent
  follows `960 m x scale`, quantized to whole 192 m far cells so far vertices
  stay aligned with near vertices and the seam ring stays valid.
- Terrain quad generation, tile indexing and drawing use the active near
  count/columns; far skip uses the active near half-extent.
- Near-field half-extent rides `Frame.camPos.w` for the vertex shader's seam
  snapping; `TerrainClump.setRenderRange` updates the field constants and
  count buffers before each frame's generation.
- Continuous detail-distance scaling and fixed x1 haze remain as before.

## Outcome

Completed 2026-12-27. Grid resolution/coverage follows the range slider while
tile cell sizes stay fixed.
