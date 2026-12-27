# overlap-terrain-lod-tiles

## Goal

Extend the near/far terrain tiles so they overlap slightly — calculated as
2 screen pixels, not a fixed world cell.

## Changes

- Near-field edge vertices in `terrainVs` are pushed outward by
  `overlap = 2 * NEAR_HALF / focalPx` (world size of 2 framebuffer pixels at
  the near-field boundary distance), forming a 2 px skirt over the far mesh.
- Far grid stays anchored to the near-field boundary; far cells outside
  adjacent start at the boundary and the near skirt overlaps them by ~2 px.
- Near-field edge weld samples `farMeshHeightAt` at the shifted skirt
  vertex, and the +0.02 m depth bias keeps near winning in the overlap.

## Outcome

Completed 2026-12-27. Near/far terrain overlap is calculated as 2 pixels in
screen space instead of a 160 m ring.
