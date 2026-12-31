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
  vertex; a tiny NDC depth bias (`clip.z -= 1e-6 * clip.w`) keeps near
  winning in the overlap without raising geometry (no visible lip).

## Outcome

Completed 2026-12-27. Near/far terrain overlap is calculated as 2 pixels in
screen space instead of a 160 m ring.

## Vertex alignment follow-up

- Far grid now uses 192 m cells on the same near-centred lattice as the
  12 m near grid (`192 = 16 × 12`, `NEAR_HALF = 5 × 192`), so every far
  vertex lands on a near-grid vertex and the far/near seam has no
  mismatched vertices.
- `farMeshHeightAt` samples the same near-centred 192 m lattice.

## Edge snapping

- Removed the outward skirt shift so the near tile's outer edge stays on
  the far tile's boundary.
- Near boundary vertices are explicitly snapped onto the far tile's edge
  segment: height is linearly interpolated between the two bounding far
  vertices along that edge (the extra near vertices between far vertices
  are placed on the segment). The interior weld band still blends toward
  the far surface.

## Curved-pane seam ring

- The near grid now has 162 slots per side: the original 160-cell core
  plus a one-cell (12 m) outer seam ring. The far interior skip still
  uses the 960 m core half-extent, so the ring overlaps the first far
  cell all around the boundary.
- Ring vertices sample `farMeshHeightAt`, so the ring sits on the far
  surface and covers the screen-space chord mismatch between the 12 m
  near edge polyline and 192 m far edge segments under curved side-pane
  projection.
