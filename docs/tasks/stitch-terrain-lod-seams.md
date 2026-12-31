# stitch-terrain-lod-seams

## Goal

Remove seams between terrain LOD tiles by aligning the closer (near-field)
edge vertices with the coarser (far-field) tile edge.

## Changes

- Far-field quad grid origin is now anchored to the near field's left/bottom
  boundary (`ox = nx - NEAR_HALF`), so far 160 m cell boundaries line up
  exactly with the near 960 m boundary (no straddling far cells).
- `farMeshHeightAt` uses the same anchor, so near-field edge vertices
  sample the exact far triangle edge they meet.
- Removed the near-field +2 cm height bias; near and far edges now share
  identical height at the seam.

## Outcome

Completed 2026-12-27. Near/far terrain LOD boundary stitches exactly with no
cracks or lip seams.
