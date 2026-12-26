# tower-and-curved-runway

## Goal

Fix two cockpit-world rendering issues:

1. Replace the flat-looking three-box control tower with a proper 3D
   airport tower and a wider terminal base (small aerodrome scale):
   backface-culled triangle mesh, lit faces, terminal window band/roof,
   shaft, glazed cab with mullions/roof and antenna.
2. Fix runway/ground texture warping in the curved side panes by
   reconstructing the ground point per fragment from the curved pane ray
   (cheap ray/height refinement) instead of relying on linearly
   interpolated vertex world coordinates across curved triangles.

## Files

- `src/app/tower.ts`
- `src/app/cockpit.ts`
- `imperfect-graphics/src/kernels/terrain-quads.ts`
- `test/nexus-medium.test.ts`, `test/pipeline.test.ts`

## Outcome

Completed 2026-12-26. Rebuilt the control tower as a backface-culled,
sun-lit 3D mesh with a wide 42 m terminal base, window rows/roof, shaft
with slit windows, glazed cab with mullions/roof and antenna beacon.
Curved side panes now reconstruct the ground point from the pane ray with
one terrain-height refinement, fixing runway/ground paint warping; updated
tests and docs.
