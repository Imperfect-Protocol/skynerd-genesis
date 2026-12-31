# terrain-seams-and-tower-shadow

## Goal

Remove the elliptical shadow beside the control tower and eliminate the
distant terrain seams / clipped patches.

## Changes

- `src/app/cockpit.ts`: drop the tower's painted ground shadow ellipse.
- `imperfect-graphics/src/kernels/terrain-quads.ts`:
  - Pass forward depth (`clip.w`) from the terrain vertex shader and
    reconstruct curved-pane ground points exactly from the pane ray and
    that depth, replacing the previous one-step height-refinement that
    produced distant colour/clipping artifacts.
  - Clear skipped far-field slots so the tile index pass never renders
    stale quads from an older camera grid.
- `imperfect-graphics/src/kernels/tile-index.ts`: ignore cleared/size-0
  terrain slots.
- `test/pipeline.test.ts`: cover the depth-based reconstruction and
  cleared-slot guard.

## Outcome

Completed 2026-12-26. Removed the tower shadow ellipse, switched curved
panes to exact pane-ray + forward-depth ground reconstruction, and cleared
skipped far-field terrain slots so stale quads cannot render; updated tests
and docs.
