# sky-below-horizon-earth-backdrop

## Goal

When any residual terrain LOD seam shows a gap, the background should look
like ground (blended mud, forest and grass colour), not sky.

## Changes

- Added `SKY_GROUND_COLOUR` in `texture-palettes.ts`: equal blend of the
  mud, grass and forest (with tree-canopy mix) palette midpoints.
- `SkyClump` (`sky-clump.ts`) mixes the sky colour toward that earth colour
  for directions below the horizon (`smoothstep(0, 0.06, -dir.z)`), tinted
  by the hour's ambient/grade like terrain, before the crash-floor black.
- CPU `drawWorld` in `cockpit.ts` mirrors the same below-horizon blend and
  grade tint.

## Outcome

Completed 2026-12-27. Residual terrain cracks below the horizon show blended
earth tones instead of sky, in both GPU and CPU rendering.
