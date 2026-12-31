# bog-terrain-texture-and-curved-side-terrain

## Goal

1. Make bog a real terrain biome texture (like grass/dry/rock/forest) rather
   than a separate shader overlay/mix; mud and bog remain the shallow-water
   bottom underlay.
2. Fix curved side viewports when banking 30-60 degrees: far-field terrain
   fragments reconstruct the wrong world position because the curved
   horizontal projection is nonlinear, so water/bog/land colours drift over
   each other. Reconstruct the exact terrain triangle plane intersection in
   curved panes.

## Current Behaviour

- `Biome` has Grass, Dry, Rocky, Forest, Water. Bog is derived in the
  fragment shader from elevation and mixed on top of land/water; in curved
  side panes the approximate depth reconstruction drifts, causing bog to
  appear over water at bank.
- The curved-pane fragment shader reconstructs world position from the
  interpolated `clip.w` and pane ray. That is exact only for a projective
  projection; the curved azimuth warp is nonlinear, producing multi-metre
  errors on 160 m far-field triangles at 30-60 degrees bank.

## Expected Result

- Bog is a terrain texture selected by the land-use smooth weights map and
  rendered through the shared biome palette path, with a new `Biome.Bog`
  entry and `bog` weight channel.
- Low shorelines are bog terrain; shallow water shows bog/mud as a bottom
  underlay through depth-based water opacity, never a floating layer.
- Curved side panes reconstruct exact world points from each terrain
  triangle's plane, so water, bog and land align correctly at bank.

## Constraints

- Preserve deterministic landscape/physics generation as much as possible.
- Keep CPU and GPU terrain laws mirrored.
- Do not retrain weights.
- Update tests, docs and task bookkeeping.

## Files Likely Involved

- `src/app/land.ts`, `src/app/ground.ts`, `src/app/cockpit.ts`
- `src/app/main.ts`, `src/app/flora.ts`
- `imperfect-graphics/src/core/wgsl.ts`
- `imperfect-graphics/src/renderer/gpu-world-renderer.ts`
- `imperfect-graphics/src/kernels/terrain-quads.ts`
- `imperfect-graphics/src/kernels/flora-instances.ts`
- `test/pipeline.test.ts`, docs

## Outcome

Completed 2026-12-27.

- Added `Biome.Bog = 5`, a 512² bog smooth-weight texture channel, bog/mud
  terrain classification (below 2 m: high-probability bog or mud; inland:
  noise-driven bog patches), and a bog palette shared by CPU and GPU.
  Removed all shader-side bog overlay functions; bog is now simply one of
  the terrain textures.
- Mud and bog remain the shallow-water bottom underlay through the depth
  opacity law (transparent shore → opaque deep water).
- Curved side panes now pass each terrain quad's exact world corners from
  the vertex shader and intersect the pane ray with both exact triangles in
  the fragment shader, eliminating the nonlinear-projection depth drift that
  put bog/land over water at 30-60 degrees bank.
- Updated flora density/GPU array for bog; pipeline regression checks cover
  bog terrain texture, shore/inland bog coverage, bottom underlay and exact
  curved-pane triangle intersection. Full suite 643 checks green.
