# eye-polar-flares-and-curved-side-panes

## Goal

Finish T15 and the bonus T16: one continuous eye-centred polar lens-flare
field shared by the flat front pane and curved side panes, with fixed
angular geometry (brightness/exposure scales intensity only, never size),
never rotating with aircraft/viewport attitude; side panes use curved
eye-centred projection while the front pane keeps its existing flat pinhole.

## Files

- `src/app/windshield-projection.ts` (pure flat front + curved side ray
  projection and inverse, seam-continuous angular mapping)
- `src/app/lens-flare.ts` (fixed angular geometry constants, intensity
  helper, pure eye-polar flare field; legacy pixel geometry now size-invariant)
- `src/app/cockpit.ts` (CPU eye-polar per-pixel flare; curved side camera;
  curved projection for overlays/objects/sun; shared eye axes)
- `src/app/main.ts` (`GPU_FLARE_MODE = 0` old world-polar path; new
  `setEyeFlare` family routing; side panes pass side + front width)
- `imperfect-graphics/src/core/wgsl.ts`, `core/kernel-queue.ts`,
  `scene/camera.ts`, `renderer/world-renderer.ts`,
  `renderer/gpu-world-renderer.ts`, `scene/sky-clump.ts`,
  `kernels/terrain-quads.ts`, `kernels/flora-instances.ts`,
  `kernels/tile-index.ts` (shared pane ray/projection WGSL; eye-polar tone
  pass flare; curved side-pane projection uniforms)
- tests: `test/nexus-medium.test.ts`

## Verification

- Pure flare geometry sizes are invariant across strength/exposure values;
  intensity scales linearly; eye-polar field is continuous across front/side
  seam rays.
- Pure projection tests confirm flat front projection is unchanged, curved
  side panes meet the front seam rays exactly, and inverse projection maps
  seam pixels back consistently.
- GPU old world-polar flare remains disabled (mode 0); eye-polar shader flare
  is active; full suite 567 checks green; docs-check green.

## Outcome

Completed 2026-12-26. Flares are one fixed-size eye-polar field across all
panes, brightness/attenuation scales intensity only, and side panes render
through curved eye-centred cylindrical projection (horizontal angle to x, flat perspective vertical) while the centre pane stays flat.
