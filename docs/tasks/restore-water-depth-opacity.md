# restore-water-depth-opacity

## Goal

Restore the original water rendering the user approved:

- Water is opaque where the bed is more than 5 m below the surface and
  gradually becomes transparent as the bed rises toward the surface.
- The bottom underlay is plain mud (the Dry/mud palette), not bog patches.
- Bog is strictly a terrain texture on land, never painted under or over
  water.

## Changes

- Removed bog/mud `bottomMix` blending and `bogBottom` from the water
  underlay in both WGSL and the CPU ground renderer.
- Restored `mudCol = biomeColour(..., 1, ...)` and
  `waterFinal = mix(mudCol * waterCol, waterCol, clamp(waterDepth / 5, 0, 1))`.
- Removed `waterMaterialGate` (which faded water to land/bog near shore)
  from WGSL, CPU and terrain fragment shader; water weight now comes only
  from the land-use smooth water weight and the flat-water-plane gate
  (`z < 0.10 m`, covering the near-field 2 cm depth bias).
- Kept the earlier fix forcing water texels to pure water (zero bog/mud
  weights) and bog as a terrain biome texture.

## Outcome

Completed 2026-12-27. Water is back to the opaque-deep / transparent-shore
law with a mud bottom; bog appears only as terrain texture. Full suite 648
checks green.
