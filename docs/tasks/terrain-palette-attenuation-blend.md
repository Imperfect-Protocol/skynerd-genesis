# terrain-palette-attenuation-blend

## Goal

T30: attenuate terrain palette noise with a fast 3-segment curve and blend
toward each palette's frequency-weighted mean colour instead of collapsing to
one endpoint stop.

## Changes

- All biomes use base `rangeDist` 200 → 2000 m (world 480 → 4800 m at render
  range 2.4×).
- Fast exponential approximation with no `exp()` per pixel:
  `s = clamp((rangeDist(dist) - 200) / 600, 0, 3)`,
  `strength = s < 1 ? mix(1, 0.335, s) : s < 2 ? mix(0.335, 0.090, s-1) : mix(0.090, 0, s-2)`.
- Attenuation mixes palette colours:
  `mix(paletteMean, weightedPalette(pick), strength)`; forest applies the same
  35% tree-canopy mix to both picked and mean colours.
- Mirror exactly in `src/app/ground.ts`, `src/app/texture-palettes.ts` and
  `imperfect-graphics/src/core/wgsl.ts`; update `test/pipeline.test.ts` and
  verify in the embedded browser.
