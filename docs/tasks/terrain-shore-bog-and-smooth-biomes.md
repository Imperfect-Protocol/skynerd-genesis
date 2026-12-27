# terrain-shore-bog-and-smooth-biomes

## Goal

Polish three terrain-rendering issues seen in flight:

1. **No water painted on cliffs / walls.** Water shading currently follows
   the smooth water-weight map in XY, so steep shoreline walls between land
   and the flat z = 0 water plane render with water colour, looking like a
   waterfall until approached. Force terrain colour on any surface above the
   water plane; keep water shading only on the flat water surface.
2. **Soften biome-texture steps.** The land-use smooth-weight transitions are
   narrower than one 16 m texel, producing stepped contour-like texture bands
   on hillsides. Widen the transition bands so biome blends curve smoothly.
3. **Turn grass-into-water shorelines into wet bog.** Add a dark green/blue
   bog palette around low shorelines and shallow water instead of hard grass
   to water transitions.

## Current Behaviour

- `terrainFs` computes `waterMix` from `smoothWeightsAt(p.xy).x` without
  checking the fragment's world height, so shore-wall fragments pick up water
  colour/specular/foam.
- `land.ts` smooth-weight thresholds are ~0.01 in noise units (~10 m world),
  smaller than the 16 m texel size; cubic sharpening in `smoothWeightsAt`
  makes biome borders crisp contour bands.
- The shoreline mud band is rendered as dry brown; shallow water underlay is
  also dry brown, with no wet bog treatment.

## Expected Result

- Shoreline cliffs and slopes above the water plane use land/bog/rock
  colours, never water; flat water remains flat water with its existing
  waves, specular, foam and water haze.
- Biome transitions are broad, smooth gradients across multiple texels with
  no contour-like stepping.
- Low land near water and shallow water show a dark mossy green / murky blue
  bog palette with noise variation.

## Constraints

- Keep the deterministic landscape generation, physics height/water maps,
  and flight simulation unchanged where possible.
- Mirror CPU (`src/app/ground.ts`, `src/app/cockpit.ts`) and GPU
  (`imperfect-graphics/src/core/wgsl.ts`,
  `imperfect-graphics/src/kernels/terrain-quads.ts`) rendering laws.
- Do not retrain weights.
- Update tests, task bookkeeping and docs.

## Files Likely Involved

- `src/app/land.ts`
- `src/app/ground.ts`
- `src/app/cockpit.ts`
- `imperfect-graphics/src/core/wgsl.ts`
- `imperfect-graphics/src/kernels/terrain-quads.ts`
- `test/pipeline.test.ts`
- `docs/tasks/WORK.md`, this document

## Outcome

Completed 2026-12-27.

- Water shading is gated by `surfaceWaterGate(p.z)` in both GPU and CPU
  paths: the flat water plane keeps its waves/specular/foam/haze while any
  shoreline wall above z = 0.06 m renders as land/bog/rock, never water.
- Land biome smooth-weight transitions widened to ~35–45 m (multiple 16 m
  texels) and the cubic border sharpening was replaced with a smooth
  S-curve in both `land.ts` and `wgsl.ts`, removing contour-like texture
  steps on hillsides.
- Added a dark mossy-green / murky blue wet-bog palette and shoreline
  weights around low land (1–8 m elevation) and shallow water, mirrored in
  the CPU ground renderer and GPU terrain shader.
- Updated `test/pipeline.test.ts` with wall-gating, bog-palette and
  smoothing regression checks; full suite 642 checks green, docs-check
  green, node/web/Vite builds pass.
