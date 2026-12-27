# bog-underwater-terrain-texture

## Goal

The land under water is procedural terrain texture: a mix of mud and bog,
generated as part of the land-use procedural texture map (not geometry and
not a shader-side overlay).

## Changes

- `land.ts` procedural generation now stores the underwater mud/bog mix in
  the bog texture channel for water texels (`underwaterBog` from periodic
  value noise, clamped 0.25..0.90).
- Land bog weights are masked out on water texels in `smoothWeightsAt`
  (`bog * (1 - water)`) so bog terrain never paints over water.
- Water bottom underlay samples the procedural bog texture channel
  (`bogTex` on GPU, `LandUse.bogTextureAt` on CPU) and mixes the mud and
  bog terrain textures with it.
- Water opacity remains the depth law: opaque where the bed is > 5 m below
  the surface, gradually transparent as the bed approaches the surface.
- No new geometry; no shader-side noise mix.

## Outcome

Completed 2026-12-27. Underwater land is a procedurally generated mud/bog
terrain texture revealed through shallow water; deep water is opaque.
