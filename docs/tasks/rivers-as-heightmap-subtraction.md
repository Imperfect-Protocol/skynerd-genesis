# rivers-as-heightmap-subtraction

## Goal

Rivers are a heightmap modification: `height = terrain - rivers`. Water is
always wherever the resulting terrain height is below 0 (the sea plane),
never from a separate river/water hack.

## Changes

- `land.ts` now computes a signed base terrain elevation: negative below
  the sea level (lake basins), continuous positive land ramp above it.
- Rivers are a pure subtraction: `elev = baseElev - riverCarve` where
  `riverCarve` is the river channel plus a wider shallow shoulder.
- Water biome/weight/depth are derived from the resulting signed elevation:
  water where `elev <= 0`, `WATER_DEPTH` from `-elev / 10 m`, terrain mesh
  height `max(0, elev)` (flat at the sea plane, continuous shoreline).
- Removed the separate river-water threshold/valley cutoff logic.
- Updated shoreline cliff regression check; terrain has no water-height
  snap and no forced river water.

## Outcome

Completed 2026-12-27. Rivers carve the height field; water fills every
below-zero region naturally.
