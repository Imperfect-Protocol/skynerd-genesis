# water-texels-stay-water

## Cause

Making bog/mud a terrain texture assigned `wBog = rem * bogFraction` on any
texel with `land > 0`. River and shore water texels whose continuous water
weight was below 1 (river band/gate edges) got large bog/mud weights, and
the S-curve normalization then made bog dominate water. The terrain shader
painted bog/mud over river/lake surfaces, producing the broken water/grid
patterns.

## Fix

- `Biome.Water` texels now force `wWater = 1` and therefore `land = 0`,
  which zeros all rock/bog/mud/dry/forest weights on water texels.
- Bog/mud textures blend only across the water-to-land texel boundary.
- Added a regression check that every water texel has zero bog weight and
  samples as pure water.

## Outcome

Completed 2026-12-27. Water texels are pure water again; bog and mud stay on
land/shore and as the shallow-water bottom underlay. Full suite green.
