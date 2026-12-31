# scale-detail-distances-not-tiles

## Goal

The range slider must not resize terrain tiles/cells in world metres. It
should scale only the continuous distances at which terrain high
frequencies, water detail and ground texture colour blending attenuate.

## Changes

- Reverted terrain grid geometry scaling: near cells remain 12 m, near core
  ±960 m, seam ring 12 m, far cells 192 m, far field ±12288 m; far skip and
  seam snapping use the fixed constants again.
- Reverted GPU/CPU culling range scaling (`K` stays 24 km base).
- Kept `rangeDist(d)` scaling only on continuous detail thresholds:
  biome palette noise, far ground-colour blend, water colour/ripple detail
  bands and water shading detail, land mottle, road/runway paint fades and
  tree palette variation.
- Haze stays fixed at the x1 distance; slider remains 0.5x-4x.

## Outcome

Completed 2026-12-27. Terrain tile/cell sizes are fixed; the slider changes
only how far from the eye detail/colour attenuation happens.
