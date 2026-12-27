# denser-forest-3x

## Goal

Make forest 3 times denser with more trees.

## Changes

- `Flora.treesNear` (CPU) and the GPU flora kernel now use three planting
  tries per forest cell instead of one (each at the same 0.85 density roll),
  giving an expected ~2.5 trees per 20 m forest cell (3× the old ~0.85).
- Forest tries occupy three deterministic strips across each cell to spread
  trees; non-forest biomes keep one try and their existing densities.
- CPU and GPU use matching salt schedules for deterministic placement.

## Outcome

Completed 2026-12-27. Forest tree density is 3× higher in both renderers.
