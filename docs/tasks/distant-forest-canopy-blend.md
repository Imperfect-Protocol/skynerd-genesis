# distant-forest-canopy-blend

## Goal

Make forest terrain texture use a simple mix of the forest and tree palette
colours (no canopy circles).

## Changes

- Removed the procedural tree-canopy circle pattern (`forestCanopyColour`)
  from CPU and GPU terrain colouring.
- Forest `biomeColour` now mixes the forest ground palette with the tree
  canopy palette at the same weighted noise sample, using
  `FOREST_TREE_MIX = 0.35` (the tree coverage fraction of the 3x forest
  planting).
- WGSL and CPU use the same weighted palette mix.

## Outcome

Completed 2026-12-27. Forest terrain is a smooth palette mix of forest and
tree colours, with no circle pattern.
