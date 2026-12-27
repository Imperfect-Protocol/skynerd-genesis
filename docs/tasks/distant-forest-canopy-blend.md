# distant-forest-canopy-blend

## Goal

Make the distant forest texture a blend of forest ground and tree canopy
texture colours because trees stop rendering at distance, with tree-colour
frequency matching the actual tree planting.

## Changes

- Added `forestCanopyColour()` in WGSL and CPU `Ground`: replays the exact
  GPU flora lattice (20 m cells, 3 tries/cell at 0.85 density, same hash
  salts, offsets, conifer/round canopy radii and shade hashes) and returns
  the nearest tree's `TREE_PALETTE` colour when a point lies in its canopy.
- `biomeColour()` for Forest always blends that canopy colour over the
  forest ground palette (no distance fade), so the forest texture mixes
  forest and tree colours at exactly the frequency/placement of the trees.
- WGSL skips forest colour evaluation when `wForest` is negligible.

## Outcome

Completed 2026-12-27. Forest texture always mixes forest and tree colours at the real tree
frequency in CPU and GPU rendering.
