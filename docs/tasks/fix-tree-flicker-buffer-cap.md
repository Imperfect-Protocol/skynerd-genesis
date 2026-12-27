# fix-tree-flicker-buffer-cap

## Cause

The GPU flora generator could emit >8192 trees in a dense forest region
(after the 3x density change), but `tile-index.ts` hardcoded
`TREE_MAX = 8192` in its tree index shader while `flora-instances.ts` used
`TREE_MAX = 32768` for buffers and draw count. Only the first 8192 slots got
visibility flags; because `atomicAdd` assigns tree slots in nondeterministic
order each frame, a different random subset of trees rendered every frame —
the flicker.

## Fix

- Shared one `TREE_MAX = 65536` from `tile-index.ts` into both the index
  shader and the flora generator/buffers/draw; raised tree capacity for
  headroom.
- Raised `TILE_CAP` from 64 to 128 for dense forest tile lists.
- Added a source regression check that the capacities are shared and match.

## Outcome

Completed 2026-12-27. Dense forest trees render stably without flickering.
