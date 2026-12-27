# haze-reference-x2-4

## Goal

Haze must not be static: at slider 2.40 it should equal the original
(current) haze distance, and scale proportionally below/above that.

## Changes

- Added `HAZE_REFERENCE_RANGE = 2.4` and WGSL `hazeDist(d) = d * 2.4 / s`;
  terrain, flora, boulders and sky backdrop haze now use it.
- CPU `drawWorld` scales `hazeFrom`/`hazeSpan` by `range / 2.4`.
- Far grid active extent grows with scaled haze when needed (still fixed
  192 m cells, up to 206x206 slots at x4) so full fog still occurs before
  the far terrain edge; near grid resolution scaling and continuous detail
  distances are unchanged.

## Outcome

Completed 2026-12-27. At x2.40 haze is the original distance; x1 hazes
closer and x4 hazes farther.
