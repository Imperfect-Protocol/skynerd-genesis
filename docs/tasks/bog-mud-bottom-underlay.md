# bog-mud-bottom-underlay

## Goal

Make bog and mud the BOTTOM under shallow water instead of a bog layer
floating on top of the water surface.

## Changes

- Removed `bogWaterWeight` and the `waterFinal = mix(waterFinal, bogCol, ...)`
  top-layer mix from both WGSL and the CPU ground renderer.
- Water now uses the existing depth opacity law
  `mix(bottom * waterCol, waterCol, clamp(depth / 5, 0, 1))`: transparent
  at the shore, progressively opaque as depth increases.
- Added mud (`biomeColour(..., 1, ...)`) back into the bottom underlay,
  blended with bog by shallow depth and patch noise.
- Updated pipeline regression checks to require mud/bog bottom underlay and
  reject any floating bog top layer.

## Outcome

Completed 2026-12-27. Bog and mud sit on the water bottom under transparent
shallow water; no floating bog layer remains.
