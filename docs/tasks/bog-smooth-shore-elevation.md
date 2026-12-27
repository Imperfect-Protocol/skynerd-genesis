# bog-smooth-shore-elevation

## Goal

Fix the blocky/diagonal bog patches visible near shorelines after adding the
wet-bog palette.

## Cause

Bog weight and wetness used the rendered mesh surface height (`p.z`). Near
shore the terrain height snaps to z = 0 wherever the smooth water weight
exceeds 0.02, producing a flat shelf and a stair-stepped 12 m mesh cliff.
Bog colour and water gating therefore jumped across triangles, creating
rectangular/diagonal dark patches.

## Changes

- Added `LandUse.rawHeightAt()` (CPU) and `heightChannelAt()` (WGSL) to
  sample the smooth height channel without the flat-water cutoff.
- Bog land weight, bog wetness and water depth blending now use that smooth
  elevation channel instead of the mesh `p.z`.
- Added `waterMaterialGate()` (CPU/GPU) so water shading fades smoothly to
  zero before the water-weight shelf edge (`smoothstep(0.08, 0.35, weight)`),
  keeping shore walls and shelf boundaries continuous.
- Updated pipeline regression checks for the smooth elevation channel and
  material gate.

## Outcome

Completed 2026-12-27. Bog colour is continuous across shore triangles and no
longer shows blocky shelf artifacts; full suite 643 checks green.
