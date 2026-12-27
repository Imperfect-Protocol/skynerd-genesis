# continuous-terrain-waterline

## Goal

Follow the SyndiNERD model: terrain height stays continuous through the
waterline; water is rendered on top where the terrain field is below sea
level, not by snapping terrain height to 0 based on a water weight cutoff.

## Changes

- Removed `if (waterWeightAt > 0.02) return 0` from both
  `LandUse.heightAt()` (CPU) and WGSL `heightAt()`.
- Terrain now uses the hermite-interpolated height channel everywhere:
  water texels sit at the sea plane (0) and shoreline land rises
  continuously from the low coastal ramp, so low-poly shoreline triangles
  no longer form vertical cliffs.
- Water material/opacity and the procedural underwater mud/bog bottom
  remain unchanged on the old water path.
- Updated pipeline regression checks for the continuous height law.

## Outcome

Completed 2026-12-27. Shoreline cliffs from the hard height snap are gone;
full suite 649 checks green.

## Follow-up

The river valley also had a cliff at `RIVER_MAX_H`: the valley carve stopped
at the river cutoff while the land ramp was already ~100 m. The valley now
stays carved at the cutoff and fades out smoothly above it, cutting the
maximum adjacent shoreline height step from ~114 m to ~10 m. Added a
regression check that shoreline terrain has no cliff step at the waterline.
