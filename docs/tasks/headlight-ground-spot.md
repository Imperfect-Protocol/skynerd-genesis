# headlight-ground-spot

## Goal

Make aircraft headlights behave as spot lights that project light spots onto
the ground.

## Changes

- Added pure `headlightSpot()` in `airport-lights.ts`: aims the beam downward
  by `HEADLIGHT_DOWN_TILT_RAD` from the aircraft nose, intersects the terrain
  up to `HEADLIGHT_MAX_RANGE_M`, and returns spot centre/distance/radius.
- `drawAircraftHeadlight` now draws a soft nose-to-spot cone plus concentric
  projected ground-plane rings (terrain-hugging spot) instead of a fixed
  radial pool; works through curved/three-view pane projection in CPU and GPU
  paths.
- Added headlight spot projection/range tests and updated docs.
