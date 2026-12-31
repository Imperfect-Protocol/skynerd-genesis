# dynamic-headlight-texel-lighting

## Goal

Replace the fake 2D headlight overlay with real dynamic spot lighting on
terrain texels, mounted per C172 POH.

## Changes

- Removed `drawAircraftHeadlight`, ground-spot rings and `headlightSpot`
  helper from cockpit/airport-lights.
- Added two C172 left-wing leading-edge spot lights (`c172HeadlightSpots`):
  landing inboard (narrower/longer), taxi outboard (wider/shorter), with
  body-axis mount transform and downward aim.
- Extended `Frame` uniform / `FrameRecord` with two spot-light rows
  (position+intensity, direction+range, cos inner/outer cone) and
  `WorldRenderer.setAircraftLights`; GPU renderer writes them each frame.
- Terrain fragment shader evaluates `spotLightContribution` per texel and
  adds warm spot illumination to texel colour before haze; CPU `drawWorld`
  uses the matching `spotLightAt`/`headlightIllumination` math.
