# fix-water-haze-and-backdrop-depth

## Goal

Fix two haze issues: water did not haze toward the horizon fog, and the
below-horizon earth backdrop appeared above the haze instead of beneath it.

## Changes

- Terrain shader haze now mixes land and water toward the mood's fog colour
  (`frame.fog`), removing the deep-blue water fog override that kept distant
  lakes dark against the hazy horizon.
- The below-horizon earth backdrop in `sky-clump.ts` applies the same
  distance-based haze law as the terrain (ground-plane distance from the eye
  ray): grazing rays are fully fogged, steeper rays show earth, so the earth
  colour sits below the haze band.
- CPU `drawWorld` mirrors the backdrop haze using its own haze range.

## Outcome

Completed 2026-12-27. Water hazes like terrain and the earth backdrop is
under the haze.
