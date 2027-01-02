# airport-map-indicators

## Goal

Show the airport/runway on the top-view map and draw edge diamond indicators
pointing toward the airport and/or selected aircraft when they are off-screen.

## Changes

- Added `src/app/map-indicators.ts`:
  - `edgeIndicatorPoint(center, target, viewport, inset)` clamps the ray from
    the viewport centre through an off-screen target to the inset viewport edge
    (returns null for targets inside the viewport or zero vectors).
  - `ellipseIntersectsRect` / `airportVisibleInRect` determine whether the
    airfield ellipse is visible.
  - `drawAirportOnMap(ctx, sx, sy, scale)` draws the airfield ellipse
    reference, aprons, taxiways, runway strip, centreline dashes, threshold
    bars and an `AIRFIELD` label using shared `AIRFIELD` / `RUNWAY` /
    `TAXIWAYS` / `APRONS` geometry.
  - `drawEdgeDiamond` and `drawMapIndicators` draw independent amber `AP`
    (airport) and cyan `AC` (aircraft) diamonds at the inset edge.
- Wired both into `drawSky()` in `src/app/main.ts`: airport footprint is drawn
  after the map background (`grid`/`topographic`/`hypsometric`) and before
  trails/aircraft, so it remains visible in every map mode; indicators are
  drawn after trails/aircraft for both school and waves scenarios.
- Added `test/map-indicators.test.ts` covering ray geometry (inside/outside,
  edges, corners, zero vector, direction), airport visibility, footprint
  drawing, independent airport/aircraft diamonds and `drawSky` wiring.

## Verification

- `node build/test/map-indicators.test.js`: 25 checks passed.
- `npm run build:node`: passed.
- `npm test`: see final run.
