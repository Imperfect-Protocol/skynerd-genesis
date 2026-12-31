# Topographic + Hypsometric Map (T38)

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31

## Goal

Move the map's `+`, `−`, `reset` controls into a map-panel top bar inside
`#stage` above `#sky`, and add a `Grid / Topographic / Hypsometric` map-mode
dropdown. Grid preserves the existing world-grid map. Topographic draws
elevation shading with contour lines from the shared `LandUse` height field;
Hypsometric draws a low-water -> green -> yellow/brown -> high-rock/pale-peak
colour ramp (with subtle contours). Both terrain modes draw deterministic
triangle markers at local high peaks within the visible view, and keep trails,
aircraft, links, airport and map interactions on top.

## Implementation

- New `src/app/map-terrain.ts`: map mode options, hypsometric/topographic colour
  ramps, contour crossing/index helpers, visible-world bounds, adaptive
  deterministic high-peak detection, triangle marker drawing, terrain RGBA
  raster sampling and cache-key helper.
- `index.html`: move existing `#zoomIn/#zoomOut/#zoomReset` buttons from the
  main toolbar into `#mapBar` inside `#stage`; add `#mapMode` with exactly Grid,
  Topographic, Hypsometric.
- `web/style.css`: `#mapBar` flex styling inside the stage so it hides with the
  map in Zen/fullscreen/map-hidden modes.
- `src/app/main.ts`: map mode state + dropdown wiring; replace the inline grid
  loop in `drawSky` with `drawMapBackground` dispatch, an offscreen terrain
  cache keyed by `(mode, camera, span, canvas/raster size)`, and peak triangle
  overlay. Existing zoom/reset/pan/click/airport/indicator hooks remain.
- New `test/map-terrain.test.ts` registered in `test/run.ts`: mode/ramp/contour
  helpers, projection bounds, cache key, deterministic raster, high-peak
  detection, DOM/map-top-bar and main wiring checks.

## Verification

`npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
`npm run build`, `npm run build:wasmer`.


## Summary

- Moved `+` / `−` / `reset` into `#mapBar` above `#sky` and added the `Grid / Topographic / Hypsometric` mode dropdown; map bar hides with the map in Zen/fullscreen.
- Added `src/app/map-terrain.ts`: hypsometric/topographic ramps, contour crossing/index detection, FLU bounds, deterministic high-peak detection + triangle markers, cached RGBA terrain raster and cache key. Peak candidates are filtered to >= 200 ft topographic prominence using one fast descending union-find sweep over a coarse (<=2048-cell) height grid, then deterministically k-means clustered by nearby group so each cluster marks only its highest peak. The full-resolution terrain raster (up to 60000 pixels) is kept for crisp contour quality.
- Wired `drawMapBackground` + offscreen cache + peak overlay in `main.ts`, preserving airport, trails, aircraft, links, indicators, click-select and wheel pan/zoom.
- Added `test/map-terrain.test.ts` (registered in `test/run.ts`); verified in embedded browser that Grid/Topographic/Hypsometric visibly change the map with overlays intact.
