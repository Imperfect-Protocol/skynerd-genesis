# worker-performance-plots

## Goal

Add performance charts under `Frame Render Time`:
- `Physics Render Time` — duration of one Physics Thread pump
- `Water Render Time` — duration of one Water CFD Worker pump
- `L-systems Render Time` — duration of one L-Systems Worker generate pass

## Changes

- Physics worker measures each `pump()` duration and carries
  `physicsPumpMs` through the snapshot ring (`physics-snapshot.ts`,
  `physics-client.ts`).
- Water CFD Worker measures each `safePump()` duration and publishes
  `pumpMs` in the water ring header; `WaterClient` exposes it.
- `FrameTimingTrace` records the latest physics/water pump timings into each
  frame sample.
- L-Systems Worker measures each generate pass and returns `renderMs` in its
  detail message; `LSystemsClient` exposes it and `main.ts` passes it into
  `FrameTimingTrace`.
- `control-chart.ts` adds `workerPumpChartFace` and three faces under Frame
  Render Time (Physics blue, Water orange, L-systems purple), keeping Errors
  below; layout height updated accordingly.

## Verification

- plots-menu-errors, brain-control-chart and water-cfd-tile-simulation tests
  passed.
- `build:node` and `build:web` passed.
- Browser screenshot shows Physics Render Time and Water Render Time charts
  under Frame Render Time with live ms values; no console errors.
