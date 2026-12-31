# Plots Section Menu + Errors Plot (T40)

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31

## Goal

Add a triangle menu at the top-right of the plots panel with a checkbox per
plot section (Performance, Control Trace, Surface AoA, and each unified tensor
group), plus a top "Select All" checkbox that shows checked for all,
indeterminate for some, and overrides to all/none when toggled; hiding
unchecked sections with no reserved vertical space, plus an Errors face in
Performance plotting physics max-iteration overrun counts.

## Implementation

- `src/app/control-chart.ts`: section IDs/options, visibility helpers,
  pure `plotChartLayout()` for visible-only layout, `Errors` face geometry
  (`errorChartFace`), dynamic `drawControlCharts(..., visibility)` drawing only
  visible sections.
- `src/app/frame-timing.ts`: `FrameTimingSample.errorCount`; `sample()` takes
  optional error count.
- `src/app/frame-pacing.ts`: `advancePhysics()` returns `overrun` and
  `droppedSteps`.
- `src/app/physics-snapshot.ts` / `physics-worker.ts` / `physics-client.ts`:
  monotonic `physicsErrorCount`, incremented on overrun (and pump error),
  carried in the snapshot ring to the render thread.
- `src/app/main.ts`: plots menu button/menu wiring, page-session visibility
  map, outside-click/Escape close, `frameTiming.sample(..., physicsErrorCount)`,
  pass visibility to `drawControlCharts`.
- `index.html` / `web/style.css`: plots triangle menu button + checkbox menu,
  fullscreen-friendly placement.
- Tests: chart layout/visibility, errors face, frame pacing overrun, physics
  snapshot/worker/client error propagation, DOM/menu wiring.

## Verification

`npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
`npm run build`, `npm run build:wasmer`.
