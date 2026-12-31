# defaults-1500-noon-range-2-4

## Goal

Default the render range slider to 2.40, open on Free Flight: 1500ft, and
give Free Flight: 1500ft Noon and MichaelNerd defaults.

## Changes

- Render range default 2.40 in index.html, RENDER_STATE, groundRender and
  GpuWorldRenderer (fallbacks updated too).
- `DEFAULT_SCENARIO = FREE_FLIGHT_1500_SCENARIO`.
- `SCENARIO_TIME_OF_DAY[FREE_FLIGHT_1500_SCENARIO] = "noon"` and a
  `SCENARIO_FLARE` override giving it `"michaelbay"`; index.html time select
  also defaults to Noon.
- Updated scenario/default tests.

## Outcome

Completed 2026-12-27. The app opens on Free Flight: 1500ft at Noon with
MichaelNerd flare and render range 2.40.
