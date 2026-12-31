# performance-plot

## Goal

Add a "Performance" section at the top of the plots panel with a
"Frame Render Time" plot showing per-frame render milliseconds and a dark
line for the milliseconds spent sleeping/waiting between rendered frames.

## Changes

- Added `FrameTimingTrace` (600-sample rolling history) in
  `src/app/frame-timing.ts`.
- `src/app/main.ts` records render time around each rendered frame and sleep
  time between the previous render end and the next render start, and passes
  the trace to `drawControlCharts`.
- `src/app/control-chart.ts` draws the Performance section at the top of the
  chart canvas: bright `Frame Render Time` line plus dark sleep line on the
  same auto-scaled millisecond plot.
- Added chart geometry/wiring tests.
