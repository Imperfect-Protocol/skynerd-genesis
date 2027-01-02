# tensor-plots-always-visible

## Goal

Keep all AI tensor plots (Interoceptive, Manoeuvre, Intuition, Skills,
Executive) visible and laid out at all times, including immediately after
restart / while paused when the control trace is briefly empty.

## Root cause

`drawControlCharts` derived the tensor plot groups from the latest trace
frame's `outputs`. Restart clears the trace ring, so for a frame (or until
resume when paused) `latest` was undefined and the tensor section was removed
from the canvas, collapsing its height and losing the plots/scroll position.

## Implementation

- Render the tensor groups from the fixed `UNIFIED_TENSOR_IDS` +
  `TENSOR_SERIES_LABELS` layout whenever the trace is empty or has outputs.
- Keep NO_AI behavior: frames with empty outputs still hide tensor faces.
- Added a regression source check in `physics-thread.test.ts`.

## Verification

- Embedded browser: pause + restart keeps canvas height 2134px and scroll
  position; tensor faces remain visible with 0.00 until resume, then update
  live again. Playing restart keeps live tensor values.
