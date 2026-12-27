# document-simulation-tensor-timing

## Goal

Record the physics/render/tensor timing rates in the deep-dive documentation.

## Changes

- Added "Physics, render and tensor timing" to
  `docs/documentation/02-flight-physics-of-skynerd.md`, covering the 100 Hz
  fixed physics step, independent FPS-capped render pacing, tensor decision
  and pulse rates, whole-model prediction/learning rates, AstraMonitor and
  recorder sampling rates, and the asynchronous GPU tensor engine.

## Outcome

Completed 2026-12-28. Timing information is documented in docs/documentation.
