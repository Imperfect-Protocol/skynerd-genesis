# tensor-plot-worker-weights

## Goal

Fix the tensor plots for Interoceptive, Manoeuvre, Intuition, Skills and
Executive tensors showing only zeros/0.5 after physics + AI moved to the
Physics Thread worker.

## Root cause

`FlightSchoolShow` and `WavesShow` constructed their `AstraMonitor` with the
default `getUnifiedNetwork()` lookup. In the worker that module-level weights
store is empty, so the monitor had no unified network and `sampleSeries`
returned zeros for the network-dependent tensors.

## Implementation

- `FlightSchoolShow` constructs its tensor monitor with the `brain` snapshot
  passed into the show.
- `WavesShow` constructs its tensor monitor with its `aiBrain` snapshot.
- Added a T35 regression test that clears the global weights store before
  constructing the show and verifies Interoceptive/Manoeuvre/Skills/Executive
  outputs remain populated and finite.

## Verification

- `physics-thread.test` passes with the new worker-weights regression check.
- Embedded browser confirmed live values and plots for Interoceptive,
  Manoeuvre, Intuition, Skills and Executive tensors.
