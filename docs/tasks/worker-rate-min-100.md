# worker-rate-min-100

## Goal

Run the Lens Flare Renderer Worker and Water CFD Worker at
`max(100 Hz, selected FPS cap)` instead of a fixed 50 Hz, and keep their
rates in sync when the FPS selector changes.

## Changes

- Added `MIN_WORKER_RATE_HZ = 100` and `workerRateHz(fpsCap)` in
  `src/app/render-state.ts` (`Math.max(100, selected FPS)`, with `Off = 0`
  therefore defaulting to 100 Hz).
- Flare Renderer Worker default raised to 100 Hz, with dynamic `rate`
  commands, self-timed publishing at the configured rate, and client-side
  post throttling at the same rate.
- Water CFD Worker default step raised to 100 Hz (`WATER_STEP_SECONDS = 0.01`),
  with dynamic `rate` commands and fixed-step dt matching the configured
  rate; main-thread water ring picks use the same `max(100, FPS)` rate.
- `applyFpsCap` updates both clients' rates and the main water pick interval;
  newly created clients receive the current rate.

## Verification

- `npm run build:node` and `npm run build:web`: passed.
- Browser rate check (ring `writeSeq` deltas):
  - default FPS 100 → flare ~101 Hz, water ~101 Hz;
  - selected FPS 120 → flare ~129 Hz, water ~129 Hz;
  - selected FPS 60 → flare ~101 Hz, water ~101 Hz.
- No console/WebGPU errors.
