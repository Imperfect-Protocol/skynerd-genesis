# water-procedural-poke

## Goal

Keep the Water CFD simulation visibly moving instead of calming after its
initial seed, and extend the simulated water radius farther from the camera.

## Changes

- Keep the procedural four-wave phase field in each static water tile
  (`waveAmp`, `wavePhase`) and advance it with `simTime` in every fixed step.
- Relax each cell's height toward the moving procedural target by
  `POKE_RELAX = 0.04` per 20 ms step, so the procedural texture continuously
  pokes the CFD surface and it cannot settle to a flat/static state.
- Widen the active simulation tile radius from `nearHalf + 192 m` to
  `nearHalf + 576 m` (`WATER_SIM_EXTRA_M = 576`, three far cells), still
  fitting the 48×48 tile cap at the maximum render range.

## Files

- `imperfect-graphics/src/kernels/water-tiles.ts`

## Verification

- `npm run build:node` and `npm run build:web`: passed.
- Headless tile simulation check: active grid grows to 17×17 tiles at
  `nearHalf = 960 m`; heights continue changing over a 10 s interval after
  settling.
- Browser check: Water CFD Worker running, ring sequences advancing, no
  console errors.
