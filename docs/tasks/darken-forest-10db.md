# darken-forest-10db

## Goal

Keep the current sampled forest palette but darken it by -10 dB.

## Changes

- Applied linear gain `10^(-10/20) = 0.31623` to the five forest.jpg palette
  colours in `src/app/texture-palettes.ts` and the WGSL `PALETTE_STOPS`.
- Updated the forest checker extremes and forest mottle dark colour to match
  the darkened palette.
- Extended the palette regression check for the darkened forest endpoints.

## Outcome

Completed 2026-12-27. Forest terrain palette is -10 dB darker in both CPU and
GPU rendering.
