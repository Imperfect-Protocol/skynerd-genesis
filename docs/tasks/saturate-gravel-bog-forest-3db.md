# saturate-gravel-bog-forest-3db

## Goal

Pump up saturation of gravel (Rocky), bog and forest palettes by +3 dB.

## Changes

- Applied luma-preserving chroma gain `10^(3/20) = 1.41254` around
  Rec.709 luma to the gravel, bog and forest palette colours in
  `src/app/texture-palettes.ts` and WGSL `PALETTE_STOPS`.
- Updated checker extremes in `ground.ts` and palette regression checks.

## Outcome

Completed 2026-12-27. Gravel/rock, bog and forest terrain colours are +3 dB
more saturated in both CPU and GPU rendering.
