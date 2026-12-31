# palette-forest-bog-grass-tune

## Goal

- Forest texture 3 dB brighter.
- Bog texture 6 dB darker.
- Grass texture 3 dB more saturated.

## Changes

- Forest palette multiplied by `10^(3/20) = 1.41254` (from -10 dB to net
  -7 dB); forest mottle dark scaled to match.
- Bog palette multiplied by `10^(-6/20) = 0.50119`.
- Grass palette chroma boosted `10^(3/20)` around Rec.709 luma
  (`luma + (rgb - luma) * gain`, clamped).
- Mirrored all changes in `texture-palettes.ts` and WGSL `PALETTE_STOPS`,
  updated checker extremes and regression checks.

## Outcome

Completed 2026-12-27. Palette tuning applied in CPU and GPU rendering.
