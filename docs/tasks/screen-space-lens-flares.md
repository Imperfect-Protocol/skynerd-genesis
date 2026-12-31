# screen-space-lens-flares

## Goal

Make every lens flare a 2D screen-space effect on both CPU and GPU render
paths and all three panes, so streaks, rings, halos and ghost chains never
rotate with aircraft roll/pitch/yaw; disable the GPU world-polar flare.

## Files

- `src/app/lens-flare.ts` (pure 2D screen-axis geometry for streaks/halos/
  ring/ghost chain; no camera orientation input)
- `src/app/cockpit.ts` (`drawLensFlare` uses the pure geometry on CPU and GPU
  light layers; side panes draw their own projected 2D flare; removed
  `setFlareAlign` reliance)
- `src/app/main.ts` (`GPU_FLARE_MODE = 0` permanently disables the GPU
  world-angular `polarFlare`; flare dropdown still drives 2D rendering)
- tests: `test/nexus-medium.test.ts`

## Verification

- Pure geometry checks: horizontal streak endpoints share screen y, vertical
  streak shares screen x, ghost chain lies on the screen sun-centre line.
- Wiring checks: GPU flare mode 0, no `setFlareAlign`, 2D flare drawn on both
  CPU and GPU paths and side panes.
- Node/web builds, full test suite, docs-check green.

## Outcome

Completed 2026-12-26. Lens flares are strictly 2D screen-space in all panes
and both render paths; GPU world-polar flare disabled at mode 0; flare
families/tints/strength/exposure preserved additively under the instruments.
