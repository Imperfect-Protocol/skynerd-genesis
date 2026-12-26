# solid-buildings-and-3d-tower

## Goal

Fix transparent/additive hamlet houses and control tower by separating solid
world objects onto normal-blend object layers between world and additive
light/HUD layers in centre and side viewports, and rebuild the control tower as
a true 3D three-box assembly (two-storey base, tall shaft, wider glass cab)
with orientation shading and far-to-near face sorting.

## Files

- `src/app/cockpit.ts` (`CONTROL_TOWER_BOXES`, `buildControlTowerFaces`,
  `sortTowerFaces`, `drawSolidObjects`, `drawCloudLayer`, `drawCockpitView`,
  `drawSideViewport`)
- `index.html` (`objectsCanvas`, `objectsCanvasL`, `objectsCanvasR`)
- `src/app/main.ts` (canvas refs, layout, draw calls)
- `web/style.css` (layer z-order and normal blend)
- `test/nexus-medium.test.ts`

## Verification

- Tower geometry tests: 3 box parts, expected dimensions/face counts, base
  two-storey, cab wider than shaft, faces sorted far-to-near.
- Solid objects drawn source-over on normal-blend object layers; clouds remain
  on additive layers; all panes align.
- Node/web builds and test suite with documented pre-existing failure reported.

## Outcome

Completed 2026-12-26. Node/web builds clean; full suite 549 checks green (including previously failing `brain-control-chart.test`).
