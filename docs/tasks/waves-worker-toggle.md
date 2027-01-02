# waves-worker-toggle

## Goal

Add a single `Waves` checkbox immediately after `Erosion` and before `Peaks`
without changing the rest of the toolbar layout. It toggles whether the Water
CFD Worker runs at all.

## Behaviour

- Checked: Water CFD Worker runs and streams water heightmaps into its
  separate ring; the main thread picks the next map at ~10 fps.
- Unchecked: the worker is stopped/terminated; the ring is reset; the GPU
  water map header is cleared so rendering falls back to the existing
  procedural water only.
- Re-checked: a fresh Water CFD Worker starts again.
- Physics Thread and physics worker are not involved.

## Files

- `index.html`
- `src/app/main.ts`
- `src/app/water-client.ts`
- `imperfect-graphics/src/renderer/gpu-world-renderer.ts`
- `test/water-cfd-tile-simulation.test.ts`

## Verification

- Water test 26 checks passed; secondary-heightmap 44 checks passed.
- `npm run build:node` and `npm run build:web`: passed.
- Browser check: checkbox sits between erosion and peaks; unchecking stops
  the Water CFD Worker (`running:false`, `writeSeq:0`) and clearing the GPU
  map falls back to procedural water; re-checking restarts it (`running:true`,
  maps streaming again); no console or Physics Thread errors.
