# flare-visibility-and-projection-polish

## Goal

Polish the Projection and lens-flare controls:

- Add the Projection dropdown to the full-screen controls.
- Scale flares with 5 eye-to-sun rays: one sun-centre ray + four sun-edge
  rays; 0 hits = no flare, 1 edge hit = current size, centre hit = 2.5x;
  edge-only hits interpolate between 1x and 2.125x.
- Scale the sun's inner glare with the same visibility scale, with the base
  inner glare reduced to 65% of its previous size.
- Raise the sunrise, sunset, dawn and dusk sun directions slightly.

## Files

- `index.html`, `src/app/main.ts` (full-screen Projection sync)
- `src/app/lens-flare.ts` (5-ray sun visibility sampler and size scaling)
- `src/app/cockpit.ts` (terrain ray occlusion, flare/glow scale wiring)
- `imperfect-graphics/src/renderer/world-renderer.ts`,
  `renderer/gpu-world-renderer.ts`, `scene/sky-clump.ts`,
  `core/wgsl.ts` (GPU flare/glow scale uniform)
- `imperfect-graphics/src/renderer/time-of-day.ts` (higher low sun)
- tests: `test/nexus-medium.test.ts`

## Verification

- Full-screen and toolbar Projection dropdowns stay in sync.
- Pure visibility tests cover 0/1/5-hit scaling and centre/edge ray sampling.
- Geometry grows with visibility scale without changing intensity.
- Node/web builds, docs-check and full suite green.

## Outcome

Completed 2026-12-26. Added full-screen Projection control, 5-ray sun
visibility flare scaling (up to 2.5x), 65% base inner sun glare scaled by
the same visibility, and slightly higher low-sun moods.
