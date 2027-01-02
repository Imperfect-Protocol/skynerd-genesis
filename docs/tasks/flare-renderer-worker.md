# flare-renderer-worker

## Goal

Add a dedicated **Flare Renderer Worker** that streams the whole-panel lens
flare as an RGBA8 texture through its own ring buffer; the GPU tone-map
fragment shader composes it in **additive mode** (`hdr += flare.rgb * flare.a`).

## Implementation

Hybrid CPU+GPU:

- **CPU (Flare Renderer Worker, max 50 Hz):** ray-traces terrain heights
  for sun visibility/occlusion (`sampleSunVisibility` + `terrainRayBlocked`),
  computes flare strength/tint/geometry/ring/streak/ghost positions, and
  streams half-float component records `(center, radius, color, shape)` via
  its separate 4-slot ring buffer (`src/app/flare-components.ts`,
  `flare-ring.ts`, `flare-render.ts`, `flare-worker.ts`, `flare-client.ts`).
  Its per-pass CPU duration is published as `pumpMs` and charted as
  `Lens Render Time`.
- **GPU (main thread):** uploads the half-float component buffer and renders
  instanced additive quads in the tone pass — soft discs, hollow discs,
  rings, and oriented streaks — positioned directly in panel coordinates
  (`imperfect-graphics/src/renderer/gpu-world-renderer.ts`, vertex formats
  `float16x2` / `float16x4`). Per-pane panel rects map the components into
  the three viewports. The main thread also applies the `DeltaX, DeltaY`
  correction between the worker's component-set sun metadata and the
  current projected render-target sun, so the flare stays aligned to the sun
  despite worker latency.
- `src/app/cockpit.ts` exports `panelFlareWorkerRequest`; existing 2D canvas
  flare remains as fallback.

## Verification

- `flare-worker.test.ts` (7 checks), `nexus-medium.test.ts`,
  `pipeline.test.ts` passed.
- `npm run build:node` and `npm run build:web` passed.
- Browser loaded with Flare Renderer Worker ready, map consumed, no WebGPU
  validation or console errors.
