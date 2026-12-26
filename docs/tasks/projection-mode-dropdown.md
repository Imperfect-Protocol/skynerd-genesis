# projection-mode-dropdown

## Goal

Add a **Projection** dropdown with three cockpit modes:

- **Flat** — one full-width flat pinhole viewport.
- **Three-View** — three flat pinhole viewports (centre flat, left/right yawed).
- **Partly Curved** — flat centre with curved eye-centred side panes.

## Files

- `index.html` (`projection` select with Flat / Three-View / Partly Curved)
- `src/app/render-state.ts` (`ProjectionMode`, default `partly-curved`)
- `src/app/main.ts` (toolbar wiring, layout thirds only when not Flat,
  projection passed to side viewports)
- `src/app/cockpit.ts` (three-view yawed flat camera vs curved side camera;
  shared eye axes for the eye-polar flare field)
- `imperfect-graphics/src/scene/camera.ts`,
  `core/kernel-queue.ts`, `core/wgsl.ts`,
  `renderer/gpu-world-renderer.ts` (shared eye axes uniform for flare)
- tests: `test/nexus-medium.test.ts`

## Verification

- Dropdown exposes Flat, Three-View and Partly Curved; default preserves
  Partly Curved.
- Flat hides side canvases and uses one full-width viewport.
- Three-View and Partly Curved use three panes; Three-View restores flat
  yawed pinhole side cameras while Partly Curved uses the curved side law.
- Eye-polar flare remains shared across three-view yawed panes.
- Projection initialization does not relayout before the render-state
  declarations are initialized (the splash screen dismisses normally).
- Node/web builds, docs-check and full test suite green.

## Outcome

Completed 2026-12-26. Added Projection dropdown and both alternate
projection modes; fixed high-bank side-pane terrain overdraw by clipping
behind-eye vertices through the standard near plane.
