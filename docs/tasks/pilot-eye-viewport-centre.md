# pilot-eye-viewport-centre

## Goal

Place the pilot eye line (projection centre / horizon / HUD reference) at the
vertical centre of the visible central viewport above the floating controls
console, instead of the centre of the whole cockpit panel canvas (too low).

## Files

- `src/app/main.ts` (derive centerY from view height minus controls strip
  height; pass to centre and side panes)
- `src/app/cockpit.ts` (camera centerY parameter, CPU curved projection and
  HUD/tapes use cam.cy, side panes share centerY)
- `src/app/windshield-projection.ts` (optional centerY in pane rays)
- `imperfect-graphics/src/scene/camera.ts` (off-centre pinhole projection)
- `imperfect-graphics/src/core/kernel-queue.ts`, `core/wgsl.ts`,
  `renderer/gpu-world-renderer.ts` (viewCenter uniform for pane rays and
  projection, framebuffer-scaled centre)
- tests: `test/nexus-medium.test.ts`

## Verification

- Pure ray tests confirm the eye line maps to the requested centerY and that
  curved side seams stay exact with a shifted centerY.
- Node/web builds, docs-check and full suite green.

## Outcome

Completed 2026-12-26. Shifted the cockpit projection centre, horizon, HUD
reference and tapes up to the centre of the central viewport above the
controls console, with matching CPU/GPU pane rays and side-pane seams.
