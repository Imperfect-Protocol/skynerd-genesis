# flare-ema-visibility

## Goal

Smooth the five-ray sun visibility field so the flare and glare never step or
flicker as terrain edges cross the sun:

- Flare anchor is the sun centre when the centre ray is unoccluded, otherwise
  the normalised average of the unoccluded edge-ray directions.
- Flare size, anchor position, and glare intensity ease with an exponential
  moving average (tau 0.18 s, clamped frame dt).
- Both CPU and GPU paths share the smoothed anchor and size scale; the sun
  disc stays at the true sun direction while the glow/glare follow the anchor.

## Files

- `src/app/lens-flare.ts` (`FlareVisibilityEma`, average visible anchor)
- `src/app/cockpit.ts` (EMA update, anchor/scale wiring for flare, sun glow
  and glare, side viewports)
- `imperfect-graphics/src/renderer/world-renderer.ts`,
  `renderer/gpu-world-renderer.ts`, `core/kernel-queue.ts`, `core/wgsl.ts`,
  `scene/sky-clump.ts` (flareCenter uniform, EMA scale/anchor on GPU)
- tests: `test/nexus-medium.test.ts`

## Verification

- Pure tests cover anchor selection and EMA easing of size and position.
- Node/web builds, docs-check and full suite green.

## Outcome

Completed 2026-12-26. Added EMA-smoothed flare visibility (size, anchor and
glare) shared by CPU/GPU, average visible-edge anchor when the sun centre is
occluded, and anchored glow/glare to the smoothed centre.
