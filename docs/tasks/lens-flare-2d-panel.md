# lens-flare-2d-panel

## Goal

Render lens flares as camera-space 2D effects on the whole cockpit-view panel:
3D projection math determines the flare centre X,Y, then the entire panel is
one flat render target (perfect ring circles, straight NERDVision streaks).
Only the MichaelNerd ring is squashed vertically to a 4:3 ellipse; flare
streaks stay straight and unsquished. MichaelNerd ghost reflections follow a
small-medium-big-medium-small size pattern, with the big reflection 36% of
the outer ring radius and hollow inside via a soft radial gradient. Ghost
reflections share the ring's 4:3 aspect. The flare centre is always the actual
sun centre; a terrain stencil ray-mask cuts out only the hot centre (core /
halo) when terrain occludes the sun, with feathered/bleeding edges through
mountain silhouettes, leaving rings, streaks and ghosts intact. Seven small radial star streaks (length 50% of the outer ring radius) emanate
from the centre and cycle blue/gold/purple for both MichaelNerd and
NERDVision; the star rotates with the aircraft bank direction at 1/3 speed, and each ray glows
with a soft halo twice the central glow size, softly blended into the
background with additive low-alpha layered passes and blurred edges. The flare is shown only
when the central sun ray is
unoccluded, its strength scales with the number of unoccluded rays (1..5),
and it is always drawn centred on the actual sun. Dynamic HDR exposure dimming
also scales with the unoccluded ray count: 5 rays = max dim, 1 ray = 0 dB,
0 rays = +2 dB, eased with a long 2.0 s exposure EMA. Visibility EMA tau is
0.12 s. The hot core/halo itself stays at the actual sun centre
and is masked by the feathered terrain stencil.
NERDVision shifts blue and MichaelNerd shifts purple.

## Files

- `src/app/windshield-projection.ts` (`PanelProjectionLayout`,
  `projectDirectionToPanel`, centre-aware inverse projection)
- `src/app/lens-flare.ts` (`FLARE_ASPECT = 2.35`,
  `FLARE_VERTICAL_SQUASH`, focal/centre-aware 2D geometry)
- `src/app/cockpit.ts` (`drawPanelLensFlare` + 2D Canvas drawing)
- `index.html`, `web/style.css`, `src/app/main.ts` (`#flareCanvas` full-panel
  additive layer, layout wiring)
- `imperfect-graphics/src/renderer/gpu-world-renderer.ts` /
  `world-renderer.ts` (per-pixel GPU flare removed/disabled)
- `test/nexus-medium.test.ts`

## Outcome

Completed 2026-12-26. Projected the flare centre from 3D eye direction to
whole-panel X,Y with the active projection law, drew all flare components as
2D Canvas ink on a single full-panel additive `#flareCanvas` (perfect ring
circles and straight streaks), squashed only the MichaelNerd ring to 4:3, added small-medium-big-medium-small
ghost sizing with a hollow 36%-of-ring big reflection, matched ghost aspect to
4:3, grew ring/streak geometry to 120% while keeping the hot centre size,
anchored flare at the actual sun centre, and added a terrain stencil cutout
for only the hot centre, shifted NERDVision blue and
MichaelNerd purple, disabled the GPU per-pixel flare, and sped up the visibility EMA to
0.25 s.
