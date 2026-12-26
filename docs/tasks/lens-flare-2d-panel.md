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
mountain silhouettes, leaving rings, streaks and ghosts intact. The outer flare (streaks, ring, ghosts) centres on the
centroid of the visible area of the central glow; when fully visible that is
the actual sun centre. The flare is hidden unless at least 3 of the 5 sun
visibility rays are unoccluded; EMA tau is 0.12 s. The hot core/halo itself stays at the actual sun centre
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
