# projection-fov-slider

## Goal

Add a Field-of-View slider after the Projection dropdown:

- Flat: 67–120°, default 90° (16:9).
- Three-View: 90–180°, default 120° (16:9).
- Partly Curved: 90–180°, default 120° (16:9).

Each projection mode remembers its own FOV value; switching modes updates the
slider range/value and the shared focal length so the whole-view horizontal
FOV matches the chosen value.

## Files

- `index.html`, `web/style.css` (FOV range slider + readout)
- `src/app/render-state.ts` (`fov` state)
- `src/app/windshield-projection.ts` (`PROJECTION_FOV`,
  `clampProjectionFov`, `focalForFov`)
- `src/app/main.ts` (slider sync, per-mode FOV memory, focal derivation)
- tests: `test/nexus-medium.test.ts`

## Verification

- Pure FOV ranges/defaults and focal math tests confirm flat 90° and
  three-view/partly-curved 120° whole-view horizontal FOV.
- Toolbar HTML contains the FOV slider after Projection with initial range
  90–180 and value 120.
- Full suite 573 checks green; builds and docs-check green.

## Outcome

Completed 2026-12-26. Added the FOV slider with projection-specific ranges,
defaults, per-mode memory, and focal derivation for all projection modes.
