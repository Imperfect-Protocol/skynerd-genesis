# MFD Map in Zen + Fullscreen Modes (T42)

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31

## Goal

Add an MFD map as the bottom component of the cockpit's center column in Zen
and Fullscreen modes. Layout:

    LEFT VIEWPORT | HUD | RIGHT VIEWPORT
    LEFT VIEWPORT | UPPER COCKPIT: INSTRUMENTS AND CONTROLS | RIGHT VIEWPORT
    LEFT VIEWPORT | BOTTOM COCKPIT: MFD | RIGHT VIEWPORT

All three viewport canvases keep full cockpit height (no black bar above the
cockpit; the middle is not taller than the sides). Only in Zen and Fullscreen,
the whole cockpit overlay keeps its original width and rounded top shoulders
and is rendered on top of the views: the centered MFD bezel sits in the panel
with 4 vertical buttons on each side (left top-to-bottom: zoom out, zoom in,
none, none; right top-to-bottom: none, Grid mode, Topographic mode,
Hypsometric mode; vector icons only, no text), flaps/trim/rudder/yoke on the
left, and RPM/throttle + AERT direction grid on the right. The opaque rounded
dashboard body covers the overlay so no terrain shows underneath. Normal
(non-Zen, non-Fullscreen) cockpit drawing stays unchanged. Reuse the existing
map renderer (T38/T39) for live map mode, airport, indicators, trails and
links.

## Implementation

- `index.html`: add `<div id="mfd" hidden><canvas id="mfdCanvas"></canvas></div>`
  inside `#cockpit` immediately after `#cockpit-view`.
- `web/style.css`: MFD dark instrument bezel (rounded frame, inset screen),
  centered bottom overlay, hidden by default and shown only under
  `#app.zen #mfd` / `#app.fullscreen #mfd`.
- `src/app/panel-layout.ts`: named MFD height fraction/min/max, aspect ratio
  and dashboard offsets plus pure `mfdStripHeight()` / `mfdDisplaySize()`
  helpers.
- `src/app/main.ts`: MFD DOM refs; `layoutSidebar()` toggles MFD visibility,
  keeps all viewports at full `viewH`, keeps the cockpit overlay at original
  `stripW`/rounded shape with `panelH = mfdHeight + 2 * MFD_PANEL_PAD_PX`,
  passes `cockpitZenLayout` to `drawControlsView()` only when the MFD is
  visible (normal cockpit stays unchanged), sizes MFD CSS + DPR backing;
  extract shared `drawMapCanvas()` used by `drawSky()` and `drawMfd()`; call
  `drawMfd()` each rendered frame; layout recalculation already runs on
  Zen/Fullscreen toggles, resize and native fullscreen changes.
- `src/app/cockpit.ts`: `drawControlsView(..., zenLayout?)` keeps the normal
  layout untouched and routes Zen/Fullscreen to `drawZenCockpit()`, which
  draws the rounded dashboard, MFD button strips, flaps/trim/rudder-yoke on
  the left and RPM/throttle + AERT on the right around the centered MFD.
- New `test/mfd-map.test.ts` registered in `test/run.ts`: sizing law, DOM/CSS
  visibility, shared map renderer, layout/relayout and draw wiring.

## Verification

`npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
`npm run build`, `npm run build:wasmer`.
