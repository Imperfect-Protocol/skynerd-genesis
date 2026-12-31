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

The left/right viewport canvases stay full cockpit height and unchanged. The
middle HUD viewport stays at its reduced height above the cockpit overlay
(never made taller). The whole cockpit overlay keeps its original width and
rounded top shoulders and is rendered on top of the views: upper row
instruments/controls, bottom row centered bezel MFD. Its opaque dashboard
body spans the full overlay height so no terrain shows underneath. Reuse the
existing map renderer (T38/T39) for live map mode, airport, indicators,
trails and links.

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
  keeps side viewports at full `viewH` and middle viewport at `centerH`,
  keeps the cockpit overlay at original `stripW`/rounded shape with
  `panelH = stripH + gap + mfdHeight + bottom`, passes `cockpitControlsHeight`
  to `drawControlsView()` so controls draw in the upper row while the opaque
  dashboard body covers the whole overlay including the bottom MFD row; sizes
  MFD CSS + DPR backing; extract shared `drawMapCanvas()` used by `drawSky()`
  and `drawMfd()`; call `drawMfd()` each rendered frame; layout recalculation
  already runs on Zen/Fullscreen toggles, resize and native fullscreen changes.
- New `test/mfd-map.test.ts` registered in `test/run.ts`: sizing law, DOM/CSS
  visibility, shared map renderer, layout/relayout and draw wiring.

## Verification

`npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
`npm run build`, `npm run build:wasmer`.
