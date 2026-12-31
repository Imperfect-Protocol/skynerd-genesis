# zen-fullscreen-cockpit-title

## Goal

Add a Zen mode that hides every panel except the cockpit and toolbar, fix the
fullscreen black-screen bug when panels are hidden, and remove the cockpit
title.

## Toolbar constraint

The toolbar keeps its exact existing row/control order; `#zen` stays
immediately left of `#fullscreen` in the first row so it remains reachable.
No controls are moved between rows.

## Changes

- `#zen` stays immediately left of `#fullscreen` in the first toolbar row;
  later `.bar-row` rows are hidden by
  `#app.zen #bar .bar-row:not(:first-child)`, and Escape also exits Zen.
  `zenMode` in `src/app/main.ts` toggles `#app.zen`, `aria-pressed`, and
  relayouts the sidebar. Zen hides `#stage`/`#sideGrip`,
  `#leftPanel`/`#leftGrip`, `#results`/`#bottomGrip`, and
  `#cockpit-foot`/`#narration`/`#status` while keeping the first toolbar row
  and `#cockpit` visible. Existing `mapHidden`/`plotsHidden`/`bottomHidden`
  state is untouched and restored on exit.
- `layoutSidebar()` treats Zen like fullscreen (`fullscreenMode || zenMode`):
  the cockpit view fills the available cockpit area rather than using 16:9.
- Fullscreen CSS has high-specificity rules for normal, `map-hidden`,
  `plots-hidden`, and both hidden together, always resolving to the single
  `sidebar` grid area. `#cockpit` remains flex/visible, `#cockpit-view` fills
  it, and the fixed `#leftPanel` overlay is hidden when `[hidden]`,
  `.plots-hidden`, or `.plots-closed`.
- Added `scheduleSidebarLayout()` (immediate + RAF relayout), called from
  `setFullscreenMode`, `setZenMode`, and `syncNativeFullscreen` (including
  native entry), plus a post-resize RAF and `ResizeObserver` on `#app` and
  `#cockpit`.
- Removed `.cockpit-head` / `#cockpit-title` from `index.html` and CSS,
  removed `cockpitTitle` and title construction from `main.ts`, and stopped
  `drawCockpitView()` writing a title element (title args kept
  optional/deprecated for compatibility). Updated `tools/restart-check.mjs`.
- Added T37 source/markup/CSS regression checks in
  `test/nexus-medium.test.ts`.

## Verification

- `npm test`: 640 checks passed (includes T37).
- `npm run build:web`, `npm run build:node`, `npm run build`,
  `npm run build:wasmer`, `npm run docs:check`: all passed.
- Embedded browser: Zen hides panels/text, keeps toolbar, and fills the
  cockpit below the toolbar; fullscreen with plots + map hidden and
  `#leftPanel.hidden` shows the full-viewport cockpit and floating controls
  with `#leftPanel` hidden; cockpit title absent.
