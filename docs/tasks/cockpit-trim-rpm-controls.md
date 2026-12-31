# Cockpit trim, labels, RPM/throttle indicator (T41)

- **Who:** Nexus Auto
- **Started:** 2026-12-31
- **Status:** Done
- **Completed:** 2026-12-31

## Goal

Clean up the cockpit controls strip in `drawControlsView()`
(`src/app/cockpit.ts`):

- Make the trim scale a **vertical slider** (vertical track + horizontal
  marker/thumb), preserving the current trim value mapping and range:
  D trims nose-up (negative tab) and moves the slider **down**; E trims
  nose-down (positive tab) and moves the slider **up**.
- Remove the text labels `LEFT RUDDER`, `RIGHT RUDDER`, `YOKE`, `TRIM`, and
  `FLAPS`; keep the controls themselves and meaningful numeric readouts, and
  reclaim the empty text band without overlap. Keep the flap selector
  underneath the AERT direction grid (drawn before it, as before).
- Turn the existing multi-bar throttle indicator into the **RPM indicator**:
  keep segmented bars, warning lights and ticks; put the RPM text
  (`RPM <n>` or `RPM 0 · ENGINE OFF`) over the bar indicator, removing
  `THR %`; add a horizontal throttle-position auto-slider underneath the RPM
  bar (track spanning the bar width, marker at current throttle `inThr` 0..1,
  no label text), updating live.
- Preserve warning lights, ticks, engine-off state, and the cockpit
  veil/dead/sunk overlay behaviour at existing sizes/projections.

## Files

- `src/app/cockpit.ts` (`drawControlsView` layout/drawing)
- `test/cockpit-controls.test.ts` (new regression checks for labels,
  vertical trim geometry, RPM text placement, throttle slider)
- `test/run.ts` (register the new test)
- `docs/tasks/WORK.md`

## Verification

- `npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
  `npm run build`, `npm run build:wasmer` (unsandboxed per AGENTS.md).
- New checks assert removed label strings, vertical trim track/marker,
  RPM text over the bars without `THR %`, and throttle marker tracking.
