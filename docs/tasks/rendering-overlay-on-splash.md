# rendering-overlay-on-splash

## Goal

Match the Train Done transition for the opening splash: when the splash
timeout (or click) fires, let the splash start fading while the
`Rendering the world…` readiness overlay appears on top of it and the
world builds, instead of waiting for the splash to disappear and switching
straight to the in-flight screen.

## Changes

- `web/style.css`: place the readiness overlay above the splash (z-index 160)
  and update the layering comment.
- `src/app/main.ts`: resolve the splash-dismissed gate when the splash fade
  starts (not after it is gone), so the overlay shows over the fading splash.
- `test/flight-readiness.test.ts`: update overlay z-index and splash-gate
  wiring checks.

## Outcome

Completed 2026-12-26. The splash fade now triggers in-flight entry immediately,
with the readiness overlay rendered above it (`z-index: 160`) while the world
builds; updated the flight-readiness tests.
