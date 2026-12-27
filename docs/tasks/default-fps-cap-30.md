# default-fps-cap-30

## Goal

Make the FPS cap default to 30 instead of Off.

## Changes

- `index.html`: selected option is now `30`; Off remains available.
- `RENDER_STATE.fpsCap` defaults to `30` (tests and timing docs updated).

## Outcome

Completed 2026-12-28. The app now starts with a 30 FPS render cap.
