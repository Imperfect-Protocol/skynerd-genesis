# default-fps-cap-100

## Goal

Change the default FPS cap from 30 to 100.

## Implementation

- `RENDER_STATE.fpsCap` defaults to `100`.
- `index.html` marks the existing `100` option selected.
- Updated frame-pacing tests and timing documentation to expect the `100` default.

## Verification

- `frame-pacing.test` passes; builds and docs check pass.
