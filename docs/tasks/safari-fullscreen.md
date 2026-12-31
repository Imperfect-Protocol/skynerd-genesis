# safari-fullscreen

## Goal

Keep the Firefox fullscreen fix without breaking Safari.

## Cause

The previous change preferred standard `requestFullscreen` and added an
early `nativeFullscreenElement() === null` return in `exitNativeFullscreen`.
Safari's fullscreen state can live on `webkitCurrentFullScreenElement` and
its exit path uses `webkitExitFullscreen` / `webkitCancelFullScreen`; the
early return skipped exit when only WebKit state was present.

## Changes

- Prefer `webkitRequestFullscreen` when available, then standard
  `requestFullscreen`, then `mozRequestFullScreen` (Firefox has no WebKit
  method, so it still uses standard/moz).
- Recognise `webkitCurrentFullScreenElement` in native fullscreen state.
- Prefer `webkitExitFullscreen` / `webkitCancelFullScreen`, then standard
  and moz exit, and removed the early return so exit is always attempted.
- Keep requesting native fullscreen before toggling CSS fullscreen.

## Outcome

Completed 2026-12-27. Safari uses its WebKit fullscreen path again; Firefox
keeps the request-before-hide ordering and moz fallbacks.
