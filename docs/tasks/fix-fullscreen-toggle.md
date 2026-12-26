# fix-fullscreen-toggle

## Goal

Make the full-screen toggle reliably enter/exit the CSS full-screen
presentation even when the browser's native Fullscreen API is unavailable,
denied, or fires a null `fullscreenchange` during a rejected request.

## Changes

- `src/app/main.ts`: track whether native fullscreen was actually entered
  before letting `fullscreenchange` clear the CSS fullscreen mode; guard
  native fullscreen requests/exits with sync + async error handling and
  vendor-prefixed fallbacks.
- `test/nexus-medium.test.ts`: source check for the guarded fullscreen
  transition.

## Outcome

Completed 2026-12-26. The CSS full-screen mode now survives rejected or
unsupported native Fullscreen API requests; `fullscreenchange` only clears
the CSS mode after native fullscreen was actually entered and then exited.
Added sync/async guards and vendor-prefixed fallbacks, plus a source test.
