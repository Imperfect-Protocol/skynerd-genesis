# firefox-fullscreen

## Goal

Make the fullscreen toggle work in Firefox.

## Cause

`enterFullscreen()` toggled `#app.fullscreen` (which sets the toolbar
`display: none`, hiding the clicked fullscreen button) before calling
`requestNativeFullscreen()`. Firefox can reject the native fullscreen
request once the triggering element has been hidden, and older Firefox
paths use the `moz*` fullscreen API rather than `webkit*`/unprefixed.

## Changes

- Reordered `enterFullscreen()` to call `requestNativeFullscreen()` before
  `setFullscreenMode(true)`.
- Added `mozRequestFullScreen`, `mozFullScreenElement`,
  `mozCancelFullScreen` and the `mozfullscreenchange` listener alongside the
  standard and `webkit*` APIs.
- Simplified native exit to look up the available exit method once native
  fullscreen is actually active.
- Extended the fullscreen source regression check.

## Outcome

Completed 2026-12-27. Firefox native fullscreen request happens while the
button/user activation is still live, with moz-prefixed fallbacks.
