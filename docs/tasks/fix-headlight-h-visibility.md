# fix-headlight-h-visibility

## Problem

Pressing H toggled the aircraft state, but in the default Noon mission the
headlight beam was completely off (`aircraftHeadlightLevel("noon") = 0`) and
the `LIGHTS ON` indicator was drawn at the bottom edge behind the controls
strip, so the toggle appeared to do nothing.

## Fix

- `aircraftHeadlightLevel("noon")` is now a subtle 0.2 (night/dusk/dawn
  unchanged); beam/pool/lamp alphas slightly boosted for daytime feedback.
- `LIGHTS ON` moved to the top-left of the cockpit view.
- H toggle falls back to `state.school.flyingEntry` if `scene().current` is
  null.
