# in-flight-readiness-overlay

## Goal

Show a dimmed Syndinerd-style `WorldLoading` overlay while the in-flight
screen is prepared, then fade/hide it once the actual flight view is ready:

- Fixed full-screen dim (`rgba(4, 7, 11, 0.78)` + `backdrop-filter: blur(8px)`),
  centered 42px spinner ring, title (`Preparing flight school…` /
  `Rendering the world…`), subtitle (`Preparing terrain, textures and
  lighting`), and a progress bar, with `role="status" aria-live="polite"`.
- Shown on entering the in-flight screen (normal DONE, `?boot=skip`,
  `?no_ai=1`) until GPU world `ready` + side renderers ready (when the
  projection needs them) + first in-flight frame/layout; CPU fallback after
  first frame; safety timeout so it can never hang.
- Fades/hides with `aria-hidden`/`hidden` and `pointer-events: none`, never
  blocking input after ready; z-index 140 between `#boot` (100) and `#splash`
  (150) so an active splash remains clickable.

## Files

- `index.html` (`#flightLoading` overlay markup)
- `web/style.css` (dim/blur overlay, spinner, progress bar, fade/hidden)
- `src/app/readiness.ts` (pure readiness state helper)
- `src/app/main.ts` (show/refresh/hide wiring, GPU/side readiness flags,
  CPU fallback, safety timeout, first-frame settle)
- `test/flight-readiness.test.ts`, `test/run.ts`

## Verification

- Pure helper tests cover GPU pending, side-pane wait, flat projection,
  first-frame wait, ready, CPU fallback, side failure fallback and timeout.
- DOM/style/wiring tests cover overlay markup, semantics, CSS dim/blur/ring/
  progress/fade/z-index and main wiring.
- Browser smoke test confirms the overlay hides after readiness and the
  flight view renders normally.
- Full suite 608 checks green; builds and docs-check green.

## Outcome

Completed 2026-12-26. Added the readiness overlay, pure readiness helper,
main lifecycle wiring and T19 tests.
