# restore-rendering-overlay

## Goal

Restore the visible `Rendering the world…` readiness overlay on both entry paths:

- Initial page load: splash → `Rendering the world…` → in-flight screen.
- Train button: Pre-Train screen → Done → `Rendering the world…` → in-flight screen.

## Current behaviour

- Initial boot starts the world while the splash (z-index 150) is still covering
  the readiness overlay (z-index 140); the overlay finishes and hides before
  the splash fades out, so the user only sees splash then flight.
- On Train Done, the overlay is shown immediately before a synchronous world
  rebuild and is hidden by the already-running frame loop before it can paint.
  The Done finish/rebuild stall happens while the Pre-Train screen is still up.

## Expected result

- The splash is fully gone before the initial in-flight entry shows the
  readiness overlay, and the overlay is painted for a minimum visible interval
  before fading.
- Clicking Done in the Pre-Train screen immediately shows the readiness overlay
  while the trainer finishes and the new school is built; the overlay stays up
  until the new flight view has rendered a frame, then fades.
- The overlay keeps its title/subtitle/progress semantics and safety timeout.

## Files

- `src/app/main.ts` (splash-hidden coordination, entry-pending readiness gate,
  minimum visible duration, overlay shown before world rebuild/finish)
- `test/flight-readiness.test.ts` (wiring checks)
- `docs/tasks/WORK.md`

## Outcome

Completed 2026-12-26. The splash now resolves before initial in-flight entry,
the readiness overlay is shown for at least 450 ms, and it remains gated while
the initial world or Train Done rebuild is pending; Done shows the overlay
immediately while the trainer finishes. `test/flight-readiness.test.ts` covers
the new wiring; full suite 624 checks green.
