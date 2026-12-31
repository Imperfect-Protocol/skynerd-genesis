# lesson-switch-rendering-overlay

## Goal

Fix the first Free Flight → lesson switch freezing the tab without showing
`Rendering…`, and gate splash dismissal on successful instructor/network
preloads.

## Changes

- Make scenario switching async/awaited with a 1 s delayed `Rendering…`
  overlay that is skipped when the switch finishes quickly and kept until the
  first frame renders when it is needed.
- Gate splash fade on successful `preloadUnifiedNetwork()` and
  `preloadInstructorData()`; surface preload failures explicitly.
- Remove `goalSpec()` from `FlightSchoolShow.wiki`/`reportRows()` and early
  return in `updateBadge()` when there are no golden scores.
- Add a non-blocking fallback in `FlightSchool.prepareLesson()` for missing
  instructor metadata; browser `FlightSchool` instances never run synchronous
  `DemoFlight` dry-runs on the UI thread.
- Add regression tests for no-goalSpec label/report paths, async overlay
  ordering, splash preload gating, explicit preload failures and the
  metadata-missing fallback.
