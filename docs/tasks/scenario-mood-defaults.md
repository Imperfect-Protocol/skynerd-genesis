# scenario-mood-defaults

## Goal

Apply authored time-of-day and flare defaults per scenario, update lesson
altitudes, and keep night attenuation at 0 dB.

## Changes

- `scenario-defaults.ts`: per-scenario time-of-day and flare defaults applied
  on every scenario switch (including auto-advance).
- Climb lesson now 1000 ft -> 1500 ft; descend lesson now 1500 ft -> 1000 ft
  (scenario labels and phrases updated; instructor ticks regenerated).
- Night brightness attenuation documented as 0 dB.

## Outcome

Completed 2026-12-26.
