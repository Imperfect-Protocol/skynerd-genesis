# noon-nerdvision-flare

## Goal

Use the NerdVision (`panavision`) lens flare as the default for the Noon
time-of-day mood instead of no flare.

## Changes

- `src/app/scenario-defaults.ts`: `MOOD_DEFAULT_FLARE.noon = "panavision"`.
- `test/nexus-medium.test.ts`: expect Noon's default flare to be NerdVision.

## Outcome

Completed 2026-12-26. Noon scenarios now default to the NerdVision
(`panavision`) flare; updated the scenario defaults test.
