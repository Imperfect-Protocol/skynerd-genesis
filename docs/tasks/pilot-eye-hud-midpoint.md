# pilot-eye-hud-midpoint

## Goal

Lower the pilot eye line slightly so it sits at the midpoint between the upper
edge of the cockpit controls panel and the bottom edge of the HUD heading
indication (30 px from the top).

## Files

- `src/app/cockpit.ts` (`HEADING_INDICATION_BOTTOM`)
- `src/app/main.ts` (centre calculation)
- tests: `test/nexus-medium.test.ts`

## Outcome

Completed 2026-12-26. CentreY is now
`((viewH - stripH) + HEADING_INDICATION_BOTTOM) * 0.5`, placing the eye line
half the heading-tape height lower than the previous visible-viewport centre.
