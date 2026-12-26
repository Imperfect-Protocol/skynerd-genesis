# panel-collapse-scenario-sync

## Goal

Execute the revised plan's T7 and T8 additions:

- **T7:** Side/left panel grips collapse a panel completely when its dragged
  width falls below `PANEL_HIDE_PX = 64`; hidden panels reopen only after a
  reverse pull >64 px and track the pointer from the 64 px floor. Drag-collapse
  is independent from the data-driven `trace === null` plots hide via one
  `syncPlotsVisibility()` owner. Full-screen `#leftPanel` is 80% transparent
  (`rgba(8, 19, 29, 0.20)`) with no backdrop blur.
- **T8:** The Scenario dropdown(s) and `state.scenario` follow auto-advanced
  Next Manoeuvre lessons (`FlightSchoolShow.currentScenario()`), without
  firing `change` or calling `setScenario()`; manual Next Manoeuvre also syncs
  immediately; Drone Attack / Free Flight values are untouched.

## Files

- `src/app/panel-layout.ts` (pure `dragPanelWidth` law)
- `src/app/scenario-sync.ts` (pure `syncLessonScenario` helper)
- `src/app/main.ts`, `src/app/school-show.ts`, `web/style.css`
- `test/nexus-medium.test.ts`

## Verification

- Node and web TypeScript builds clean.
- Full suite passes 385 checks through `nexus-medium.test`, stopping only on
  the documented pre-existing `brain-control-chart.test` takeoff-tracking
  failure.
