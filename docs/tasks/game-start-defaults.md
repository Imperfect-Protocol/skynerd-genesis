# game-start-defaults

## Goal

On game start, default the controls to:

- `PIC = AI`
- `Second Seat = Instructor`
- Scenario = `Lesson 1: Takeoff`

## Changes

- `src/app/seating.ts`: change `DEFAULT_PIC` to `"ai"` and
  `DEFAULT_SECOND_SEAT` to `"instructor"`.
- `src/app/school-show.ts`: derive the initial controls mode from the
  seating defaults so the flight starts in AI control.
- `src/app/main.ts`: default scenario becomes `"takeoff"`.
- `index.html`: mark AI and Instructor as the initially selected options.
- Update tests and docs.

## Outcome

Completed 2026-12-26. Defaults now start the game with `PIC = AI`,
`Second Seat = Instructor`, and `Lesson 1: Takeoff`; `FlightSchoolShow`
derives its initial control mode from the seating defaults. Updated
`test/nexus-medium.test.ts` and the takeoff tracking check in
`test/brain-control-chart.test.ts` (now exercises the real AI-vs-instructor
comparison); full suite 625 checks green.
