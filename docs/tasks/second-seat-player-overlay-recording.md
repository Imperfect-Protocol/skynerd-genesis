# second-seat-player-overlay-recording

## Goal

Replace Second Seat `Passenger` with `Player`; overlay bounded player
keyboard corrections on PIC's base levers (Instructor/AI/Student PIC) without
double-applying when PIC is also Player; never learn weights from the Player
seat; record every flight as a separate run with per-tick base/correction/final
controls and aircraft state; and download the whole session as one JSON file.

## Files

- `src/app/seating.ts`, `index.html`, `src/app/school-show.ts`,
  `src/learning/school.ts`, `src/learning/player-pilot.ts`
- `src/app/correction-recorder.ts` (pure multi-run recorder + `corrections/2`
  JSON exporter + safe filename)
- `src/app/main.ts`, `web/style.css`
- docs/documentation/04-artificial-intelligence.md, glossary.md
- tests: `test/nexus-medium.test.ts`

## Verification

- Node/web builds clean.
- `nexus-medium.test` passes all T14 checks: overlay math/clamps, no double
  apply, AI pristine, multi-run persistence across lesson switch/restart/
  Second-Seat change, JSON `corrections/2` with all runs, all Student 1..4
  snapshots, pristine AI metadata/reference hash, and download-not-clear.

## Outcome

Completed 2026-12-26. Multi-run recorder keeps every flight (restart, lesson,
scenario, PIC/Second-Seat changes) without clearing; one toolbar/fullscreen
`download corrections` button emits `corrections/2` JSON with all runs, all
Student whole-model snapshots and pristine AI metadata; downloading never
clears the recorder. Node/web builds clean; full suite 562 checks green.
