# skip-pretrain-and-train-button

## Goal

Skip the pre-training screen on initial load and go straight to the in-flight
screen; expose a Train button to open the pre-training screen on demand.

## Files

- `index.html` (Train buttons, #boot hidden by default)
- `src/app/main.ts` (normal boot starts untrained in-flight world; Train opens
  bootTraining and replaces the school on DONE)
- `test/nexus-medium.test.ts`

## Outcome

Completed 2026-12-26. Initial boot (normal, skip, no-AI) goes straight to
in-flight; Train / fullscreen Train buttons open the pre-training screen and
return to flight on DONE.
