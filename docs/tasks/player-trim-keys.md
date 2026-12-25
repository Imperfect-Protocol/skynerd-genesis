# Player trim keys

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Completed:** 2026-12-23
- **Summary:** Added D/E elevator trim with a cockpit trim gauge and regression tests.

## Goal

Add player elevator trim:

- **D** — trim equivalent of yoke pull (nose-up).
- **E** — trim equivalent of yoke push (nose-down).
- Show the current trim on the cockpit controls view.

## Changes

- `src/learning/player-pilot.ts`: `KeyD` / `KeyE` input, persistent trim state, trim applied to Solo: Player and Pair: Player elevator commands.
- `src/physics/aircraft.ts`, `src/learning/school.ts`, `src/learning/mission.ts`: expose trim through the hand/decision contracts.
- `src/app/cockpit.ts`: `DroneView.trim` and a small trim scale + numeric readout.
- `test/player-pilot.test.ts`: regression tests for D/E and persistence.

## Verification

- Trim tests and physics checks pass.
- `brain-control-chart.test.ts` takeoff AI tracking still fails because the physics changed and the trained weights were not retrained (the user requested no retraining).
