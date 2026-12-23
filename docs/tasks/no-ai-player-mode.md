# No-AI player-only mode (`?no_ai=1`)

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Completed:** 2026-12-23
- **Summary:** Added `?no_ai=1` (no weights/pretraining/tensors/AI decisions, only Solo: Player, control/AoA plots kept). Also found the boot hang's root cause: `prepareLesson`'s unbounded DemoFlight loop never completes takeoff under corrected rigid-sum physics.

## Goal

Add a `?no_ai=1` URL flag for isolating physics from the learning stack.

## Implemented

- No preloaded unified-network weights, no boot pretraining, no online learning, no AI brain decisions.
- Controls dropdown offers only `Solo: Player` (locked).
- No tensors: GPU tensor engine, Astra monitor, AI state log tab and tensor plots are disabled.
- Physics plots (control levers + 7 surface AoA faces) remain visible in the left panel.
- `FlightSchoolShow` gained an `aiEnabled` flag; `ExamFlight`/`SoloFlight` gained `learnEnabled`, so player-only mode never runs `goalSpec`/`prepareLesson` (the instructor demonstration stamping pass).

## Root cause found (normal modes still affected)

`FlightSchool.goalSpec()` -> `prepareLesson()` runs `while (flight.step())` on a `DemoFlight` with `steps = Infinity`. Under the corrected world-frame rigid-sum physics, the takeoff demo reaches 1000 ft but never satisfies `LevelOffElement` (full throttle saturates and the climb continues), so the loop never ends. Every normal boot calls `goalSpec` (via `ExamFlight` and `reportRows`), freezing the main thread. This is the "stuck / booting..." hang, and it is learning/demo related rather than physics recursion.
