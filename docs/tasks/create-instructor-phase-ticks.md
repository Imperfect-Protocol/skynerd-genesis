# Create instructor phase-ticks script and loader

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Summary:** Added shared `instructor-data.ts` loader/parser, `tools/create-instructor.mjs`, generated `weights/instructor-phase-ticks.json`, added 10 simulated seconds instructor-idle exit + `DEMO_MAX_TICKS` safety cap to `FlightSchool.prepareLesson()`, and wired loading into both the browser (`boot()`) and `tools/unified-network-record.mjs`.

## Goal

Eliminate the browser hang after clicking **DONE** in normal (AI) mode by moving `FlightSchool.prepareLesson()`'s synchronous `DemoFlight` dry-run into a standalone offline script (`tools/create-instructor.mjs`) and loading the recorded per-lesson `phaseTicks` file in both the browser app and the offline training script through the shared `FlightSchool` codebase.

## Current Behaviour

- Clicking **DONE** calls `new FlightSchoolShow(...)` → `startFlight()` → `SoloFlight` → `school.demoSeconds(lesson)` / `school.goalSpec(lesson)` → `FlightSchool.prepareLesson(lesson)`.
- `prepareLesson()` runs an unbounded `while (flight.step())` loop on a `DemoFlight` with a throwaway `new ServoPolicy()` purely to measure `phaseTicks` (used for attempt timeout caps and goal weights).
- Under the current physics, 12 of 21 lessons (`takeoff`, `climb_to_5000`, `descend_to_1000`, `climbing_turn_left_180`, `climbing_turn_right_180`, `steep_climbing_turn_right_180`, `steep_descending_turn_left_180`, `steep_descending_turn_right_180`, `stall_recovery`, `spin_recovery_left`, `spin_recovery_right`, `comprehensive`) saturate at full throttle (`1.00`) and ~30.1–31.1 m/s vs the `35.76 ± 2.5 m/s` (80 mph) level-flight target, so `LevelOffElement` / `SettleElement` never satisfy `levelTicks >= 1000` and the main thread hangs forever.
- Firefox profiler capture (`Firefox 2026-12-23 23.46 profile.jslb.gz`) confirmed the stack: `bootTraining` / `bootDone` → `FlightSchoolShow` → `startFlight` → `SoloFlight` → `demoSeconds` → `prepareLesson`.

## Expected Result

1. `tools/create-instructor.mjs` (plus `npm run create:instructor`) runs `DemoFlight` across all curriculum lessons, stops 10 s after the instructor's last lever movement (`INSTRUCTOR_IDLE_LIMIT_S = 10.0`, with `DEMO_MAX_TICKS = 100_000` as an outer safety cap), prints an `OK` / `STOP [idle-10s|max-ticks]` summary, and writes `weights/instructor-phase-ticks.json` (or a custom CLI output path).
2. `src/learning/instructor-data.ts` provides the shared format types, parser/validator, Node file loader (by filepath), browser `fetch` preload helper, and `hasInstructorMoved()`.
3. `FlightSchool` accepts `{ instructorData, instructorPath }` options, seeds its `prepared` map immediately when loaded (so `prepareLesson()` never runs `DemoFlight` when data is present), and stops 10 s after last instructor activity (plus `DEMO_MAX_TICKS`) in the fallback path.
4. Both the browser (`src/app/main.ts`, `src/app/unified-boot-pretrainer.ts`, `src/app/school-show.ts`) and weight training (`tools/unified-network-record.mjs`) load the file via the shared `FlightSchool` / `instructor-data` code.

## Constraints

- Keep `imperfect-graphics/` untouched.
- Keep `src/learning/` free of browser/DOM/app imports.
- Do not change physics or existing golden reference fixtures in this task.
- Keep `npm run build:node`, `npm run build:web`, and `npm test` green.

## Files Involved

- `src/learning/instructor-data.ts` (new)
- `src/learning/school.ts`
- `src/app/main.ts`
- `src/app/unified-boot-pretrainer.ts`
- `src/app/school-show.ts`
- `tools/create-instructor.mjs` (new)
- `tools/unified-network-record.mjs`
- `package.json`
- `weights/instructor-phase-ticks.json` (generated)
