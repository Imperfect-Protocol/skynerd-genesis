# physics-step-cap-100

## Goal

Cap fixed-step physics catch-up at 100 steps per rendered frame (one simulated
second at `DT = 0.01`), dropping excess backlog instead of running it.

## Changes

- `MAX_PHYSICS_STEPS_PER_FRAME = 100` in `src/app/frame-pacing.ts`.
- Explicit cap/backlog assertions in `test/frame-pacing.test.ts`.
