# Tune C172S physics and control calibration

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Reverted
- **Completed:** 2026-12-24
- **Summary:** Reverted at user request (`aero.ts`, `surfaces.ts`, `player-pilot.ts`, `test/physics.test.ts`, `reference/c172-physics-frozen.json`, and `SYLLABUS.idleThrottle` in `school.ts`). Regenerated `weights/instructor-phase-ticks.json` and rebuilt `build:node` / `build:web`.

## Goal

Tune `src/physics/aero.ts`, `src/physics/surfaces.ts`, `src/learning/school.ts` (`idleThrottle`), and `src/learning/player-pilot.ts` (normalized trim range `-1..0..1`) to match the official **Cessna 172S** POH / Maintenance Manual specifications.

## Changes

1. **`src/physics/surfaces.ts`**:
   - Add exact asymmetric C172S mechanical travel constants:
     - Aileron: up `20°` (`0.3491 rad`) / down `15°` (`0.2618 rad`)
     - Elevator: up `28°` (`0.4887 rad`) / down `23°` (`0.4014 rad`)
     - Rudder: `±17°44'` (`±0.3095 rad`)
     - Elevator trim tab: up `22°` (`0.3840 rad`) / down `19°` (`0.3316 rad`)
   - Update `SURFACE_LIMITS` to match the full C172S mechanical envelope (asymmetric per channel where documented).
   - Add `engineThrottleFromInput(input)` mapping knob input `0.0..1.0` → engine power `0.1..1.0` (knob fully out `0.0` = `0.1` idle).
   - Add `trimTabDeflectionRad(normalized)` mapping `-1..0..1` → full C172S trim tab travel (`-19°..0°..+22°`).
   - Add `surfaceDeflectionRad(channel, normalized)` mapping normalized `-1..0..1` / `0..1` control inputs to physical C172S radians.

2. **`src/physics/aero.ts`**:
   - `mass = 1157.0` kg (C172S MTOW 2,550 lb)
   - `alphaStall = 0.2967` rad (`17°`, clean NACA 2412)
   - `clMax = 1.50` (1g $V_{s1} \approx 53.7$ kt vs POH 53 KCAS / 48 KIAS)
   - `cd0 = 0.030` (clean parasitic drag)
   - `kInduced = 0.0545` (Oswald $e = 0.78$)
   - `thrustMax = 2450.0` N (~551 lbf static thrust; implied max ROC ≈ 816 fpm vs POH 730 fpm)
   - Apply `engineThrottleFromInput(throttle)` linearly inside `evaluateAero()` so `0.0` lever input maps to `0.1` engine idle without the `throttle³` dead zone.

3. **`src/learning/school.ts`**:
   - Set `SYLLABUS.idleThrottle = 0.0` (knob fully out; engine translates `0.0` → `0.1` idle).

4. **`src/learning/player-pilot.ts`**:
   - Store and expose `trim` in normalized `-1..0..1`, converting to elevator bias via `trimTabDeflectionRad()`.

5. **Fixtures & verification**:
   - Rebuild `build:node` and `build:web`.
   - Regenerate `reference/c172-physics-frozen.json` via `tools/freeze-physics.mjs` (or check if present) and `weights/instructor-phase-ticks.json` via `tools/create-instructor.mjs`.
   - Run `npm test` and report results honestly.

## Constraints

- Keep `imperfect-graphics/` untouched.
- Do not retrain `weights/unified-tensor-network.csv`.
