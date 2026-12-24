# Right-handed FLU coordinate frame alignment

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Summary:** Standardized on right-handed Z-up FLU (`+X` forward, `+Y` left, `+Z` up) across core, physics, top-down 2D view, and fixtures. Verified 50 mph right-yoke stall-spin enters a clean CCW left spin (`r > 0`, `hdg > 0`), left wing drop (`p < 0`, `bank < 0`), and leftward fall (`dY > 0`). All 212 checks through `brain-ux-monitor.test` pass.

## Goal

Eliminate the left-handed `(+X forward, +Y right, +Z up)` sign conflict against right-handed `Quaternion` and `r × F` math by standardizing on **right-handed Z-up FLU** (`+X forward`, `+Y left`, `+Z up`, $\vec{X} \times \vec{Y} = +\vec{Z}$):
- `p > 0` (+X) = **roll RIGHT** (`+bank`, right wing down)
- `q > 0` (+Y) = **pitch DOWN**
- `r > 0` (+Z) = **yaw LEFT / CCW** from above

## Root Cause Found

- `left_wing` / `left_aileron` were placed at `-Y` and `right_wing` / `right_aileron` at `+Y` (left-handed NEU assumption).
- With right-handed `Quaternion.integrateBodyRates()` and `r × F`, stalling the left wing at `ASI = 50 mph`, `AoA = 15°`, max right yoke produced `p = +2.46`, `r = -1.50`, `dY = -1.77 m`, while `bank = -atan2(right.z, up.z)` reported `+22.5°` (right wing down) and `hdg` reported `+58.6°` (CW).

## Changes

- `src/core/quaternion.ts`: update frame comment to right-handed FLU (`X forward, Y left, Z up`).
- `src/physics/aero.ts`:
  - Place `left_wing` / `left_aileron` at **`+Y`** and `right_wing` / `right_aileron` at **`-Y`**.
  - Normalize `chordwise` before projecting `liftDir` so sideslip lift direction is strictly perpendicular to local chordwise airflow.
  - Update sign convention header comments to right-handed FLU.
- `src/physics/rigid-body.ts`: compute `bank = Math.atan2(left.z, up.z)` (positive = right wing down).
- `src/app/main.ts`: align 2D top-down canvas mapping so `+Y` (left) plots left on screen.
- Regenerate `reference/c172-physics-frozen.json` and `weights/instructor-phase-ticks.json`.
- Verify the 50 mph right-yoke stall-spin produces CCW yaw (`r > 0`), left wing drop (`p < 0`, `bank < 0`), and leftward fall (`dY > 0`).
