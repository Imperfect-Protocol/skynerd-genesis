# Flap AoA plots

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Completed:** 2026-12-25
- **Status:** Done

## Goal

Plot the left/right wing flap local angles of attack alongside their parent wings
in the existing SURFACE AoA faces.

## Result

- The left-wing AoA face carries `left_wing`, `left_flap` and `left_aileron`.
- The right-wing AoA face carries `right_wing`, `right_flap` and `right_aileron`.
- Flap traces use a deeper/darker shade of the face colour (`0.35×` vs the wing's
  `0.5×`) and a stronger stroke (`1.8 px` vs the wing's `1.0 px`).
- The live numeric readout lists wing / flap / aileron values, while the filled
  band still spans the main wing and its control surface.
- `AOA_SURFACES` now lists all ten lifting surfaces including both flaps.
- Updated the plotting tests for the ten surfaces, four faces, and flap styling.

## Verification

- Node and web typechecks pass.
- `brain-control-chart.test` new checks pass; the full suite still stops only on
  the documented pre-existing takeoff AI-tracking failure.
