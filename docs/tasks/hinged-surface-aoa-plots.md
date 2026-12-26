# Hinged control-surface AoA plot traces

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Completed:** 2026-12-25
- **Status:** Done

## Goal

Make the elevator and flap AoA plot traces report the local airflow angle seen
by each hinged surface when deflected, so the stabilizer/elevator face shows two
lines when the elevator moves.

## Cause

The elevator (like the flap) is a hinged flap on its parent airfoil. The aero
model correctly uses the fixed parent-section incidence for stall/load physics
and applies a circulation increment from hinge deflection, so its diagnostic
`alpha` was the parent stabilizer incidence. The plot therefore drew the elevator
trace directly on top of the stabilizer trace.

## Expected result

- Elevator diagnostic `alpha` rotates its local chord/normal by the physical
  elevator deflection for plotting; force/stall physics still uses the parent
  tail incidence and DATCOM/elevator circulation increment.
- Flap diagnostic chord rotation uses the physical trailing-edge-down sign too
  (positive flap deflection increases local chord incidence), so its plot line
  moves upward when extended.
- Neutral surfaces still coincide with their parent surface.
- Regression tests check stabilizer/elevator separation under elevator input and
  flap local-AoA sign.

## Result

- `SurfaceAeroDiag.alpha` now reports the deflected-chord local airflow angle
  for both flaps and elevators, while `stallEffectiveAlpha` / force loading keep
  using the fixed parent-section incidence.
- Looking from behind the aircraft, positive flap deflection (trailing-edge
  down) increases the flap chord incidence (`alpha + deflection`); positive
  elevator deflection (trailing-edge up) decreases elevator chord incidence
  (`alpha - deflection`). Neutral surfaces coincide with their parent trace.
- The stabilizer/elevator plot now separates as soon as the elevator moves,
  matching the flap plot behaviour.

## Verification

- Node and web typechecks pass; node build passes.
- `physics.test` passes 123 checks (including elevator local-AoA vs parent stall
  incidence); `auxiliary-controls.test` passes 211 checks (flap local-AoA sign).
- Full suite passes through all checks and stops only on the documented
  pre-existing `brain-control-chart.test` takeoff-tracking failure.
