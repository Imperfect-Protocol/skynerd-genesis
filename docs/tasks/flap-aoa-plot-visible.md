# Flap AoA plot trace visibility

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Completed:** 2026-12-25
- **Status:** Done

## Goal

Make the `left_flap` / `right_flap` traces visibly separate from the parent wing
traces in the SURFACE AoA plots when the flaps are deflected.

## Cause

The flap aerodynamic diagnostic reports the parent wing-section airflow angle for
stall/load modelling, which is almost identical to the wing's local AoA. The AoA
chart therefore plots the flap trace on top of the wing trace even with flaps
lowered, so no distinct flap line is visible.

## Expected result

- Flap diagnostics expose the actual local airflow angle relative to the
  deflected flap chord (hinge deflection included) for plotting.
- The flap load/stall physics continues to use the parent-section incidence.
- Deflected flaps plot as a distinct deeper/stronger trace; neutral flaps coincide
  with the wing, as their local geometry matches.
- Add a regression check for flap local AoA changing with deflection.

## Result

- `SurfaceAeroDiag.alpha` for `left_flap`/`right_flap` now reports the local
  airflow angle relative to the deflected flap chord (exact rotation about the
  wing span/dihedral axis). The force/stall physics continues to use the parent
  section incidence and hinge circulation increment.
- At neutral deflection the flap still coincides with the wing trace (thicker and
  darker, drawn over it). At 10°/20°/30° the flap line separates by roughly
  10°/20°/30° of AoA, so it is visible as its own trace.
- Added a regression check that the plot sampler receives a distinct `left_flap`
  AoA when deflected.

## Verification

- Node and web builds/typechecks pass.
- `auxiliary-controls.test` passes 210 checks.
- Full suite passes through all suites and stops only on the documented
  pre-existing `brain-control-chart.test` takeoff-tracking failure.
