# Paired control-surface AoA plots

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress

## Goal

Every surface-AoA chart face should show two lines — main surface (darker) and its control surface (brighter) with the translucent band between them — for all four faces: left wing/aileron, right wing/aileron, stabilizer/elevator, vertical stabilizer/rudder.

## Current behaviour

All seven surfaces are simulated separately in `src/physics/aero.ts` (each has its own local airflow velocity, local AoA, lift/drag, stall, force and `r × F` moment). However, control deflection enters lift differently per surface: ailerons use `controlAoa = controlSign * aileronAoaEffectiveness * δ`, while elevator and rudder add `clControl * δ` directly to CL and keep their stall/AoA diagnostic at the *undeflected* base flow AoA. `surfaceAoAsFromDiag()` in `src/app/control-trace.ts` only unpacks paired wing/aileron values, and `AOA_FACES` in `src/app/control-chart.ts` has only one series for the vertical stabilizer.

## Expected result

Apply the same local control-incidence term (`controlAoa`) uniformly to all control surfaces in the stall/drag/AoA evaluation while retaining their existing `clControl` lift authority, expose each surface's `wingAlpha` and `aileronAlpha` (base flow vs control-surface incidence) in the diagnostic, populate both lines in `surfaceAoAsFromDiag()`, and add the rudder line to the vertical-stabilizer face. Update `test/brain-control-chart.test.ts` and physics/frozen-fixture expectations to match. No fake display state: plotted values must be the ones the physics evaluates.
