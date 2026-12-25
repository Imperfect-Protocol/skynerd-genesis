# Correct aileron stall and spin

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** Done
- **Completed:** 2026-12-23
- **Summary:** Split the aileron/wing model into seven independent lifting surfaces, computed local AoA from air-relative airflow per surface, added progressive post-stall drag/lift loss with aileron full force loss, strengthened rudder authority, and used Euler rigid-body dynamics with aerodynamic damping. Physics and spin regression checks pass; the takeoff AI-tracking check currently fails because the trained weights were not retrained, as requested.

## Goal

Correct the C172 aileron stall and spin physics: an aileron that exceeds its critical AoA loses its orthogonal force, the corresponding wing drops, and the aircraft autorotates into a spin. Opposite aileron must not recover the spin; opposite rudder must be able to stop it.

## Constraints

- Use the C172 dimensions/areas: wing gross 16.17 m², ailerons total 1.70 m² (0.85 m² per side), tailplane 2.00 m², elevator 1.35 m², fin 1.04 m².
- AoA is computed from the local air-relative airflow, not simply from pitch.
- Forces and moments are computed per surface in the body frame and transformed into world axes.
- Do not retrain brain models.

## Changes

- `src/physics/aero.ts`: separate left/right wing and aileron surfaces with C172 areas; per-surface local airflow, AoA, stall loss, drag and force; progressive post-stall loss for wing/stabiliser surfaces and full aileron force loss; stronger rudder force.
- `src/physics/rigid-body.ts`: full Euler rigid-body angular dynamics (`I·ω̇ + ω × I·ω = M`) and aerodynamic damping from the existing damping coefficients.
- `test/physics.test.ts`: regression tests for independent surfaces, aileron force loss, wing-drop direction, and spin/rudder behaviour.
- `reference/c172-physics-frozen.json`: regenerated through `tools/freeze-physics.mjs`.

## Verification

- `node tools/test-run.mjs`: all physics checks pass; `brain-control-chart.test.ts` takeoff AI tracking currently fails because the model weights were not retrained.
- No brain model or training weights were changed.
