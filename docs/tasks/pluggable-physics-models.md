# Pluggable physics models

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress

## Goal

Make aircraft physics pluggable so simulation models can be selected and tested.

Implement the requested distributed point-momentum model alongside the current rigid-body impulse model.

## Requested model (distributed-points)

Per simulation iteration (fixed dt frame):

1. **DISTRIBUTE**: distribute aircraft angular momentum and linear momentum to each lever point as a temporary per-point LINEAR momentum buffer (per-iteration only). Coefficients are configurable/testable.
2. **INTEGRATE**: for each lever point apply linear forces acting on that point (airflow/engine/gravity as applicable) as linear impulse into that point buffer. No point torque state; only linear forces.
3. **COLLAPSE**: convert each point buffer back into aircraft linear momentum change and angular momentum change (`r x p` contribution), sum all points, update aircraft state.

Force propagation across iterations happens because point A's force changes aircraft momentum in iteration 1, which is redistributed to point B in iteration 2.

## Constraints

- No hacks/workarounds/fake physics.
- Numeric integration per frame (50 Hz dt path).
- `Torque = r x F`; angular momentum changes by torque/force impulses.
- Keep existing model selectable.

## Files

- `src/physics/rigid-body.ts`
- `src/physics/aero.ts`
- `src/physics/physics-model.ts` (new)
- `src/physics/` tests
