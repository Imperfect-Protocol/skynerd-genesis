# Tame the light, spin-prone flight feel

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-24
- **Status:** In progress

## Goal

Keep the existing distributed lifting-surface rigid-body model, but make the
C172 feel heavier and better damped:

- Less prone to exceed 100 mph quickly (more drag / damping).
- Slower angular-momentum response so controls and disturbances do not snap the
  airframe into a spin; more aerodynamic damping of the phugoid and rates.
- Before a spin develops, a **visible wing drop for a moment** so the pilot can
  perceive and recover from the stall onset.

## Current behaviour (diagnostics at 3000 ft, 80 mph)

- Trim cruise at throttle 0.8 oscillates in pitch (±12°) and reaches 106 mph;
  full throttle held level passes 99 mph by 6 s and 105 mph by 12 s.
- Full elevator pull stalls all six horizontal surfaces in 0.7 s, pitching to
  27° in 1 s; full back + full aileron enters a spun state (all 7 surfaces
  stalled, |r| > 46°/s) by 0.83 s with no perceptible wing-drop phase.
- Full aileron at 80 mph yields only ~10–11°/s roll rate (aileron
  `aileronAoaEffectiveness = 0.35` vs the design `clDa = 0.15`).
- Post-stall lift in `src/physics/aero.ts` drops instantly to zero when
  `excess > 0` (`cl = stalled ? 0.0`), despite the header documenting a
  progressive loss over `stallLossRangeRad` with residual lift.

## Expected result

- More parasite/alpha drag and rate damping; angular momentum builds more
  slowly, so pitch swings and overspeed are subdued.
- Ailerons give a controllable roll rate so the pilot can catch a dropping wing.
- Stall lift fades progressively over the separation band: one wing drops first
  and rolls visibly for ~1–2 s before yaw/spin develops if controls are held.
- Regenerate frozen physics and instructor data; verify diagnostics and project
  tests (report the pre-existing `brain-control-chart.test` failure honestly).

## Likely files

- `src/physics/aero.ts` (drag, inertia/damping, stall progression, aileron
  effectiveness, tail/fin sizing coefficients)
- `test/physics.test.ts` (progressive stall assertions)
- `reference/c172-physics-frozen.json`, `weights/instructor-phase-ticks.json`
