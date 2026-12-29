# C172 physics hacks cleanup (T23 issue 4)

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29

## Goal

Finish the physics-first C172 correctness pass from T23 Issue 4: remove the
remaining artificial aerodynamic/trim couplings, replace global rate scaling
with per-surface separated-flow damping, document/calibrate the remaining
contact/damage/water/bog closure constants with tests, and make Drone Attack
altitudes terrain-relative where the absolute 500 ft floor would fly into
hills.

## Current behaviour / confirmed suspects

- `src/physics/aero.ts` `aileronWingAlphaCoupling = 0.50` with
  `wingCouplingRateScale = min(1, (|p|+|r|)/0.1)` adds a rate-scaled parent
  wing incidence increment from aileron deflection — an artificial force
  adder rather than a deflected aileron panel.
- `separatedDampingScale = 1 - 0.65 * maxWingStallFraction` scales the
  global p/r local-flow rates using the worst wing stall fraction.
- `stallLossRangeRad = 0.08` and `wingStallMaxLoss = 0.85` lack a documented
  NACA 2412 / post-stall rationale or calibrated tests.
- `src/learning/player-pilot.ts` `trimElevatorBias()` adds the full trim-tab
  travel (up to +22°/-19°) directly to elevator command instead of a physical
  trim-tab effective elevator authority.
- `src/physics/contact.ts` / `damage.ts` stiffness/damping/friction, damage
  terms, the tree minimum 0.35, wheel/slope/rollover thresholds; `water.ts` /
  `bog.ts` drag/viscosity/depth and `sunk` fractions 0.65/0.35 need explicit
  calibrated-closure documentation with energy/submergence tests (and any
  scripted-looking special case removed).
- Drone Attack uses absolute 3000/500/1500 ft altitudes while terrain reaches
  ~1000 ft; the 500 ft attack floor can intersect hills. Check POH
  speeds/thrust/ISA consistency.

## Expected result

- Aileron deflection acts only through the physical deflected aileron
  panels (lift/drag/stall); no parent-wing incidence injection.
- Separated-flow rate damping is applied per surface from that surface's own
  local stall state, not as a global p/r scale.
- Post-stall lift-loss range/loss and all contact/damage/water/bog closure
  constants are documented with physical/energy rationale and regression
  tests; tree collision damage is energy-derived (no scripted minimum).
- Trim maps trim-tab deflection through a calibrated effective elevator
  authority; full trim covers the C172 operating speed envelope without
  adding 22° of elevator; trim-speed tests and reseat inverse mapping agree.
- Drone Attack attack floor/rally/flank altitudes are terrain-relative (or
  otherwise guaranteed clear of terrain) and mission-chain tests still pass.
- `reference/c172-physics-frozen.json` regenerated only for the reviewed
  aerodynamic changes via `tools/freeze-physics.mjs`; instructor ticks only
  if demonstrations require regeneration.

## Constraints

- Physics first: no fake overrides, no direct attitude/position/velocity/rate
  rewrites, no scripted crash rules. Parameter changes must be justified.
- Coordinate with the other T23 sessions: do not overwrite issue 1–3 hunks
  in shared files (`mission.ts`, `player-pilot.ts`, `surfaces.ts`,
  `test/nexus-medium.test.ts`).
- Keep existing builds/tests green; report any pre-existing failures honestly.

## Verification

`npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
`npm run build`, `npm run build:wasmer` (unsandboxed per AGENTS.md).
