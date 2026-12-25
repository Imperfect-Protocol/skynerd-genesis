# Accurate flight physics: DATCOM elevator with matched static margin

- **Who:** ASI:One (ASI:Work)
- **Started:** 2026-12-25
- **Status:** Done

## Goal

Keep the DATCOM-based elevator increments introduced in the unstaged
`src/physics/aero.ts` changes, and bring the rest of the C172 airframe up to
published data so the aircraft is physically self-consistent. The unstaged
state fixed takeoff rotation but made the elevator ~4x stronger than the
airframe's static margin could balance, producing instant deep-stall
over-rotation and a violent stall/dive pitch cycle.

## Diagnosis (verified by simulation, `_tmp/probe.mjs` / `_tmp/roll-probe.mjs`)

- DATCOM elevator slope is ~1.15 Cm/rad (realistic; old linear model was
  `cmDe = 0.30`), while static stability stayed `cmAlpha = 0.35`. A half-yoke
  pull at 30 m/s demanded alpha ~54 deg: deep stall, flight path unchanged
  while nose rose, then a +22 to -30 deg pitch limit cycle on release.
- The elevator's section-CL increment is no longer bounded at all
  (`parentCl + controlDeltaCl` unclipped), so full nose-down stick demands a
  tail section CL of ~3.0, which no airfoil can produce.
- Roll physics is healthy (13 deg/s roll from an aileron step); "bank does
  not work" was a symptom of the pitch oscillation pinning alpha above the
  instructor's 0.7-critical-AoA aileron null.
- Chart bug (pre-existing since `915bdf6`): `control-trace.ts`
  `surfaceAoAsFromDiag` overwrites the wing AoA entries with the aileron
  rows' `wingAlpha`, which is now `0.0` for aileron rows.
- `school.ts` roll feedforward consumes `AeroTables.clP` as a positive
  damping magnitude; the reference value is now the accurate DATCOM
  `-0.4595`, silently flipping the feedforward.
- `test/physics.test.ts` still searches `vertical_stabilizer` for the fin
  diagnostic; since `915bdf6` the diagnostic names are `fin`/`rudder`, so the
  suite crashes.

## Changes

1. `src/physics/aero.ts`:
   - `cmAlpha = 0.9` (conventional Cm_alpha ~ -0.9, model sign flipped),
     `cm0 = -0.05` (Cm0 ~ +0.05): trim AoA ~3.2 deg, static margin matched
     to the DATCOM elevator authority.
   - `cmDe = 1.155`: the DATCOM centre slope, consumed by the school stick
     feedforward and the legacy `controlClPerRad` field.
   - Bound the total tail section CL to a flapped-airfoil envelope
     (+/-1.8); the parent-section polar keeps its own clean clamp.
2. `src/learning/school.ts`: use `-clP` (damping magnitude) in the roll
   feedforward, with the sign convention documented.
3. `src/app/control-trace.ts`: report every surface's own `alpha`; drop the
   stale `wingAlpha` override.
4. `test/physics.test.ts`: search the `fin` diagnostic by its real name.

## Constraints

- Deterministic simulation: same seed/inputs, same outputs.
- Takeoff rotation at ~65 mph must keep working (the behaviour the unstaged
  diff got right); verify with `tools/takeoff-debug.mjs` before/after.
- Keep the Cmq pitch-rate residual damping approach and its DATCOM
  `-6.232` floor; it is sign-consistent and not the oscillation driver.

## Verification

- `npm run build:node`, `npm run build:web`, `npm test`.
- Probes: yoke-free cruise holds trim; half pull trims to a higher AoA
  without instant stall; full pull stalls and recovers without a divergent
  cycle; aileron step still rolls ~13 deg/s.
- Regenerate `reference/c172-physics-frozen.json` and
  `weights/instructor-phase-ticks.json` through the project tools.

## Outcome addendum: the integrator conversion bug (2026-12-25)

The dominant "flight path does not follow the nose" cause was neither the
elevator nor the static margin: `rigid-body.step` integrated the body-frame
Euler equation (`dv/dt = F/m − ω×v`, which correctly removes the rotating-frame
term) and then converted the velocity back to world coordinates with the
start-of-step axes. Removing the frame term and not rotating the basis leaves a
spurious `−ω×v·dt` in the world velocity, dragging the flight path opposite to
every body rotation and inflating alpha by ~2x the accumulated rotation angle.
Fix: advance the attitude first and convert with the new axes. Verified with a
side-by-side integrator comparison (`_tmp/integrator-compare2.mjs`): identical
forces, stock pitch +6.3° with flight path −6.3°; corrected pitch +6.9° with
flight path following within ~1 s.
