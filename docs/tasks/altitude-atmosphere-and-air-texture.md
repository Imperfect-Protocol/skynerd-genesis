# altitude-atmosphere-and-air-texture

## Goal

Add realistic altitude dependence to the simulation:

- ISA standard-atmosphere pressure/density as a function of geometric
  altitude (troposphere + lower stratosphere).
- Altitude-aware procedural air texture: mean wind follows a neutral
  logarithmic surface-layer profile over open grass (`z0 = 0.03 m`,
  reference 10 m), and gust/AoA turbulence intensity decreases with
  height (`ln(z_ref/z0) / ln(z/z0)`).
- Feed local density into aerodynamic loads and thrust density lapse;
  keep instructor trim/level-attitude helpers altitude-aware.

## Files

- `src/physics/atmosphere.ts` (new ISA pressure/density helpers)
- `src/physics/gusts.ts` (altitude-aware wind/turbulence profiles)
- `src/physics/aero.ts` (density-lapsed thrust, diagnostics)
- `src/physics/rigid-body.ts`, `src/physics/aircraft.ts` (density/AGL plumbing)
- `src/brain/adapters/simulator-adapter.ts`, `src/learning/school.ts`,
  `src/learning/gust-compensation.ts`, `src/brain/learning/emergency-latch.ts`
- tests, instructor phase ticks, docs

## Outcome

Completed 2026-12-27. Added ISA standard-atmosphere pressure/density
(`src/physics/atmosphere.ts`), density-lapsed thrust and altitude-aware
instructor trim/level-attitude helpers, and altitude-profiled wind/
turbulence in `ProceduralAirTexture` (neutral log profile z0=0.03 m,
10 m reference). Updated the C172 wind envelope to its documented 20 kt
limit, raised the instructor demo idle watchdog to 15 s for realistic
spin-recovery durations, regenerated instructor phase ticks (all 21
lessons complete), and added atmosphere/wind-profile regression checks.
Full suite 637 checks green; docs-check green.
