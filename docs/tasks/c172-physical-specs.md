# c172-physical-specs

## Goal

Bring the simulated C172 airframe back in line with published Cessna 172S
POH / NACA 2412 data and remove the parameter tuning hacks flagged in
`docs/implementation/code_reviews/4b8bdde.md`.

## Planned changes

- Aero: use a physical clean-wing CLmax (~1.55, 53 KCAS at 2550 lb) and
  NACA 2412 zero-lift/stall alpha; remove the `wingLiftCurvature` hack;
  set full-flap CL gain from the POH 48 KCAS flap stall (~0.34); update
  instructor stall target/tests to the C172 stall speed.
- Gear: nose-wheel steering limit from the C172S POH (~10 deg pedals
  alone, 30 deg with differential braking) instead of 20 deg.
- Contact: fix the dead static-compression ternary by carrying each
  wheel's own static compression; document effective impact compliance.
- Water: use hull-point displaced volumes instead of an equal mass share
  and use `waterDepthAt` for shallow-water immersion; derive point drag
  area from hull geometry.
- Brain/profile metadata: replace stale 1111 kg / 22.37 m/s synthetic
  values with the 1157 kg C172S mass and POH stall reference.
- Regenerate frozen physics reference and instructor phase ticks.

## Outcome

Completed 2026-12-26. Restored C172S/POH aircraft parameters: clean
CLmax 1.50 and full-flap gain 0.33 (53/48 KCAS stalls), removed the
wing-lift curvature hack, 10 deg pedal nose-wheel steering (30 deg with
differential braking), fixed per-wheel static compression in contact,
hull-volume buoyancy/drag with water-depth immersion, and updated
profile/sensor/art mass and stall references to 1157 kg / 27.19 m/s.
Removed scripted Free Flight velocity zeroing, 2 m ground fallback and
0.5 damage crash threshold; sinking now follows actual hull submergence;
simulator perturbation is documented as initial-condition only. Updated
instructor steep-turn entry speeds and stall targets to the physical
C172 envelope, regenerated the frozen physics reference and instructor
phase ticks (all 21 lessons complete), and added physics/contact/water/
gear/override regression checks. Full suite 633 checks green.
