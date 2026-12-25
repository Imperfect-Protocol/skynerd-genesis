# Flaps balloon behaviour and key bindings

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Completed:** 2026-12-25
- **Status:** Done

## Goal

1. Restore `R` as the flight restart key and move Flaps Up to `G`.
2. Fix flap pitching moment so lowering flaps produces the expected balloon/upward
   VSI response instead of pitching the nose down and descending.

## Cause

The flap force points were placed at the trailing-edge station (`x = -0.45c`),
while the existing wing and aileron points act on the wing quarter-chord line
(`x = 0`). Flap lift therefore produced an excessive nose-down moment. Flap lift
increments are wing-section circulation effects and should act on the wing line
like the other wing panels.

## Changes

- Bind Flaps Down `F`, Flaps Up `G`, Wheel-Brake Left `C`, Wheel-Brake Right `V`.
  `KeyR` is removed from player control capture so the existing `r` restart
  handler runs again.
- Place `left_flap`/`right_flap` force points on the wing line (`x = 0`) at their
  span/dihedral stations, preserving wing+flap area-weighted centroid. This keeps
  the added flap lift as upward balloon force without the artificial nose-down
  lever arm.
- Update tests and control hints. Flap aerodynamic tests now expect a mild
  nose-up moment from drag above the CG, plus a regression check that extending
  flaps from trimmed cruise raises VSI and keeps the nose up instead of dropping.
- Regenerate `reference/c172-physics-frozen.json` via `tools/freeze-physics.mjs`
  after the flap station change.

## Verification

- Node and web builds/typechecks pass.
- `physics.test` passes against the regenerated fixture (all 6 runs bit-exact
  across two runs).
- `auxiliary-controls.test` passes (209 checks, including the new balloon check).
- Full suite passes through all checks and stops only on the documented pre-existing
  `brain-control-chart.test` takeoff AI-tracking failure.
