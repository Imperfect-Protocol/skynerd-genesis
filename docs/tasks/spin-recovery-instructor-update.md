# spin-recovery-instructor-update

## Goal

Update the instructor spin-recovery demonstration (left/right and both legs
of the comprehensive flight) from run-5 (`spin_recovery_left-41`):

- `OppositeRudderElement`/`antiSpin` takes the spin sign and holds full
  opposite rudder constant (`-spinSign * RUDDER_LIMIT`) until rotation stops
  (`|rateR| <= 0.1`, `|rateP| <= 0.25`, `|bank| <= 0.6`), then neutralizes;
  never flip with instantaneous `rateR`; yoke neutral (aileron/elevator 0).
- Spin entry holds a deep stall (~40–45 mph) with stronger nose-up elevator
  and pro-spin aileron, `allowStall` and no stall-guard fighting.
- Recovery keeps idle through spin/dive/pullout, pulls firmly to level (~0°),
  then applies full throttle and climbs/levels at 3000 ft; mirrored right spin.
- Regenerate `weights/instructor-phase-ticks.json` and add tests.

## Files

- `src/learning/school.ts` (`ElementLaw.firmPitch`, `antiSpin` law,
  `StallWaitElement`/`DropWingElement`/`SpinElement`,
  `OppositeRudderElement(spinSign)`, `PushElement(firm)`, spin lessons and
  comprehensive leg)
- `weights/instructor-phase-ticks.json` (regenerated via
  `node tools/create-instructor.mjs`)
- `test/nexus-medium.test.ts`

## Verification

- Both spin recovery lessons complete to 3000 ft level-off (17,903 / 19,856
  ticks; comprehensive 84,260 ticks, 0 lessons capped).
- Tests cover deep entry (40–45 mph), spin established, held opposite rudder
  with no sign flip and neutral yoke, idle through dive/pullout, throttle
  only after level, and final 3000 ft level attitude.
- Full suite 597 checks green; builds and docs-check green.

## Outcome

Completed 2026-12-26. Updated instructor spin recovery laws and sequence,
regenerated instructor phase ticks, and added T18 spin-recovery tests.
