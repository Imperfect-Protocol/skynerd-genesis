# night-sun-gain-3db

## Goal

Apply a +3 dB gain to the Night sky mood's sun/mood brightness field
(`SKY_MOODS.night.brightness`), replacing the previous 0.0 value.

## Changes

- `imperfect-graphics/src/renderer/time-of-day.ts`: Night brightness becomes
  `1.0 * dbGain(3)` with a `night +3 dB` comment.
- `test/pipeline.test.ts`: update the mood brightness attenuation check.

## Outcome

Completed 2026-12-26. Night mood brightness is now `1.0 * dbGain(3)` (+3 dB);
updated the pipeline mood brightness test.
