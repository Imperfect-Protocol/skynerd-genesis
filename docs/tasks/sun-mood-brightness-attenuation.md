# sun-mood-brightness-attenuation

## Goal

Apply per-sun brightness attenuation offsets in `SKY_MOODS`:

- dawn / dusk: +0 dB (unchanged)
- noon: +3 dB
- sunrise / sunset: -8 dB

## Files

- `imperfect-graphics/src/renderer/time-of-day.ts`
- `test/pipeline.test.ts`

## Outcome

Completed 2026-12-26. Applied the requested dB gains to the sun brightness
field for noon (+3 dB), sunrise/sunset (-8 dB), with dawn/dusk unchanged;
added pipeline test.
