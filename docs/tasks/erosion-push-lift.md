# erosion-push-lift

## Goal

When erosion has a strong push (steep-wall weight), also raise the sampled
terrain elevation slightly.

## Expected result

- Add `EROSION_LIFT_M = 2.0` m at full push.
- Lift scales quadratically with the existing steepness weight:
  `lift = EROSION_LIFT_M * weight * weight` — gentle slopes get effectively
  none, strong steep-wall pushes get the full lift.
- Applied after the heightmap blend on CPU and GPU so both single-map and
  hex near-field paths receive the same lift; the airfield stays flat.

## Files

- `src/app/secondary-heightmap.ts`
- `src/app/land.ts`
- `imperfect-graphics/src/core/wgsl.ts`
- `test/secondary-heightmap.test.ts`

## Verification

- `npm test`: 953 checks passed.
- `npm run build:node` and `npm run build:web`: passed.
- Embedded browser load: no WebGPU validation errors.

