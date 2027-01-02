# erosion-quad-scale

## Goal

Set the erosion displacement scale `k` so that the maximum vector magnitude
`|(vx, vy)| = 1.0` corresponds to two near-field terrain quads of the mesh.

## Current behaviour

- Near-field terrain quad cell size is `NEAR_CELL = 12 m`.
- Erosion scale is `k = 3 m`.

## Expected result

- `k = 2 * NEAR_CELL = 24 m` on CPU and GPU.
- Maximum steep-wall displacement with a unit vector is 24 m (two quads).

## Files

- `src/app/secondary-heightmap.ts`
- `imperfect-graphics/src/core/wgsl.ts`
- `test/secondary-heightmap.test.ts`

## Verification

- `npm test`: 952 checks passed.
- `npm run build:node` and `npm run build:web`: passed.

