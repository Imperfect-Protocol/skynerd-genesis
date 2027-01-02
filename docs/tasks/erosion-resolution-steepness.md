# erosion-resolution-steepness

## Goal

Increase the secondary erosion vector map resolution and make the
heightmap sample displacement proportional to terrain steepness: steep
walls erode fully, gentle slopes erode next to none.

## Current behaviour

- Secondary vector field is 128×128 (64 m texels) and `EROSION_K = 3` is
  applied uniformly at every sample point when `EROSION` is enabled.

## Expected result

- Secondary vector field is 256×256 (32 m texels) on both CPU and GPU.
- Displacement `k * weight(slope)` uses a smoothstep steepness weight:
  `0` at `slope <= 0.15`, `1` at `slope >= 0.55`, smooth in between.
- Slope is computed from the un-eroded base heightmap with central
  differences at one texel, identically on CPU and GPU.
- Gentle terrain and the flat airfield receive no erosion; steep walls
  receive the full `k = 3` displacement.

## Files

- `src/app/secondary-heightmap.ts`
- `src/app/land.ts`
- `imperfect-graphics/src/core/wgsl.ts`
- `test/secondary-heightmap.test.ts`

## Verification

- `npm test`: 951 checks passed.
- `npm run build:node` and `npm run build:web`: passed.
- Embedded browser load: erosion enabled, no WebGPU validation errors.

