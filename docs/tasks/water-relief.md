# water-relief

## Goal

Add fragment-shader procedural water relief/normal mapping from the existing six-wave field, with a depth/shore amplitude envelope, CPU parity and shore-foam crest boost.

## Implementation

- `imperfect-graphics/src/core/wgsl.ts`: shared `WaterRelief` height/gradient evaluation from the six wave bands; `waterNormal` derives its normal from the relief gradient; `waterColour` applies the same depth/shore amplitude envelope; an additional distance envelope scales wave height/relief from larger near-field waves (`1.65`) down to tiny far-field waves (`0.10`) with a `2.6×` relief normal scale.
- `imperfect-graphics/src/kernels/terrain-quads.ts`: shore foam gains a slight crest boost from relief height.
- `src/app/ground.ts`: CPU `waterRelief`, `normalFromRelief`, `waterNormal`, `waterColour` and shore foam mirror the GPU envelope/relief.
- `test/hex-terrain.test.ts`: checks shared relief, envelope, foam crest and CPU/GPU wiring.

## Verification

`hex-terrain`, `pipeline` and `taxiways-aprons` tests pass; builds and docs check pass; browser render verified.


## Animated water mesh

- Added long-swell `waterMeshHeight()` (48–156 m wavelengths, 120–1400 m distance envelope) and displaced water vertices in the terrain vertex shader (`meshHeightAt`) so the water mesh itself rises/falls over time; near/far LOD stitch uses the same displaced height.
- Mirrored the animated water surface in CPU `Ground.waterMeshHeight` / `surfaceHeightAt`; `Ground.intersectRay` accepts time and `cockpit.ts` passes the render clock.
- Made depth texture binding visible to all shader stages so the vertex shader can sample water depth; verified GPU path without validation errors.


## Restored procedural parameters

- Restored the previous procedural six-wave water normal and colour formulas (old parameters/foam formula).
- Kept animated mesh height (`waterMeshHeight`) and added `waterMeshSlope`/`waterEffectiveNormal` so the old procedural normal map combines with the animated mesh wave slope for effective normals on GPU and CPU.


## Tile-limited animation

- 3D mesh displacement and mesh-derived effective normal slope are limited to the camera's nearest near-field tile plus one immediate 192 m far-cell neighbour ring (`waterTileWeight`), fading to flat beyond; CPU `Ground.waterTileWeight` mirrors the same bound.
