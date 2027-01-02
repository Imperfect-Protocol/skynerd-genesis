# secondary-heightmap

## Goal

Add a low-resolution secondary heightmap: a 128×128 world-space 2D vector
field `(vx, vy)` mostly oriented southward (`-X`) with east/west deviations.
When `EROSION` is enabled, sample the heightmap at the shifted point
`(x1, y1) = (x - k*vx, y - k*vy)` with `k = 3`, regardless of whether `HEX`
near-field supersampling is enabled.

## Changes

- Added `src/app/secondary-heightmap.ts`:
  - `SECONDARY_TEX = 128`, `EROSION_K = 3.0`.
  - `sampleSecondaryGrid()` bilinear world-space sampler for the interleaved
    `(vx, vy)` field (normalised to unit vectors).
  - `erosionSamplePoint()` computes the shifted heightmap sample point.
- Updated `src/app/land.ts`:
  - Added deterministic 128×128 world-space secondary vector field
    (`secondaryHeightmapOf()` / `secondaryMapOf()` / `secondaryHeightmapAt()`),
    generated from low-frequency periodic noise: unit vectors mostly south
    with east/west deviations.
  - `heightAt()` samples `HEIGHT` and the rotated near-field maps at the
    shifted point when erosion is enabled; the baked height maps are not
    modified. `HEX=ON` still blends the three near-field orientations and
    `HEX=OFF` still samples the single base map, both at the shifted point.
  - Added runtime CPU toggle `setErosionEnabled()` / `erosionEnabledOf()`.
- Added an `erosion` toolbar checkbox immediately after `hex` and before
  `peaks` (toolbar layout otherwise unchanged). It toggles erosion sampling
  on CPU (`setErosionEnabled` / `groundRender.erosion`) and GPU
  (`RenderFeatures.erosion`, `setErosion` frame flag, 128×128 storage-buffer
  vector field and shifted `heightAt()` sampling in WGSL).
- Smoothed rocky terrain along road corridors: rock height jitter and rock
  render weight are attenuated within the road carriageway and shoulder so
  roads are driveable across rocky highlands.
- Added `test/secondary-heightmap.test.ts` (15 checks) and registered it in
  `test/run.ts`.

## Verification

- `npm test`: 949 checks passed (includes secondary-heightmap, hex-terrain
  alignment and water-relief checks).
- `npm run build:node` and `npm run build:web`: passed.
- Embedded browser check facing south confirmed the erosion on/off terrain
  shift with no WebGPU validation errors.
