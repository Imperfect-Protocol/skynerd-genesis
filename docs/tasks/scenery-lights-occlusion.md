# scenery-lights-occlusion

## Goal

Implement Issue 1 of T23: stop scenery and airport lights drawing over
terrain, and make GPU flora placement agree with CPU `Flora.excluded()`.

## Scope

- GPU world: depth-tested 3D structures (control tower, hamlet houses with
  ridge roofs, floodlight poles/lamp heads) alongside the existing GPU flora.
- GPU path: remove 2D painter tower/house/tree/boulder draws and 2D ground
  shadow overlays from `drawSolidObjects`.
- CPU fallback: keep painter-sorted solids but reject faces/objects and
  shadows occluded by terrain rays.
- GPU flora exclusion: mirror CPU airfield ellipse, paved surfaces and roads
  exactly; add deterministic placement parity coverage.
- Airport lights: keep only glows/pools/flare/glare on additive layers;
  feather light/pool visibility through terrain and object occlusion masks,
  and draw poles as solid geometry.
- Regression tests for structure placement, depth pipelines, flora parity,
  light occlusion/feather math and GPU-path source invariants.

## Verification

`npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
`npm run build`, `npm run build:wasmer` (unsandboxed per AGENTS.md).
