# black-world-shader-fix

## Goal

Fix the black 3D world caused by the new structure fragment shader missing
its `@fragment` stage attribute, add a WGSL entry-point regression audit, and
harden GPU pipeline creation so validation failures log clearly and fall back
to the CPU renderer.

## Changes

- Add `@fragment` to `solidFs` in
  `imperfect-graphics/src/kernels/structures.ts`.
- Audit all WGSL pipeline entry points for required stage attributes in tests.
- Wrap `GpuWorldRenderer.create` pipeline construction in a WebGPU validation
  error scope; log validation errors and return null (CPU fallback).
- Rebuild node/web/bundles and verify in the embedded browser with no WebGPU
  validation errors, capturing evidence for noon, night/dusk, centre and side
  viewports.
