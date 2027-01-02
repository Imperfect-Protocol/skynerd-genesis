# water-cfd-tile-simulation

## Goal

Add deterministic close-range 3D water wave mesh animation driven by a
precomputed static water interaction field and lazy per-water-tile fake-CFD
state, without changing physics/collision water behaviour.

## Design

- **Static field:** computed lazily per 192 m water tile and cached immutably:
  push-away vectors from shallow bottom/shoreline, contact normals/reflection
  strength, depth damping/shoaling, and deterministic procedural wave seed +
  contact impulses.
- **Tiles:** 192 m tiles (8×8 cells, 24 m cells), only water tiles allocate
  state. State is seeded when a tile enters the active region (near-field +
  immediate 192 m neighbour ring), retained while active, discarded when it
  leaves, and re-seeded on re-entry from the cached static field.
- **Fake CFD:** per fixed step, shallow-water-style height/velocity update
  using the static push field, contact reflection, depth damping/shoaling,
  seed relaxation and contact impulses; superposition gives interference.
- **Rendering:** GPU storage buffer carries the active tile grid (header +
  height/velocity/energy cells); WGSL samples tile height/slope inside the
  active near-field + ring and fades to the existing analytic water outside.
  Existing procedural normal remains the shading base.
- **Visual-only:** no changes to land/ground physics, collision, buoyancy or
  gameplay water level. CPU reference keeps analytic water.

## Files

- `imperfect-graphics/src/kernels/water-tiles.ts` (new simulation/cache)
- `imperfect-graphics/src/core/wgsl.ts` (tile sampling + water shader path)
- `imperfect-graphics/src/renderer/gpu-world-renderer.ts` (buffer + update)
- `test/water-cfd-tile-simulation.test.ts` (new tests)
- `test/run.ts` (register tests)

## Verification

- `npm test`: 988 checks passed (including 18 new
  `water-cfd-tile-simulation.test` checks for static field determinism and
  ranges, push-away direction/contact data, lazy water-only seeding,
  neighbour-ring seeding, retention, discard, re-entry re-seeding,
  deterministic bounded CFD updates, neighbour propagation, contact
  reflection, shader/renderer wiring and visual-only isolation).
- `npm run build:node` and `npm run build:web`: passed.
- Embedded browser load: WebGPU renderer active with the new storage-buffer
  binding and no WebGPU validation errors. (The other active session's
  uncommitted flora bare import in the physics worker graph was temporarily
  shimmed in the generated `build-web` artifact only for this browser check;
  source was untouched.)
