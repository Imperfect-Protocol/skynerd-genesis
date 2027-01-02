# water-cfd-animation

## Goal

Keep the T45 water tile waves visibly animating instead of settling to a
static seed pattern.

## Change

- Precompute the initial procedural state (all four long-swell frequencies)
  in the immutable static water tile field (`seedH`, `seedVx`, `seedVy`) and
  use it only as the initial tile seed; the procedural forcing is discarded
  after seeding and the worker simulates forward with low damping, push,
  shoaling, contact reflection and impulses.
- Raise seed amplitude 3x (`WATER_SEED_AMP_M = 4.95`) with matching
  height/velocity clamps so the CFD waves are visibly stronger.
- Dramatically amplify shore/bottom response: shoaling up to 2.5x near
  shore (`shoal = 1 + 1.5 * contact`), stronger shore wave seed, stronger
  contact impulses (`CONTACT_IMPULSE = 2.0`) and slightly amplified
  reflection (`0.45 + 0.8 * contact`, capped 1.2x).
- Move the simulation off the main thread into a dedicated **Water CFD
  Thread** (`src/app/water-worker.ts`) with its own separate heightmap ring
  buffer (`src/app/water-ring.ts`, 4 slots of header + f32 heights):
  - worker advances the tile simulation at **50 Hz** (`WATER_STEP_SECONDS =
    0.02`) and publishes each next water heightmap into the ring (8 slots,
    lock-free overwrite; producer never waits);
  - main thread (`src/app/water-client.ts` in `main.ts`) picks the **next map
    in the ring sequentially at 50 Hz** (`WATER_MAP_PICK_MS = 20`),
    uploads it directly to the GPU storage buffer, and keeps rendering
    everything else at full fps; it never runs water simulation and never
    copies/repacks tiles;
  - `GpuWorldRenderer` no longer simulates water; `setWaterMap()` uploads the
    ring payload (`array<f32>` header + height cells) for vertex/fragment
    sampling.
- Frequency split: the Water CFD Worker is seeded from the low-frequency
  procedural waves and outputs its full simulated water height + **normal
  map** (all simulated frequencies). On the render side the procedural water
  normal supplies the mid/high frequencies (0.5–7 m waves) and is combined
  with the CFD normal map; inside the active region the mesh height/slope
  comes only from the CFD worker (no procedural low-frequency mixing).
- Physics/collision/ground remain untouched; the water worker is separate
  from the physics worker and its ring is separate from snapshot/trace rings.

## Files

- `imperfect-graphics/src/kernels/water-tiles.ts`
- `imperfect-graphics/src/core/wgsl.ts`
- `imperfect-graphics/src/renderer/gpu-world-renderer.ts`
- `imperfect-graphics/src/kernels/terrain-quads.ts`
- `src/app/water-ring.ts`
- `src/app/water-worker.ts`
- `src/app/water-client.ts`
- `src/app/main.ts`
- `test/water-cfd-tile-simulation.test.ts`

## Verification

- `npm test`: 1003 checks passed.
- `npm run build:node` and `npm run build:web`: passed.
- Embedded browser check: Water CFD Thread ready, ring `writeSeq` advancing
  (~30 Hz), main thread consuming maps (`mapCount` increasing), no WebGPU
  validation errors.
