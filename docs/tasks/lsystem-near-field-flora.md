# lsystem-near-field-flora

## Goal

Add deterministic near-field L-system detail for trees, grass and boulders
(T44), while keeping the existing cone and low-poly boulder representations
as distance fallbacks.

## Current behaviour

- `FloraClump` plants trees on a 20 m lattice in a 1536 m region and draws
  every tree as one instanced cone; boulders are one instanced low-poly
  icosahedron. Grass is terrain colour only.
- There is no near-field branching tree geometry, grass blade geometry or
  dented rock hierarchy.

## Expected result

- **Shared seed and LOD:** deterministic seed from terrain weight, quantised
  world `(x, y)` and height/size; exponential distance LOD.
- **Trees:** seeded L-system trunk and recursive branches in the nearest
  640 m patch; the last LOD level is a trunk plus cone canopy
  (`TREE_BRANCH_RADIUS_M` ≈ 443.6 m to 640 m), with existing cones outside.
- **Grass:** very-close 112 m tufts with 1–3 seeded curved blades; colour
  sampled through `smoothGroundColour` from the terrain beneath; fallback is
  terrain texture only.
- **Boulders:** seeded dented root rocks within 240 m, child rocks within
  80 m and grandchild rocks only very close; roots/large rocks first, small
  rocks dropped first under the instance cap; existing low-poly boulder is
  the far fallback.
- **Rendering:** dedicated instanced branch, grass blade and rock-detail
  pipelines in `FloraClump`, using tile-index culling and capped instance
  buffers; world textures and camera position wired from
  `GpuWorldRenderer`.
- **CPU parity:** `Flora` mirrors the seed/LOD laws; the CPU painter stays
  2D and documents that simplification.

## Constraints

- Keep existing placement, density and exclusion rules unchanged.
- Keep public fallback cone/boulder draws and shader shading laws shared.
- Keep tests, builds and documentation green; verify WebGPU in the embedded
  browser with no validation errors.

## Files

- `imperfect-graphics/src/kernels/flora-detail.ts`
- `imperfect-graphics/src/kernels/flora-instances.ts`
- `imperfect-graphics/src/kernels/tile-index.ts`
- `imperfect-graphics/src/geometries/branch.ts`
- `imperfect-graphics/src/geometries/blade.ts`
- `imperfect-graphics/src/renderer/gpu-world-renderer.ts`
- `src/app/flora.ts`, `src/app/cockpit.ts`
- `test/flora-detail.test.ts`

## L-Systems Worker

- Added a dedicated `L-Systems Worker` (`src/app/lsystems-worker.ts`) plus
  render-thread client (`src/app/lsystems-client.ts`) so CPU-side L-system
  synthesis runs off the main thread.
- The worker builds a compact template cache: **11 seed buckets** (quantised
  tree seeds) -> **7 LOD levels** per tree (depth 1..7, nested from one
  full-depth tree). Trees scale and translate those cached templates instead
  of growing fresh recursive L-systems, keeping memory bounded.
- Multi-level LOD uses bounded 1–2-child branching, keeps the final
  cone-with-trunk band at 443.6–640 m by scaling the exponential falloff to
  `TREE_LOD_FALLOFF_M`, and spreads the ~2.4× canopy ball growth across the
  extra levels (`LEAF_BALL_LEVEL_GROWTH` ≈ 1.191 per level) so balls do not
  become huge and branch caps do not saturate.
- Worker requests carry camera position and `hexTerrain`/`erosion` flags;
  replies transfer packed branch/leaf/grass/rock instance buffers directly
  for GPU upload. The main thread only requests at ~10 Hz and uploads the
  latest buffers, with local synthesis retained as a fallback.

## Toolbar toggle

- Added a `L-systems` checkbox to the render toolbar before the Water/waves
  checkbox using the existing checkbox label markup, leaving the toolbar
  layout unchanged. It defaults on. Disabling it hides near-field L-system
  branches/leaves/grass/rocks and restores the old cone and low-poly boulder
  rendering (terrain-only grass).

## Final terrain height placement

- Flora detail, foliage and structures now seat on the final terrain
  height after all terrain transformations, including secondary-heightmap
  erosion and hexagonal near-field sampling: the app passes a
  `WorldTextures.heightAt(x, y, distance)` sampler backed by
  `LandUse.heightAt` with the camera-distance near weight, and flora detail
  uses it for tree, grass and rock bases. Structures use the same final
  terrain height for tower, house and flood-pole bases.

## Follow-up

- Branches now use an eight-sided, four-ring flared tapered geometry with
  thicker trunk/limb radii and forest-textured shading mapped along each
  trunk/limb, so near-field tree limbs read as substantial wood instead of
  thin sticks.
- Added sphere foliage balls on every terminal (last) branch at every
  ball LOD level, capped by `LEAF_MAX` and culled through the tree index
  map. Each ball samples the tree texture law (tree.jpg palette 6 with
  `colourPick` + noise grain) using a seeded random rotation/offset
  mapping. Ball radius grows by `LEAF_BALL_LEVEL_GROWTH` (1.55×) per LOD
  level toward the trunk so the exponentially fewer branches keep
  comparable canopy coverage.
- Doubled all near-field detail falloff distances: trees 160 → 320 → 640 m,
  grass 56 → 112 m, boulders 120 → 240 m and child rocks 40 → 80 m (tree LOD
  exponential falloff distance also doubles with the radius). The last tree
  level (depth 1) is a trunk branch plus the forest-coloured cone canopy;
  depth ≥ 2 uses branch L-systems with foliage balls. Per-tree detail caching
  keeps the expanded 640 m range from regenerating unchanged trees.

## Summary

Implemented deterministic seeded near-field flora detail: branch L-system
trees with substantial eight-sided branch geometry, exponential depth LOD,
forest-coloured ball foliage on terminal branches, a cone-with-trunk final
LOD level and cone fallback at 640 m; 112 m
terrain-coloured grass blade tufts with 3→2→1→0 leaf LOD; and recursive
dented boulder detail with root-first budgets and low-poly fallback at
240 m. Added tile-index records/pipelines for branches, leaves and grass,
geometry modules, CPU parity mirrors and regression checks.
