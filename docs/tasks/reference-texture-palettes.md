# reference-texture-palettes

## Goal

Sample the real-world textures in `reference/textures/` and use their
dominant colours/frequencies in the game.

## Sampled palettes (dominant colours + frequencies)

- **grass.jpg** (5 colours): `#313203` 9.9%, `#4A400C` 21.3%,
  `#645616` 46.2%, `#896F38` 17.8%, `#A7956C` 4.8% — Grass stops.
- **forest.jpg** (5): `#2A1B08` 21.7%, `#55340F` 35.8%,
  `#674D13` 32.1%, `#725C3F` 2.7%, `#8C5E29` 7.7% — Forest biome.
- **bog.jpg** (5): `#23180C` 55.0%, `#49351F` 31.5%,
  `#584B26` 9.2%, `#65553C` 3.5%, `#8E6F54` 0.8% — Bog biome.
- **gravel.jpg** (5): `#282211` 5.9%, `#473A23` 15.9%,
  `#5C4F34` 46.1%, `#6E6349` 29.7%, `#8A7F64` 2.4% — Rocky/gravel biome.
- **tarmac.jpg** (5): `#38281F` 16.8%, `#47382F` 31.3%,
  `#53453A` 27.9%, `#605349` 23.9%, `#83786C` 0.1% — roads/runway tarmac.
- **tree.jpg** (5): `#29250F` 43.6%, `#3A4810` 17.1%,
  `#473917` 17.1%, `#525714` 18.5%, `#79871D` 3.7% — tree canopy.

## Changes

- Added `src/app/texture-palettes.ts` with the weighted palettes and
  cumulative-frequency `samplePalette()`.
- CPU `ground.ts` biome colour and CPU `cockpit.ts` tree canopy now sample
  these weighted palettes; road/runway tarmac colours come from tarmac.jpg.
- GPU `wgsl.ts` carries the same weighted palette stops and
  `weightedPalette()`; `flora-instances.ts` tree canopy samples the tree
  palette; road/runway tarmac colours match CPU.
- Dry/mud and water keep their existing pair ramps as 5-stop weighted
  palettes (no reference texture provided).

## Outcome

Completed 2026-12-27. Terrain biomes, tarmac roads/runway and trees use the
sampled reference colours with their dominant frequencies. Full suite 655
checks green.
