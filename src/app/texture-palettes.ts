/**
 * Sampled real-world texture palettes (reference/textures/*.jpg).
 *
 * Each palette is a 5-colour (4 for tarmac) dominant-colour histogram
 * quantized from the corresponding reference texture, sorted dark to
 * bright and stored with its sampled frequency. Rendering maps procedural
 * noise through the cumulative frequencies so colours appear in roughly
 * their sampled proportions instead of as an unweighted dark/bright pair.
 */
import { Biome } from "./land.js";

export type RGB = readonly [number, number, number];

export interface PaletteStop {
  readonly colour: RGB;
  readonly frequency: number;
}

/** 5 evenly-spaced stops between a dark/bright pair (untextured biomes). */
function rampPair(dark: RGB, bright: RGB): readonly PaletteStop[] {
  const n = 5;
  return Array.from({ length: n }, (_, i) => {
    const t = i / (n - 1);
    return {
      colour: [
        Math.round(dark[0] + (bright[0] - dark[0]) * t),
        Math.round(dark[1] + (bright[1] - dark[1]) * t),
        Math.round(dark[2] + (bright[2] - dark[2]) * t),
      ] as RGB,
      frequency: 1 / n,
    };
  });
}

/** Biome palettes: sampled from the reference textures where one exists
 *  (grass, gravel/rock, forest, bog); dry mud and water keep their pairs. */
export const TEXTURE_PALETTES: Readonly<Record<Biome, readonly PaletteStop[]>> = {
  // grass.jpg — 5 dominant colours, 9.9/21.3/46.2/17.8/4.8%,
  // chroma boosted +3 dB around luma
  [Biome.Grass]: [
    { colour: [50, 51, 0], frequency: 0.099 },
    { colour: [79, 65, 0], frequency: 0.213 },
    { colour: [106, 87, 0], frequency: 0.462 },
    { colour: [147, 110, 33], frequency: 0.178 },
    { colour: [174, 149, 91], frequency: 0.048 },
  ],
  [Biome.Dry]: rampPair([38, 35, 9], [110, 78, 25]),
  // gravel.jpg — 5 dominant colours, 5.9/15.9/46.1/29.7/2.4%,
  // chroma boosted +3 dB around luma
  [Biome.Rocky]: [
    { colour: [42, 34, 10], frequency: 0.059 },
    { colour: [76, 58, 25], frequency: 0.159 },
    { colour: [97, 79, 41], frequency: 0.461 },
    { colour: [114, 99, 62], frequency: 0.297 },
    { colour: [142, 127, 89], frequency: 0.024 },
  ],
  // forest.jpg — 5 dominant colours, 21.7/35.8/32.1/2.7/7.7%,
  // net -7 dB (darkened -10 dB, then +3 dB brighter), +3 dB saturation
  [Biome.Forest]: [
    { colour: [20, 13, 0], frequency: 0.217 },
    { colour: [43, 22, 0], frequency: 0.358 },
    { colour: [52, 34, 0], frequency: 0.321 },
    { colour: [55, 41, 22], frequency: 0.027 },
    { colour: [69, 41, 7], frequency: 0.077 },
  ],
  [Biome.Water]: rampPair([30, 62, 92], [42, 84, 122]),
  // bog.jpg — 5 dominant colours, 55.0/31.5/9.2/3.5/0.8%, darkened -6 dB,
  // chroma boosted +3 dB around luma
  [Biome.Bog]: [
    { colour: [20, 12, 3], frequency: 0.550 },
    { colour: [41, 26, 11], frequency: 0.315 },
    { colour: [47, 38, 11], frequency: 0.092 },
    { colour: [54, 43, 24], frequency: 0.035 },
    { colour: [76, 55, 35], frequency: 0.008 },
  ],
};

/** tarmac.jpg — 5 dominant colours, 16.8/31.3/27.9/23.9/0.1%. */
export const TARMAC_PALETTE: readonly PaletteStop[] = [
  { colour: [56, 40, 31], frequency: 0.168 },
  { colour: [71, 56, 47], frequency: 0.313 },
  { colour: [83, 69, 58], frequency: 0.279 },
  { colour: [96, 83, 73], frequency: 0.239 },
  { colour: [131, 120, 108], frequency: 0.001 },
];

/** Tree-canopy coverage fraction of the 3x forest planting (~2.55 trees
 *  per 20 m cell × ~54.5 m² mean canopy / 400 m² cell ≈ 0.35). */
export const FOREST_TREE_MIX = 0.35;

/** tree.jpg — 5 dominant canopy colours, 43.6/17.1/17.1/18.5/3.7%. */
export const TREE_PALETTE: readonly PaletteStop[] = [
  { colour: [41, 37, 15], frequency: 0.436 },
  { colour: [58, 72, 16], frequency: 0.171 },
  { colour: [71, 57, 23], frequency: 0.171 },
  { colour: [82, 87, 20], frequency: 0.185 },
  { colour: [121, 135, 29], frequency: 0.037 },
];

/** Below-horizon sky backdrop: equal blend of mud, grass and forest (with
 *  the tree-canopy mix) palette midpoints. Any tiny terrain LOD gap shows
 *  this earth tone instead of sky. */
export const SKY_GROUND_COLOUR: RGB = (() => {
  const mud = samplePalette(TEXTURE_PALETTES[Biome.Dry], 0.5);
  const grass = samplePalette(TEXTURE_PALETTES[Biome.Grass], 0.5);
  const forestBase = samplePalette(TEXTURE_PALETTES[Biome.Forest], 0.5);
  const tree = samplePalette(TREE_PALETTE, 0.5);
  const forest = mixRGB(forestBase, tree, FOREST_TREE_MIX);
  return [
    (mud[0] + grass[0] + forest[0]) / 3,
    (mud[1] + grass[1] + forest[1]) / 3,
    (mud[2] + grass[2] + forest[2]) / 3,
  ];
})();

export function mixRGB(a: RGB, b: RGB, t: number): RGB {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

/** Frequency-weighted mean colour of every stop in a palette. Distant
 *  terrain blends toward this mean rather than one endpoint colour. */
export function paletteMean(stops: readonly PaletteStop[]): RGB {
  let r = 0.0;
  let g = 0.0;
  let b = 0.0;
  let total = 0.0;
  for (const stop of stops) {
    const f = stop.frequency;
    r += stop.colour[0] * f;
    g += stop.colour[1] * f;
    b += stop.colour[2] * f;
    total += f;
  }
  const inv = total > 0.0 ? 1.0 / total : 0.0;
  return [r * inv, g * inv, b * inv];
}

/** Sample a weighted palette at t in [0,1]: stops sit at their cumulative
 *  frequency midpoint, with smooth interpolation between neighbours. */
export function samplePalette(stops: readonly PaletteStop[], t: number): RGB {
  const u = Math.max(0, Math.min(1, t));
  let acc = 0;
  let prevPos = 0;
  let prevColour = stops[0]!.colour;
  for (let i = 0; i < stops.length; i++) {
    const stop = stops[i]!;
    const pos = acc + stop.frequency * 0.5;
    if (i > 0 && u <= pos) {
      const span = Math.max(pos - prevPos, 1e-6);
      return mixRGB(prevColour, stop.colour,
        Math.max(0, Math.min(1, (u - prevPos) / span)));
    }
    prevPos = pos;
    prevColour = stop.colour;
    acc += stop.frequency;
  }
  return prevColour;
}
