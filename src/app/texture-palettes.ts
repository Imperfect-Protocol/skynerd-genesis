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
  // grass.jpg — 5 dominant colours, 9.9/21.3/46.2/17.8/4.8%
  [Biome.Grass]: [
    { colour: [49, 50, 3], frequency: 0.099 },
    { colour: [74, 64, 12], frequency: 0.213 },
    { colour: [100, 86, 22], frequency: 0.462 },
    { colour: [137, 111, 56], frequency: 0.178 },
    { colour: [167, 149, 108], frequency: 0.048 },
  ],
  [Biome.Dry]: rampPair([38, 35, 9], [110, 78, 25]),
  // gravel.jpg — 5 dominant colours, 5.9/15.9/46.1/29.7/2.4%
  [Biome.Rocky]: [
    { colour: [40, 34, 17], frequency: 0.059 },
    { colour: [71, 58, 35], frequency: 0.159 },
    { colour: [92, 79, 52], frequency: 0.461 },
    { colour: [110, 99, 73], frequency: 0.297 },
    { colour: [138, 127, 100], frequency: 0.024 },
  ],
  // forest.jpg — 5 dominant colours, 21.7/35.8/32.1/2.7/7.7%,
  // darkened -10 dB (linear gain 0.31623)
  [Biome.Forest]: [
    { colour: [13, 9, 3], frequency: 0.217 },
    { colour: [27, 16, 5], frequency: 0.358 },
    { colour: [33, 24, 6], frequency: 0.321 },
    { colour: [36, 29, 20], frequency: 0.027 },
    { colour: [44, 30, 13], frequency: 0.077 },
  ],
  [Biome.Water]: rampPair([30, 62, 92], [42, 84, 122]),
  // bog.jpg — 5 dominant colours, 55.0/31.5/9.2/3.5/0.8%
  [Biome.Bog]: [
    { colour: [35, 24, 12], frequency: 0.550 },
    { colour: [73, 53, 31], frequency: 0.315 },
    { colour: [88, 75, 38], frequency: 0.092 },
    { colour: [101, 85, 60], frequency: 0.035 },
    { colour: [142, 111, 84], frequency: 0.008 },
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

/** tree.jpg — 5 dominant canopy colours, 43.6/17.1/17.1/18.5/3.7%. */
export const TREE_PALETTE: readonly PaletteStop[] = [
  { colour: [41, 37, 15], frequency: 0.436 },
  { colour: [58, 72, 16], frequency: 0.171 },
  { colour: [71, 57, 23], frequency: 0.171 },
  { colour: [82, 87, 20], frequency: 0.185 },
  { colour: [121, 135, 29], frequency: 0.037 },
];

function mixRGB(a: RGB, b: RGB, t: number): RGB {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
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
