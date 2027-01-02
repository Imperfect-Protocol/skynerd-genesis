/**
 * The ground's render state — the mood-dependent rows of the CPU
 * ground law (the GPU carries them in the Frame uniform; this is the
 * reference path's twin). One small record, set from the toolbar,
 * read by every sample: the relief's sun and the ambient scale.
 */
import type { SkyMood } from "imperfect-graphics";

export const groundRender = {
  /** Render-range scale (the GPU uniform's extras.x): scales the CPU
   *  ground's detail, fade and haze distances. */
  renderRange: 2.4,
  /** Hill shadows via the cached corner-ray field (the GPU features.z). */
  sunShadows: false,
  /** The sun's glare veil (the GPU features.y toggle's CPU twin). */
  glare: true,
  /** T43 hexagonal near-field terrain supersampling (CPU twin). */
  hexTerrain: true,
  /** Secondary-heightmap wall erosion toggle (GPU renderer feature). */
  erosion: true,
  /** The mood the relief's sun and the ambient follow. */
  mood: null as SkyMood | null,

  /** The toolbar's mood pick: the relief sun + ambient follow it. */
  setMood(mood: SkyMood): void {
    this.mood = mood;
  },
};
