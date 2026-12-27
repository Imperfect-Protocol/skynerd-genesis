/**
 * The render state — the toolbar's sky choices, one mutable record
 * main.ts writes and cockpit.ts reads per frame (the CPU path's twin
 * of the GPU uniform's mood rows). Defaults ARE the classic look, so
 * the headless harness (no toolbar) renders exactly as before.
 */
import { SKY_MOODS, DEFAULT_TIME_OF_DAY,
         type SkyMood, type TimeOfDay } from "imperfect-graphics";

/** The lens flare families (the dropdown's choices). */
export type LensFlare = "none" | "panavision" | "michaelbay";

/** The cockpit projection modes (the Projection dropdown). */
export type ProjectionMode = "flat" | "three-view" | "partly-curved";

/** The render-range value at which haze equals the original x1 haze. */
export const HAZE_REFERENCE_RANGE = 2.4;

export const RENDER_STATE = {
  /** The sky mood the world wears (uniform on GPU, constants on CPU). */
  tod: DEFAULT_TIME_OF_DAY as TimeOfDay,
  /** The mood's unpacked row (kept live so the per-pixel loop never
   *  does a map lookup). */
  mood: SKY_MOODS[DEFAULT_TIME_OF_DAY] as SkyMood,
  /** The flare family drawn over the world, under the instruments. */
  flare: "michaelbay" as LensFlare,
  /** The cockpit projection mode. */
  projection: "partly-curved" as ProjectionMode,
  /** Whole-view horizontal field of view in degrees. */
  fov: 120,
  /** Render-range scale (the GPU uniform's extras.x): scales the
   *  high-detail terrain, texture-detail and haze distances. */
  renderRange: 1.0,
  /** HDR brightness multiplier (toolbar slider, default -3 dB). */
  brightness: 10 ** (-3 / 20),
};

/** The dropdown changed: swap the mood. */
export function setTimeOfDay(tod: TimeOfDay): void {
  RENDER_STATE.tod = tod;
  RENDER_STATE.mood = SKY_MOODS[tod];
}
