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

/** FPS cap choices: 0 = Off (uncapped), otherwise frames/second. */
export const FPS_OPTIONS = [0, 10, 15, 20, 25, 30, 40, 50, 60, 100, 120] as const;
export type FpsCap = (typeof FPS_OPTIONS)[number];

export function parseFpsCap(value: string | number | null | undefined): FpsCap {
  const numeric = typeof value === "string" ? Number(value) : value;
  return FPS_OPTIONS.find((option) => option === numeric) ?? 0;
}

/** Lens flare and water simulation never run slower than this rate. */
export const MIN_WORKER_RATE_HZ = 100;

/** Worker simulation rate: at least 100 Hz, or the selected FPS if higher. */
export function workerRateHz(fpsCap: number): number {
  const selected = Number.isFinite(fpsCap) && fpsCap > 0 ? fpsCap : 0;
  return Math.max(MIN_WORKER_RATE_HZ, selected);
}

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
  renderRange: 2.4,
  /** Main-loop FPS cap: 0 = Off (uncapped), otherwise frames/second. */
  fpsCap: 100 as FpsCap,
  /** HDR brightness multiplier (toolbar slider, default -3 dB). */
  brightness: 10 ** (-3 / 20),
};

/** The dropdown changed: swap the mood. */
export function setTimeOfDay(tod: TimeOfDay): void {
  RENDER_STATE.tod = tod;
  RENDER_STATE.mood = SKY_MOODS[tod];
}
