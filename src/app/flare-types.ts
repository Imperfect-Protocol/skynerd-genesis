import type { LensFlare } from "./render-state.js";
import type { PanelProjectionLayout } from "./windshield-projection.js";

export interface FlareEyeAxes {
  readonly forward: readonly [number, number, number];
  readonly right: readonly [number, number, number];
  readonly up: readonly [number, number, number];
}

/** Per-frame input to the Flare Renderer Worker CPU geometry/occlusion pass. */
export interface FlareRenderParams {
  readonly active: boolean;
  readonly mode: LensFlare;
  readonly layout: PanelProjectionLayout;
  readonly eye: readonly [number, number, number];
  readonly eyeAxes: FlareEyeAxes;
  readonly sunDir: readonly [number, number, number];
  readonly discSize: number;
  readonly brightness: number;
  readonly exposure: number;
  readonly boost: number;
  readonly sunTint: readonly [number, number, number];
  readonly rollRad: number;
}
