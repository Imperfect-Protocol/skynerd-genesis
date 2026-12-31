/**
 * Pure in-flight readiness state for the dimmed loading overlay.
 *
 * The overlay is shown when the in-flight screen is entered and hidden only
 * once the GPU world (+ side panes when the projection uses them) and the
 * first in-flight frame/layout are ready. GPU creation failure/null falls
 * back to the CPU path after the first frame; a safety timeout guarantees
 * the overlay can never hang.
 */
export const FLIGHT_LOADING_TIMEOUT_MS = 8000;
/** Keep the overlay painted long enough to be perceived even when the
 *  world was already prepared behind the splash or a previous flight. */
export const FLIGHT_LOADING_MIN_VISIBLE_MS = 450;
/** Scenario/time switches: wait a full second before revealing the
 *  overlay, so quick switches skip it entirely. */
export const FLIGHT_LOADING_SHOW_DELAY_MS = 1000;

export const FLIGHT_LOADING_PREPARING_TITLE = "Preparing flight school…";
export const FLIGHT_LOADING_RENDERING_TITLE = "Rendering the world…";
export const FLIGHT_LOADING_SUBTITLE =
  "Preparing terrain, textures and lighting";

export type FlightLoadingStage =
  | "preparing" | "gpu" | "sides" | "frame" | "ready" | "cpu" | "timeout";

export type FlightLoadingFallback = "none" | "cpu" | "timeout";

export interface FlightReadinessInput {
  /** True when the GPU renderer creation was attempted. */
  readonly gpuAttempted: boolean;
  readonly gpuReady: boolean;
  readonly gpuUnavailable: boolean;
  readonly sidesAttempted: boolean;
  readonly sidesReady: boolean;
  readonly sidesUnavailable: boolean;
  readonly needsSides: boolean;
  readonly firstFrame: boolean;
  readonly elapsedMs: number;
  readonly timeoutMs?: number;
}

export interface FlightReadinessStatus {
  readonly ready: boolean;
  readonly timedOut: boolean;
  readonly fallback: FlightLoadingFallback;
  readonly stage: FlightLoadingStage;
  /** Determinate progress 0..1 for the overlay bar. */
  readonly progress: number;
  readonly indeterminate: boolean;
  readonly title: string;
  readonly subtitle: string;
}

function status(
  stage: FlightLoadingStage,
  progress: number,
  ready: boolean,
  fallback: FlightLoadingFallback = "none",
  timedOut: boolean = false,
  indeterminate: boolean = false,
): FlightReadinessStatus {
  return {
    ready, timedOut, fallback, stage, progress, indeterminate,
    title: stage === "preparing"
      ? FLIGHT_LOADING_PREPARING_TITLE : FLIGHT_LOADING_RENDERING_TITLE,
    subtitle: FLIGHT_LOADING_SUBTITLE,
  };
}

export function flightReadiness(input: FlightReadinessInput):
    FlightReadinessStatus {
  const timeoutMs = input.timeoutMs ?? FLIGHT_LOADING_TIMEOUT_MS;
  const elapsed = Number.isFinite(input.elapsedMs)
    ? Math.max(0, input.elapsedMs) : 0;
  if (elapsed >= timeoutMs) {
    return status("timeout", 1.0, true, "timeout", true);
  }
  const gpuUnavailable = !input.gpuAttempted || input.gpuUnavailable;
  if (gpuUnavailable) {
    if (!input.firstFrame) {
      return status("frame", 0.65, false, "cpu");
    }
    return status("cpu", 1.0, true, "cpu");
  }
  if (!input.gpuReady) {
    return status("gpu", 0.25, false, "none", false, true);
  }
  if (input.needsSides) {
    if (input.sidesUnavailable) {
      if (!input.firstFrame) {
        return status("frame", 0.75, false, "cpu");
      }
      return status("cpu", 1.0, true, "cpu");
    }
    if (!input.sidesReady) {
      return status("sides", 0.55, false, "none");
    }
  }
  if (!input.firstFrame) {
    return status("frame", 0.85, false, "none");
  }
  return status("ready", 1.0, true, "none");
}
