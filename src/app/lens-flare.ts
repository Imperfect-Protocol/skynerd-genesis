/** Pure 2D screen-space lens-flare geometry.
 *
 * Every streak, halo, ring and ghost is laid out in canvas pixels along
 * the fixed screen axes (+X right, +Y down). Nothing here takes a camera
 * orientation, roll, pitch or world-up vector, so a flare can never
 * rotate with the aircraft: it only follows the projected sun position.
 */
import type { LensFlare } from "./render-state.js";

export interface FlarePoint {
  readonly x: number;
  readonly y: number;
}

export interface FlareStreak {
  readonly start: FlarePoint;
  readonly end: FlarePoint;
  readonly thickness: number;
}

export interface FlareGhost {
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly index: number;
  readonly side: -1 | 1;
}

export interface LensFlareGeometry {
  readonly mode: Exclude<LensFlare, "none">;
  readonly sun: FlarePoint;
  readonly center: FlarePoint;
  readonly horizontal: FlareStreak;
  readonly vertical: FlareStreak;
  readonly haloRadius: number;
  readonly coreRadius: number;
  readonly ringRadius: number;
  readonly ghosts: readonly FlareGhost[];
}

/** A screen-axis-aligned streak through the sun. Horizontal streaks share
 *  one screen y; vertical streaks share one screen x. */
export function screenStreak(
  sun: FlarePoint,
  length: number,
  thickness: number,
  axis: "horizontal" | "vertical",
): FlareStreak {
  if (axis === "horizontal") {
    return {
      start: { x: sun.x - length, y: sun.y },
      end: { x: sun.x + length, y: sun.y },
      thickness,
    };
  }
  return {
    start: { x: sun.x, y: sun.y - length },
    end: { x: sun.x, y: sun.y + length },
    thickness,
  };
}

/** The MichaelNerd ghost chain: discs marching along the screen-space
 *  line through the sun and the frame centre. The offsets use only the
 *  screen centre and the sun's screen position. */
export function screenGhosts(
  sun: FlarePoint,
  center: FlarePoint,
  height: number,
): readonly FlareGhost[] {
  const dx = center.x - sun.x;
  const dy = center.y - sun.y;
  const ghosts: FlareGhost[] = [];
  for (let index = 1; index <= 5; index++) {
    for (const side of [-1, 1] as const) {
      const offset = side * 0.18 * index;
      ghosts.push({
        x: sun.x + dx * (1 + offset),
        y: sun.y + dy * (1 + offset),
        radius: Math.max(4.0,
          height * 0.030 * (0.85 + 0.2 * ((index * 3) % 4))),
        index,
        side,
      });
    }
  }
  return ghosts;
}

/** Full 2D flare layout for one pane at its own projected sun position. */
export function lensFlareGeometry(
  mode: LensFlare,
  sunX: number,
  sunY: number,
  width: number,
  height: number,
  strength: number,
): LensFlareGeometry | null {
  if (mode === "none") {
    return null;
  }
  const sun = { x: sunX, y: sunY };
  const center = { x: width * 0.5, y: height * 0.5 };
  if (mode === "panavision") {
    const length = width * 0.9 * strength;
    const thickness = Math.max(1.5, height * 0.006);
    return {
      mode,
      sun,
      center,
      horizontal: screenStreak(sun, length, thickness, "horizontal"),
      vertical: screenStreak(sun, height * 0.22 * strength,
        Math.max(1.0, height * 0.003), "vertical"),
      haloRadius: Math.max(12.0, height * 0.10 * strength),
      coreRadius: 0,
      ringRadius: 0,
      ghosts: [],
    };
  }
  const thickness = Math.max(2.0, height * 0.008);
  return {
    mode,
    sun,
    center,
    horizontal: screenStreak(sun, width * 0.55 * strength,
      thickness, "horizontal"),
    vertical: screenStreak(sun, height * 0.4 * strength,
      thickness, "vertical"),
    haloRadius: 0,
    coreRadius: Math.max(6.0, height * 0.05 * strength),
    ringRadius: Math.max(30.0, height * 0.28 * strength),
    ghosts: screenGhosts(sun, center, height),
  };
}
