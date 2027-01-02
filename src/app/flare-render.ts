/**
 * Flare Renderer Worker CPU geometry → GPU component list.
 * CPU computes positions, sizes, strengths and terrain-occlusion visibility;
 * the GPU renders each component (disc / hollow disc / ring / streak) from
 * half-float component records.
 */
import {
  FLARE_VERTICAL_SQUASH,
  type FlareVec3, type LensFlareGeometry,
} from "./lens-flare.js";
import type { FlareComponent } from "./flare-components.js";

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function lift(tint: FlareVec3, amount: number): FlareVec3 {
  return [
    tint[0] + (1 - tint[0]) * amount,
    tint[1] + (1 - tint[1]) * amount,
    tint[2] + (1 - tint[2]) * amount,
  ];
}

function mix3(a: FlareVec3, b: FlareVec3, t: number): FlareVec3 {
  return [
    a[0] * (1 - t) + b[0] * t,
    a[1] * (1 - t) + b[1] * t,
    a[2] * (1 - t) + b[2] * t,
  ];
}

function discComponent(cx: number, cy: number, rx: number, ry: number,
                       color: FlareVec3, alpha: number,
                       kind: 0 | 1): FlareComponent {
  return {
    centerX: cx, centerY: cy, radiusX: rx, radiusY: ry,
    colorR: color[0], colorG: color[1], colorB: color[2],
    colorA: clamp01(alpha), kind, rotation: 0, param1: 0, param2: 0,
  };
}

function streakComponent(startX: number, startY: number,
                         endX: number, endY: number,
                         thickness: number, color: FlareVec3,
                         alpha: number): FlareComponent {
  const dx = endX - startX;
  const dy = endY - startY;
  const length = Math.hypot(dx, dy);
  return {
    centerX: (startX + endX) * 0.5,
    centerY: (startY + endY) * 0.5,
    radiusX: Math.max(0.01, length * 0.5),
    radiusY: Math.max(0.01, thickness * 0.5),
    colorR: color[0], colorG: color[1], colorB: color[2],
    colorA: clamp01(alpha), kind: 3,
    rotation: Math.atan2(dy, dx), param1: 0, param2: 0,
  };
}

export function buildFlareComponents(
  geometry: LensFlareGeometry,
  tint: FlareVec3,
  strength: number,
): FlareComponent[] {
  const out: FlareComponent[] = [];
  const alpha = (v: number): number => clamp01(v);
  for (const streak of geometry.smallStreaks) {
    const glowWidth = Math.max(streak.thickness * 2,
      streak.glowRadius * 2);
    out.push(streakComponent(streak.start.x, streak.start.y,
      streak.end.x, streak.end.y, glowWidth, streak.colour,
      alpha(strength * 0.010)));
    out.push(streakComponent(streak.start.x, streak.start.y,
      streak.end.x, streak.end.y,
      Math.max(streak.thickness * 1.5, streak.glowRadius),
      streak.colour, alpha(strength * 0.020)));
    out.push(streakComponent(streak.start.x, streak.start.y,
      streak.end.x, streak.end.y, streak.thickness, streak.colour,
      alpha(strength * 0.050)));
  }
  if (geometry.mode === "panavision") {
    out.push(streakComponent(
      geometry.horizontal.start.x, geometry.horizontal.start.y,
      geometry.horizontal.end.x, geometry.horizontal.end.y,
      geometry.horizontal.thickness, lift(tint, 0.30),
      alpha(strength * 0.55)));
    out.push(streakComponent(
      geometry.vertical.start.x, geometry.vertical.start.y,
      geometry.vertical.end.x, geometry.vertical.end.y,
      geometry.vertical.thickness, lift(tint, 0.50),
      alpha(strength * 0.18)));
    out.push(discComponent(geometry.sun.x, geometry.sun.y,
      geometry.haloRadius, geometry.haloRadius, tint, alpha(strength * 0.22),
      0));
    return out;
  }
  out.push(discComponent(geometry.sun.x, geometry.sun.y,
    geometry.coreRadius, geometry.coreRadius, [1, 1, 1],
    alpha(strength * 0.50), 0));
  out.push(streakComponent(
    geometry.horizontal.start.x, geometry.horizontal.start.y,
    geometry.horizontal.end.x, geometry.horizontal.end.y,
    geometry.horizontal.thickness, lift(tint, 0.25),
    alpha(strength * 0.50)));
  out.push(streakComponent(
    geometry.vertical.start.x, geometry.vertical.start.y,
    geometry.vertical.end.x, geometry.vertical.end.y,
    geometry.vertical.thickness, lift(tint, 0.25),
    alpha(strength * 0.30)));
  const halfBand = Math.max(1, geometry.ringThickness * 1.5);
  const inner = Math.max(0, geometry.ringRadius - halfBand);
  const outer = geometry.ringRadius + halfBand;
  if (outer > 0) {
    out.push({
      centerX: geometry.sun.x, centerY: geometry.sun.y,
      radiusX: outer, radiusY: outer * FLARE_VERTICAL_SQUASH,
      colorR: lift(tint, 0.30)[0],
      colorG: lift(tint, 0.30)[1],
      colorB: lift(tint, 0.30)[2],
      colorA: alpha(strength * 0.10), kind: 2, rotation: 0,
      param1: inner / outer, param2: 0,
    });
  }
  const ghostCols: readonly FlareVec3[] = [
    lift(tint, 0.10),
    mix3(tint, [120 / 255, 190 / 255, 255 / 255], 0.45),
    mix3(tint, [200 / 255, 140 / 255, 255 / 255], 0.45),
  ];
  for (const ghost of geometry.ghosts) {
    const col = ghostCols[(ghost.index + (ghost.side === 1 ? 0 : 1)) % 3]!;
    out.push(discComponent(ghost.x, ghost.y, ghost.radius,
      ghost.radius * FLARE_VERTICAL_SQUASH, col,
      alpha(strength * (ghost.hollow ? 0.12 : 0.10)),
      ghost.hollow ? 1 : 0));
  }
  return out;
}
