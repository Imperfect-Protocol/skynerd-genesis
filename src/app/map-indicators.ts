/**
 * Top-view map overlays: the airport footprint and edge diamonds pointing
 * toward off-screen targets. Pure geometry helpers live here so they can be
 * unit-tested without a DOM; the drawing helpers take a 2D context and the
 * map's own FLU top-down projection (sx(y), sy(x)).
 */
import { AIRFIELD, RUNWAY, TAXIWAYS, APRONS } from "../core/world.js";

export interface MapPoint {
  readonly x: number;
  readonly y: number;
}

export interface MapRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** Keep edge diamonds fully inside the map canvas. */
export const MAP_INDICATOR_INSET = 14.0;
export const AIRPORT_INDICATOR_COLOR = "#ffb84a";
export const AIRCRAFT_INDICATOR_COLOR = "#35d0ff";
export const AIRPORT_INDICATOR_LABEL = "AP";
export const AIRCRAFT_INDICATOR_LABEL = "AC";

/** Whether a map-space point lies inside a rectangle (inclusive edges). */
export function mapPointInRect(point: MapPoint, rect: MapRect): boolean {
  return point.x >= rect.x && point.x <= rect.x + rect.width
    && point.y >= rect.y && point.y <= rect.y + rect.height;
}

/**
 * Intersect the ray from `center` through `target` with the inset rectangle
 * of `viewport`. Returns null when the target is already inside the viewport
 * or the direction is degenerate (zero vector / non-finite).
 */
export function edgeIndicatorPoint(
  center: MapPoint,
  target: MapPoint,
  viewport: MapRect,
  inset: number = MAP_INDICATOR_INSET,
): MapPoint | null {
  if (mapPointInRect(target, viewport)) {
    return null;
  }
  const dx = target.x - center.x;
  const dy = target.y - center.y;
  if (!Number.isFinite(dx) || !Number.isFinite(dy)
      || Math.hypot(dx, dy) <= 1e-9) {
    return null;
  }
  const maxPad = Math.max(0.0,
    Math.min(viewport.width / 2.0 - 0.5, viewport.height / 2.0 - 0.5));
  const pad = Math.max(0.0, Math.min(inset, maxPad));
  const left = viewport.x + pad;
  const right = viewport.x + viewport.width - pad;
  const top = viewport.y + pad;
  const bottom = viewport.y + viewport.height - pad;
  let t = Number.POSITIVE_INFINITY;
  if (dx > 1e-12) {
    t = Math.min(t, (right - center.x) / dx);
  } else if (dx < -1e-12) {
    t = Math.min(t, (left - center.x) / dx);
  }
  if (dy > 1e-12) {
    t = Math.min(t, (bottom - center.y) / dy);
  } else if (dy < -1e-12) {
    t = Math.min(t, (top - center.y) / dy);
  }
  if (!Number.isFinite(t) || t <= 0.0) {
    return null;
  }
  return { x: center.x + dx * t, y: center.y + dy * t };
}

/** Whether an axis-aligned ellipse touches/intersects a world-space rect. */
export function ellipseIntersectsRect(
  center: MapPoint,
  rx: number,
  ry: number,
  rect: MapRect,
): boolean {
  if (!(rx > 0.0) || !(ry > 0.0)) {
    return false;
  }
  const closestX = Math.max(rect.x, Math.min(center.x, rect.x + rect.width));
  const closestY = Math.max(rect.y, Math.min(center.y, rect.y + rect.height));
  const nx = (closestX - center.x) / rx;
  const ny = (closestY - center.y) / ry;
  return nx * nx + ny * ny <= 1.0;
}

/** Whether the airfield ellipse intersects the visible world-space rect. */
export function airportVisibleInRect(rect: MapRect): boolean {
  return ellipseIntersectsRect(
    { x: AIRFIELD.cx, y: 0.0 }, AIRFIELD.rx, AIRFIELD.ry, rect);
}

function strokeWorldRect(
  ctx: CanvasRenderingContext2D,
  sx: (y: number) => number,
  sy: (x: number) => number,
  x0: number, x1: number, y0: number, y1: number,
): void {
  const left = sx(y1);
  const right = sx(y0);
  const top = sy(x1);
  const bottom = sy(x0);
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
}

/**
 * Draw the airport footprint on the top-view map: airfield ellipse reference,
 * aprons/taxiways, runway strip, centreline dashes and threshold hints.
 * Uses the caller's map projection so it follows pan/zoom and works over
 * any terrain/grid/hypsometric background layer.
 */
export function drawAirportOnMap(
  ctx: CanvasRenderingContext2D,
  sx: (y: number) => number,
  sy: (x: number) => number,
  scale: number,
): void {
  const airportX = sx(0.0);
  const airportY = sy(AIRFIELD.cx);
  const radiusX = AIRFIELD.ry * scale;
  const radiusY = AIRFIELD.rx * scale;
  ctx.save();
  ctx.lineJoin = "round";

  // Airfield reference ellipse.
  ctx.strokeStyle = "rgba(53, 208, 255, 0.30)";
  ctx.lineWidth = 1.25;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.ellipse(airportX, airportY, Math.max(1.0, radiusX),
    Math.max(1.0, radiusY), 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Aprons and taxiways: faint paved footprints under the runway.
  ctx.fillStyle = "rgba(18, 28, 38, 0.72)";
  ctx.strokeStyle = "rgba(126, 150, 168, 0.55)";
  ctx.lineWidth = 1.0;
  for (const apron of APRONS) {
    strokeWorldRect(ctx, sx, sy, apron.x0, apron.x1, apron.y0, apron.y1);
    ctx.fill();
    ctx.stroke();
  }
  for (const taxiway of TAXIWAYS) {
    strokeWorldRect(ctx, sx, sy, taxiway.x0, taxiway.x1,
      taxiway.y0, taxiway.y1);
    ctx.fill();
    ctx.stroke();
  }

  // Runway strip.
  const left = sx(RUNWAY.half);
  const right = sx(-RUNWAY.half);
  const top = sy(RUNWAY.far);
  const bottom = sy(RUNWAY.near);
  ctx.fillStyle = "rgba(10, 16, 24, 0.92)";
  ctx.strokeStyle = "#c9e4f2";
  ctx.lineWidth = Math.max(1.25, Math.min(2.5, scale * 0.9));
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.fill();
  ctx.stroke();

  // Centreline dashes along the runway axis.
  const centreX = sx(0.0);
  const runwayWidth = Math.max(1.5, right - left);
  ctx.strokeStyle = "rgba(201, 228, 242, 0.85)";
  ctx.lineWidth = Math.max(1.0, Math.min(2.0, runwayWidth * 0.18));
  ctx.setLineDash([Math.max(3.0, RUNWAY.dash * scale),
    Math.max(2.0, RUNWAY.dashGap * scale)]);
  ctx.beginPath();
  ctx.moveTo(centreX, sy(RUNWAY.near + RUNWAY.dashFrom));
  ctx.lineTo(centreX, sy(RUNWAY.far - RUNWAY.dashFrom));
  ctx.stroke();
  ctx.setLineDash([]);

  // Threshold bars at both ends (short across-runway hints).
  ctx.strokeStyle = "#e4f6ff";
  ctx.lineWidth = Math.max(1.25, Math.min(2.5, runwayWidth * 0.22));
  const barHalf = Math.max(1.5, (right - left) * 0.32);
  for (const x of [RUNWAY.near + RUNWAY.threshold,
                   RUNWAY.far - RUNWAY.threshold]) {
    ctx.beginPath();
    ctx.moveTo(centreX - barHalf, sy(x));
    ctx.lineTo(centreX + barHalf, sy(x));
    ctx.stroke();
  }

  // Small airport label near the runway midpoint.
  if (radiusX > 12.0 || radiusY > 12.0) {
    ctx.fillStyle = "rgba(201, 228, 242, 0.78)";
    ctx.font = "bold 9px Rajdhani, 'SF Mono', monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("AIRFIELD", right + 6, (top + bottom) / 2);
  }
  ctx.restore();
}

/** Draw one diamond edge indicator with its label. */
export function drawEdgeDiamond(
  ctx: CanvasRenderingContext2D,
  point: MapPoint,
  color: string,
  label: string,
): void {
  const r = 8.0;
  ctx.save();
  ctx.translate(point.x, point.y);
  ctx.beginPath();
  ctx.moveTo(0.0, -r);
  ctx.lineTo(r, 0.0);
  ctx.lineTo(0.0, r);
  ctx.lineTo(-r, 0.0);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = "#04070c";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = "#04070c";
  ctx.font = "bold 7px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, 0.0, 0.5);
  ctx.restore();
}

export interface MapIndicatorOptions {
  readonly width: number;
  readonly height: number;
  readonly sx: (y: number) => number;
  readonly sy: (x: number) => number;
  readonly scale: number;
  readonly cameraX: number;
  readonly cameraY: number;
  readonly aircraft: MapPoint | null;
}

/**
 * Draw off-screen edge diamonds for the airport and the selected aircraft.
 * Both are computed independently; neither is drawn when its target is in
 * the viewport.
 */
export function drawMapIndicators(
  ctx: CanvasRenderingContext2D,
  options: MapIndicatorOptions,
): void {
  const viewport: MapRect = {
    x: 0.0, y: 0.0, width: options.width, height: options.height,
  };
  const center: MapPoint = {
    x: options.width / 2.0, y: options.height / 2.0,
  };
  const viewWorld: MapRect = {
    x: options.cameraX - (options.height / 2.0) / options.scale,
    y: options.cameraY - (options.width / 2.0) / options.scale,
    width: options.height / options.scale,
    height: options.width / options.scale,
  };
  if (!airportVisibleInRect(viewWorld)) {
    const airportScreen = {
      x: options.sx(0.0), y: options.sy(AIRFIELD.cx),
    };
    const point = edgeIndicatorPoint(center, airportScreen, viewport);
    if (point !== null) {
      drawEdgeDiamond(ctx, point, AIRPORT_INDICATOR_COLOR,
        AIRPORT_INDICATOR_LABEL);
    }
  }
  if (options.aircraft !== null) {
    const aircraftScreen = {
      x: options.sx(options.aircraft.y),
      y: options.sy(options.aircraft.x),
    };
    const point = edgeIndicatorPoint(center, aircraftScreen, viewport);
    if (point !== null) {
      drawEdgeDiamond(ctx, point, AIRCRAFT_INDICATOR_COLOR,
        AIRCRAFT_INDICATOR_LABEL);
    }
  }
}
