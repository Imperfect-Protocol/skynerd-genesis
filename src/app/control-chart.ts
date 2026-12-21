/**
 * THE AI STATE CONTROL CHARTS — four stacked faces in the left side panel:
 * Steering X, Steering Y, Rudder, Throttle. Each face carries the
 * instructor's line, the AI's line, and a translucent 25% band between
 * them. Vertices are the ControlTrace's 10 ms frames drawn every 1 px,
 * newest at the right edge.
 *
 * This module is pure drawing: the geometry is exported so tests can
 * check the vertices without a browser canvas.
 */
import {
  CONTROL_CHANNELS, channelFraction, type ControlTrace,
} from "./control-trace.js";

/** The area between the two hands is filled at 25% opacity. */
export const BAND_ALPHA = 0.25;
/** Horizontal distance between adjacent 10 ms vertices, in CSS pixels. */
export const CHART_SAMPLE_SPACING = 1.0;
/** Fixed vertical height of one control face; faces do not stretch to fill
 *  the panel, leaving room for future plots below. */
export const CHART_FACE_HEIGHT = 64;
/** Gap between faces so the panel background shows between plots. */
export const CHART_FACE_GAP = 4;
export const INSTRUCTOR_COLOR = "#35c8ff";
export const AI_COLOR = "#ff9f45";
export const BAND_COLOR = "#7fc8ff";

export interface ChartPoint {
  readonly x: number;
  readonly y: number;
}

export interface ControlChartFace {
  readonly label: string;
  readonly instructor: readonly ChartPoint[];
  readonly ai: readonly ChartPoint[];
  /** Instructor path forward, AI path backward: one closed polygon. */
  readonly band: readonly ChartPoint[];
}

/**
 * Map the trace's 10 ms frames into one chart face. Every frame is a
 * vertex — no decimation, no decision-tick resampling.
 */
export function controlChartContentWidth(trace: ControlTrace,
                                         viewportWidth: number): number {
  return Math.max(viewportWidth,
    Math.max(0, trace.frames.length - 1) * CHART_SAMPLE_SPACING + 1.0);
}

export function controlChartFace(
  trace: ControlTrace, channel: number, width: number, height: number,
  label: string, startIndex: number = 0,
  endIndex: number = trace.frames.length - 1,
): ControlChartFace {
  const frames = trace.frames;
  const start = Math.max(0, Math.min(frames.length - 1, startIndex));
  const end = Math.max(start - 1, Math.min(frames.length - 1, endIndex));
  const points = (hand: "instructor" | "ai"): ChartPoint[] => {
    const out: ChartPoint[] = [];
    for (let index = start; index <= end; index++) {
      const frame = frames[index]!;
      out.push({
        x: (index - start) * CHART_SAMPLE_SPACING,
        y: (1.0 - channelFraction(channel, frame[hand][channel] ?? 0.0))
          * height,
      });
    }
    return out;
  };
  const instructor = points("instructor");
  const ai = points("ai");
  return {
    label, instructor, ai,
    band: [...instructor, ...ai.slice().reverse()],
  };
}

export function allControlChartFaces(
  trace: ControlTrace, width: number, faceHeight: number,
  startIndex: number = 0, endIndex: number = trace.frames.length - 1,
): readonly ControlChartFace[] {
  return CONTROL_CHANNELS.map((entry) =>
    controlChartFace(trace, entry.channel, width, faceHeight, entry.label,
      startIndex, endIndex));
}

function strokeFace(ctx: CanvasRenderingContext2D, face: ControlChartFace,
                    x: number, y: number): void {
  const points = (list: readonly ChartPoint[]): void => {
    list.forEach((point, index) => {
      if (index === 0) {
        ctx.moveTo(x + point.x, y + point.y);
      } else {
        ctx.lineTo(x + point.x, y + point.y);
      }
    });
  };
  ctx.beginPath();
  points(face.band);
  ctx.closePath();
  ctx.fillStyle = `rgba(127, 200, 255, ${BAND_ALPHA})`;
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = INSTRUCTOR_COLOR;
  ctx.beginPath();
  points(face.instructor);
  ctx.stroke();
  // Draw the AI line last so it sits on top of the instructor line and
  // is visibly present even when the two controls coincide.
  ctx.strokeStyle = AI_COLOR;
  ctx.beginPath();
  points(face.ai);
  ctx.stroke();
}

/** Paint all four faces into the left side panel's control canvas. */
export function drawControlCharts(canvas: HTMLCanvasElement,
                                  trace: ControlTrace): void {
  const scroller = canvas.parentElement;
  const viewportWidth = scroller?.clientWidth ?? canvas.clientWidth;
  if (viewportWidth <= 0) {
    return;
  }
  const faceHeight = CHART_FACE_HEIGHT;
  const gap = CHART_FACE_GAP;
  const cssHeight = faceHeight * CONTROL_CHANNELS.length
    + gap * (CONTROL_CHANNELS.length - 1);
  canvas.style.height = `${cssHeight}px`;
  const contentWidth = Math.max(1, Math.floor(viewportWidth));
  canvas.style.width = `${contentWidth}px`;
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.max(1, Math.round(contentWidth * dpr));
  const pixelHeight = Math.max(1, Math.round(cssHeight * dpr));
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  if (ctx === null) {
    return;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, contentWidth, cssHeight);
  const capacity = Math.max(1,
    Math.floor(contentWidth / CHART_SAMPLE_SPACING));
  const startIndex = Math.max(0, trace.frames.length - capacity);
  const endIndex = trace.frames.length - 1;
  const faces = allControlChartFaces(trace, contentWidth, faceHeight,
    startIndex, endIndex);
  ctx.font = "10px monospace";
  ctx.textBaseline = "top";
  faces.forEach((face, index) => {
    const y = index * (faceHeight + gap);
    ctx.fillStyle = index % 2 === 0 ? "#02060a" : "#04090f";
    ctx.fillRect(0, y, contentWidth, faceHeight);
    ctx.strokeStyle = "rgba(53, 200, 255, 0.12)";
    ctx.beginPath();
    ctx.moveTo(0, y + faceHeight / 2);
    ctx.lineTo(contentWidth, y + faceHeight / 2);
    ctx.stroke();
    strokeFace(ctx, face, 0, y);
    ctx.fillStyle = INSTRUCTOR_COLOR;
    ctx.fillText(face.label, 6, y + 3);
    if (index === 0) {
      ctx.fillStyle = INSTRUCTOR_COLOR;
      ctx.fillText("instructor", Math.max(6.0, contentWidth - 104), y + 3);
      ctx.fillStyle = AI_COLOR;
      ctx.fillText("AI", Math.max(6.0, contentWidth - 36), y + 3);
    }
  });
}
