/**
 * THE AI STATE CONTROL CHARTS — four stacked faces above the log table:
 * Steering X, Steering Y, Rudder, Throttle. Each face carries the
 * instructor's line, the AI's line, and a translucent 25% band between
 * them. Vertices are the ControlTrace's 20 ms frames, newest at the
 * right edge.
 *
 * This module is pure drawing: the geometry is exported so tests can
 * check the vertices without a browser canvas.
 */
import {
  CONTROL_CHANNELS, channelFraction, type ControlTrace,
} from "./control-trace.js";

/** The area between the two hands is filled at 25% opacity. */
export const BAND_ALPHA = 0.25;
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
 * Map the trace's 20 ms frames into one chart face. Every frame is a
 * vertex — no decimation, no decision-tick resampling.
 */
export function controlChartFace(
  trace: ControlTrace, channel: number, width: number, height: number,
  label: string,
): ControlChartFace {
  const frames = trace.frames;
  const points = (hand: "instructor" | "ai"): ChartPoint[] =>
    frames.map((frame, index) => ({
      x: frames.length <= 1 ? 0.0
        : (index / (frames.length - 1)) * width,
      y: (1.0 - channelFraction(channel, frame[hand][channel] ?? 0.0))
        * height,
    }));
  const instructor = points("instructor");
  const ai = points("ai");
  return {
    label, instructor, ai,
    band: [...instructor, ...ai.slice().reverse()],
  };
}

export function allControlChartFaces(
  trace: ControlTrace, width: number, faceHeight: number,
): readonly ControlChartFace[] {
  return CONTROL_CHANNELS.map((entry) =>
    controlChartFace(trace, entry.channel, width, faceHeight, entry.label));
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
  ctx.strokeStyle = AI_COLOR;
  ctx.beginPath();
  points(face.ai);
  ctx.stroke();
  ctx.strokeStyle = INSTRUCTOR_COLOR;
  ctx.beginPath();
  points(face.instructor);
  ctx.stroke();
}

/** Paint all four faces into the AI State tab's control canvas. */
export function drawControlCharts(canvas: HTMLCanvasElement,
                                  trace: ControlTrace): void {
  const cssWidth = canvas.clientWidth;
  const cssHeight = canvas.clientHeight;
  if (cssWidth <= 0 || cssHeight <= 0) {
    return;
  }
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.max(1, Math.round(cssWidth * dpr));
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
  ctx.clearRect(0, 0, cssWidth, cssHeight);
  const faceHeight = cssHeight / CONTROL_CHANNELS.length;
  const faces = allControlChartFaces(trace, cssWidth, faceHeight);
  ctx.font = "10px monospace";
  ctx.textBaseline = "top";
  faces.forEach((face, index) => {
    const y = index * faceHeight;
    ctx.fillStyle = index % 2 === 0 ? "#071320" : "#0a1725";
    ctx.fillRect(0, y, cssWidth, faceHeight);
    ctx.strokeStyle = "rgba(53, 200, 255, 0.12)";
    ctx.beginPath();
    ctx.moveTo(0, y + faceHeight / 2);
    ctx.lineTo(cssWidth, y + faceHeight / 2);
    ctx.stroke();
    strokeFace(ctx, face, 0, y);
    ctx.fillStyle = INSTRUCTOR_COLOR;
    ctx.fillText(face.label, 6, y + 3);
    if (index === 0) {
      ctx.fillStyle = INSTRUCTOR_COLOR;
      ctx.fillText("instructor", cssWidth - 104, y + 3);
      ctx.fillStyle = AI_COLOR;
      ctx.fillText("AI", cssWidth - 36, y + 3);
    }
  });
}
