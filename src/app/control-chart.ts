/**
 * THE AI STATE CONTROL CHARTS — four stacked faces in the left side panel:
 * Steering X, Steering Y, Rudder, Throttle, followed by a SURFACE AoA
 * section with paired faces: left wing + left aileron (wing darker),
 * right wing + right aileron (wing darker), stabilizer + elevator, and
 * vertical stabilizer. Control faces carry the PIC's line (blue), the
 * learning Student's line (orange, omitted for Student None), and a
 * translucent 25% band between them. Vertices are the ControlTrace's
 * 10 ms frames drawn every 1 px, newest at the right edge.
 *
 * This module is pure drawing: the geometry is exported so tests can
 * check the vertices without a browser canvas.
 */
import {
  CONTROL_CHANNELS, channelFraction, type ControlTrace,
} from "./control-trace.js";
import type { FrameTimingSample } from "./frame-timing.js";

import { UNIFIED_TENSOR_IDS } from "./unified-tensor-view.js";
import { TENSOR_SERIES_LABELS } from "./shared-control-trace.js";

/** The area between the two hands is filled at 25% opacity. */
export const BAND_ALPHA = 0.25;
/** Horizontal distance between adjacent 10 ms vertices, in CSS pixels. */
export const CHART_SAMPLE_SPACING = 1.0;
/** Fixed vertical height of one control face; faces do not stretch to fill
 *  the panel, leaving room for future plots below. */
export const CHART_FACE_HEIGHT = 64;
/** Gap between faces so the panel background shows between plots. */
export const CHART_FACE_GAP = 4;
export const TENSOR_FACE_HEIGHT = 36;
export const AOA_FACE_HEIGHT = 44;
export const CHART_GROUP_HEADER_HEIGHT = 20;
export const CHART_GROUP_GAP = 10;
export const CHART_SECTION_GAP = 10;
export const PERFORMANCE_SECTION_HEADER = "Performance";
export const FRAME_RENDER_TIME_LABEL = "Frame Render Time";
export const FRAME_RENDER_FACE_HEIGHT = 44;
/** Fixed vertical range for the Performance plot, milliseconds. */
export const FRAME_RENDER_CHART_MAX_MS = 20;
export const FRAME_RENDER_COLOR = "#57d9a3";
export const FRAME_SLEEP_COLOR = "#3c4a54";
export const ERRORS_LABEL = "Errors";
export const ERRORS_COLOR = "#ff5a4a";
export const ERRORS_FACE_HEIGHT = 36;
export const PHYSICS_RENDER_TIME_LABEL = "Physics Render Time";
export const WATER_RENDER_TIME_LABEL = "Water Render Time";
export const LSYSTEMS_RENDER_TIME_LABEL = "L-systems Render Time";
export const LENS_RENDER_TIME_LABEL = "Lens Render Time";
export const WORKER_PUMP_FACE_HEIGHT = 36;
export const PHYSICS_PUMP_COLOR = "#3c82ff";
export const WATER_PUMP_COLOR = "#ffb84a";
export const LSYSTEMS_PUMP_COLOR = "#b48cff";
export const LENS_PUMP_COLOR = "#ff6fb5";

export interface WorkerPumpChartFace {
  readonly points: readonly ChartPoint[];
  readonly maxMs: number;
  readonly latestMs: number;
}

export interface FrameTimingChartFace {
  readonly render: readonly ChartPoint[];
  readonly sleep: readonly ChartPoint[];
  readonly maxMs: number;
  readonly latestRenderMs: number;
  readonly latestSleepMs: number;
}

export interface FrameTimingErrorChartFace {
  readonly points: readonly ChartPoint[];
  readonly maxCount: number;
  readonly latestCount: number;
}

/** Map physics error counts onto the Errors face; zero is a flat line at
 *  the bottom and the scale is 0..max count with a floor of 1. */
export function errorChartFace(
  samples: readonly FrameTimingSample[],
  height: number,
  startIndex: number = 0,
  endIndex: number = samples.length - 1,
): FrameTimingErrorChartFace {
  const start = samples.length === 0 ? 0
    : Math.max(0, Math.min(samples.length - 1, startIndex));
  const end = samples.length === 0 ? -1
    : Math.max(start - 1, Math.min(samples.length - 1, endIndex));
  let maxCount = 1;
  for (const sample of samples) {
    maxCount = Math.max(maxCount, sample.errorCount);
  }
  const points: ChartPoint[] = [];
  for (let index = start; index <= end; index++) {
    const sample = samples[index]!;
    points.push({
      x: (index - start) * CHART_SAMPLE_SPACING,
      y: height * (1 - Math.min(1, sample.errorCount / maxCount)),
    });
  }
  const latest = samples[samples.length - 1];
  return {
    points,
    maxCount,
    latestCount: latest?.errorCount ?? 0,
  };
}

export const PLOT_SECTION_PERFORMANCE = "performance";
export const PLOT_SECTION_CONTROL_TRACE = "control-trace";
export const PLOT_SECTION_SURFACE_AOA = "surface-aoa";
export const PLOT_TENSOR_PREFIX = "tensor:";

export interface PlotSectionOption {
  readonly id: string;
  readonly label: string;
}

export const PLOT_TENSOR_ORDER: readonly string[] = [
  "InertialTensor", "NavigationTensor", "InteroceptiveTensor",
  "ControlsTensor", "TemporalTensor", "ManoeuvreTensor", "SkillsTensor",
  "IntuitionTensor", "ExecutiveTensor",
];

export const PLOT_SECTION_OPTIONS: readonly PlotSectionOption[] = [
  { id: PLOT_SECTION_PERFORMANCE, label: "Performance" },
  { id: PLOT_SECTION_CONTROL_TRACE, label: "Control Trace" },
  { id: PLOT_SECTION_SURFACE_AOA, label: "Surface AoA" },
  ...PLOT_TENSOR_ORDER.map((id) => ({
    id: `${PLOT_TENSOR_PREFIX}${id}`, label: id,
  })),
];

export type PlotVisibility = Readonly<Record<string, boolean | undefined>>;

export function tensorPlotSectionId(id: string): string {
  return `${PLOT_TENSOR_PREFIX}${id}`;
}

export function isPlotSectionVisible(
  visibility: PlotVisibility | null | undefined,
  id: string,
): boolean {
  return visibility === null || visibility === undefined
    || visibility[id] !== false;
}

/** The Select All checkbox state: checked only when every section is
 *  visible; indeterminate when some (but not all) are visible. */
export function plotSelectionState(
  visibility: PlotVisibility | null | undefined,
): { checked: boolean; indeterminate: boolean } {
  let selected = 0;
  for (const section of PLOT_SECTION_OPTIONS) {
    if (isPlotSectionVisible(visibility, section.id)) {
      selected += 1;
    }
  }
  return {
    checked: selected === PLOT_SECTION_OPTIONS.length,
    indeterminate: selected > 0 && selected < PLOT_SECTION_OPTIONS.length,
  };
}

/** Set every plot section visible or hidden in one override. */
export function setAllPlotSections(visible: boolean): PlotVisibility {
  return Object.fromEntries(
    PLOT_SECTION_OPTIONS.map((section) => [section.id, visible]));
}

export interface PlotChartLayout {
  readonly performanceTop: number | null;
  readonly controlTop: number | null;
  readonly aoaTop: number | null;
  readonly tensorTops: readonly { readonly id: string; readonly top: number }[];
  readonly height: number;
}

/** Compute vertical layout for visible plot sections only; hidden sections
 *  reserve no space. */
export function plotChartLayout(
  visibility: PlotVisibility | null | undefined = null,
  tensorIds: readonly string[] = UNIFIED_TENSOR_IDS,
): PlotChartLayout {
  let y = 0;
  let performanceTop: number | null = null;
  let controlTop: number | null = null;
  let aoaTop: number | null = null;
  const tensorTops: Array<{ id: string; top: number }> = [];
  const sectionGap = (): void => {
    if (y > 0) y += CHART_SECTION_GAP;
  };
  if (isPlotSectionVisible(visibility, PLOT_SECTION_PERFORMANCE)) {
    sectionGap();
    performanceTop = y;
    y += CHART_GROUP_HEADER_HEIGHT + FRAME_RENDER_FACE_HEIGHT
      + CHART_FACE_GAP + WORKER_PUMP_FACE_HEIGHT
      + CHART_FACE_GAP + WORKER_PUMP_FACE_HEIGHT
      + CHART_FACE_GAP + WORKER_PUMP_FACE_HEIGHT
      + CHART_FACE_GAP + WORKER_PUMP_FACE_HEIGHT
      + CHART_FACE_GAP + ERRORS_FACE_HEIGHT;
  }
  if (isPlotSectionVisible(visibility, PLOT_SECTION_CONTROL_TRACE)) {
    sectionGap();
    controlTop = y;
    y += CHART_GROUP_HEADER_HEIGHT
      + CHART_FACE_HEIGHT * CONTROL_CHANNELS.length
      + CHART_FACE_GAP * (CONTROL_CHANNELS.length - 1);
  }
  if (isPlotSectionVisible(visibility, PLOT_SECTION_SURFACE_AOA)) {
    sectionGap();
    aoaTop = y;
    y += CHART_GROUP_HEADER_HEIGHT
      + AOA_FACES.length * AOA_FACE_HEIGHT
      + Math.max(0, AOA_FACES.length - 1) * CHART_FACE_GAP;
  }
  let firstTensor = true;
  for (const id of tensorIds) {
    if (!isPlotSectionVisible(visibility, tensorPlotSectionId(id))) {
      continue;
    }
    if (firstTensor) {
      sectionGap();
      firstTensor = false;
    } else {
      y += CHART_GROUP_GAP;
    }
    tensorTops.push({ id, top: y });
    const seriesCount = (TENSOR_SERIES_LABELS[id] ?? []).length;
    y += CHART_GROUP_HEADER_HEIGHT
      + seriesCount * TENSOR_FACE_HEIGHT
      + Math.max(0, seriesCount - 1) * CHART_FACE_GAP;
  }
  return { performanceTop, controlTop, aoaTop, tensorTops, height: y };
}

/** Map rendered-frame timing samples to points in one plot face. Both
 *  lines share the fixed 0..20 ms range. */
export function frameTimingChartFace(
  samples: readonly FrameTimingSample[],
  height: number,
  startIndex: number = 0,
  endIndex: number = samples.length - 1,
): FrameTimingChartFace {
  const start = samples.length === 0 ? 0
    : Math.max(0, Math.min(samples.length - 1, startIndex));
  const end = samples.length === 0 ? -1
    : Math.max(start - 1, Math.min(samples.length - 1, endIndex));
  const maxMs = FRAME_RENDER_CHART_MAX_MS;
  const render: ChartPoint[] = [];
  const sleep: ChartPoint[] = [];
  for (let index = start; index <= end; index++) {
    const sample = samples[index]!;
    const x = (index - start) * CHART_SAMPLE_SPACING;
    render.push({
      x,
      y: height * (1 - Math.min(1, sample.renderMs / maxMs)),
    });
    sleep.push({
      x,
      y: height * (1 - Math.min(1, sample.sleepMs / maxMs)),
    });
  }
  const latest = samples[samples.length - 1];
  return {
    render,
    sleep,
    maxMs,
    latestRenderMs: latest?.renderMs ?? 0,
    latestSleepMs: latest?.sleepMs ?? 0,
  };
}

/** Map one worker's per-pump render time onto a plot face. */
export function workerPumpChartFace(
  samples: readonly FrameTimingSample[],
  height: number,
  kind: "physics" | "water" | "lsystems" | "lens",
  startIndex: number = 0,
  endIndex: number = samples.length - 1,
): WorkerPumpChartFace {
  const start = samples.length === 0 ? 0
    : Math.max(0, Math.min(samples.length - 1, startIndex));
  const end = samples.length === 0 ? -1
    : Math.max(start - 1, Math.min(samples.length - 1, endIndex));
  const maxMs = FRAME_RENDER_CHART_MAX_MS;
  const valueOf = (sample: FrameTimingSample | undefined): number => {
    if (sample === undefined) return 0;
    if (kind === "physics") return sample.physicsPumpMs ?? 0;
    if (kind === "water") return sample.waterPumpMs ?? 0;
    if (kind === "lsystems") return sample.lsystemsPumpMs ?? 0;
    return sample.lensPumpMs ?? 0;
  };
  const points: ChartPoint[] = [];
  for (let index = start; index <= end; index++) {
    const value = valueOf(samples[index]);
    points.push({
      x: (index - start) * CHART_SAMPLE_SPACING,
      y: height * (1 - Math.min(1, value / maxMs)),
    });
  }
  return {
    points,
    maxMs,
    latestMs: valueOf(samples[samples.length - 1]),
  };
}

export const AOA_SECTION_HEADER = "SURFACE AoA (deg)";
export const AOA_COLORS = [
  "#57d9a3", "#3c82ff", "#ffb84a", "#b48cff",
] as const;
export interface AoaChartSeries {
  readonly name: string;
  readonly darker: boolean;
  /** Wing flap: deeper colour and a stronger stroke than its parent wing. */
  readonly flap?: boolean;
}

export interface AoaChartFaceSpec {
  readonly label: string;
  readonly color: string;
  readonly series: readonly AoaChartSeries[];
}

/** Colour multipliers and stroke weights for the SURFACE AoA series. */
export const AOA_WING_COLOR_FACTOR = 0.5;
export const AOA_FLAP_COLOR_FACTOR = 0.35;
export const AOA_WING_LINE_WIDTH = 1.0;
export const AOA_CONTROL_LINE_WIDTH = 1.1;
export const AOA_FLAP_LINE_WIDTH = 1.8;

export const AOA_FACES: readonly AoaChartFaceSpec[] = [
  {
    label: "Left wing / flap / aileron AoA",
    color: AOA_COLORS[0],
    series: [
      { name: "left_wing", darker: true },
      { name: "left_flap", darker: true, flap: true },
      { name: "left_aileron", darker: false },
    ],
  },
  {
    label: "Right wing / flap / aileron AoA",
    color: AOA_COLORS[1],
    series: [
      { name: "right_wing", darker: true },
      { name: "right_flap", darker: true, flap: true },
      { name: "right_aileron", darker: false },
    ],
  },
  {
    label: "Stabilizer / elevator AoA",
    color: AOA_COLORS[2],
    series: [
      { name: "stabilizer", darker: true },
      { name: "elevator", darker: false },
    ],
  },
  {
    label: "Fin / rudder AoA",
    color: AOA_COLORS[3],
    series: [
      { name: "fin", darker: true },
      { name: "rudder", darker: false },
    ],
  },
];
const DEG_PER_RAD = 180.0 / Math.PI;
/** Fixed symmetric AoA chart scale: -20° .. +20°. */
export const AOA_CHART_RANGE_DEG = 20;

/** Shared symmetric degree range for the surface-AoA faces. */
export function aoaChartRangeDeg(_trace: ControlTrace,
                                 _startIndex: number = 0,
                                 _endIndex: number = 0): number {
  return AOA_CHART_RANGE_DEG;
}
export const PIC_COLOR = "#35c8ff";
export const STUDENT_COLOR = "#ff9f45";
/** Deprecated compatibility aliases. */
export const INSTRUCTOR_COLOR = PIC_COLOR;
export const AI_COLOR = STUDENT_COLOR;
export const BAND_COLOR = STUDENT_COLOR;
export const TENSOR_COLORS = [
  "#57d9a3", "#3c82ff", "#ffb84a", "#8ce2ff", "#7aa2f7",
  "#b48cff", "#ff80c5", "#ff6a7a", "#ffd666",
] as const;

/** Darker version of a #rrggbb colour, for the class-value line. */
function darkenColour(hex: string, factor: number = 0.45): string {
  const value = hex.startsWith("#") ? hex.slice(1) : hex;
  if (value.length !== 6) {
    return hex;
  }
  const r = Math.round(parseInt(value.slice(0, 2), 16) * factor);
  const g = Math.round(parseInt(value.slice(2, 4), 16) * factor);
  const b = Math.round(parseInt(value.slice(4, 6), 16) * factor);
  return `rgb(${r},${g},${b})`;
}

export interface ChartPoint {
  readonly x: number;
  readonly y: number;
}

export interface ControlChartFace {
  readonly label: string;
  readonly pic: readonly ChartPoint[];
  /** Null when Student = None (no orange line, no band). */
  readonly student: readonly ChartPoint[] | null;
  /** Compatibility aliases (deprecated): pic / student (or []). */
  readonly instructor: readonly ChartPoint[];
  readonly ai: readonly ChartPoint[];
  /** PIC path forward, Student path backward: one closed polygon;
   *  empty when Student = None. */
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

/** Left/right controls read naturally with left UP and right DOWN. */
function chartFraction(channel: number, value: number): number {
  const fraction = channelFraction(channel, value);
  return channel === 0 || channel === 2 ? 1.0 - fraction : fraction;
}

export function controlChartFace(
  trace: ControlTrace, channel: number, width: number, height: number,
  label: string, startIndex: number = 0,
  endIndex: number = trace.frames.length - 1,
): ControlChartFace {
  const frames = trace.frames;
  const start = Math.max(0, Math.min(frames.length - 1, startIndex));
  const end = Math.max(start - 1, Math.min(frames.length - 1, endIndex));
  const points = (hand: "pic" | "student"): ChartPoint[] => {
    const out: ChartPoint[] = [];
    for (let index = start; index <= end; index++) {
      const frame = frames[index]!;
      const series = hand === "pic" ? frame.pic : frame.student;
      if (series === null) continue;
      out.push({
        x: (index - start) * CHART_SAMPLE_SPACING,
        y: (1.0 - chartFraction(channel, series[channel] ?? 0.0))
          * height,
      });
    }
    return out;
  };
  const pic = points("pic");
  const hasStudent = frames.slice(start, end + 1)
    .some((frame) => frame.student !== null);
  const student = hasStudent ? points("student") : null;
  return {
    label, pic, student,
    instructor: pic,
    ai: student ?? [],
    band: student === null ? [] : [...pic, ...student.slice().reverse()],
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
  if (face.student !== null && face.band.length > 0) {
    ctx.beginPath();
    points(face.band);
    ctx.closePath();
    ctx.fillStyle = `rgba(255, 159, 69, ${BAND_ALPHA})`;
    ctx.fill();
  }
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = PIC_COLOR;
  ctx.beginPath();
  points(face.pic);
  ctx.stroke();
  // Draw the Student line last so it sits on top of the PIC line and
  // is visibly present even when the two controls coincide.
  if (face.student !== null) {
    ctx.strokeStyle = STUDENT_COLOR;
    ctx.beginPath();
    points(face.student);
    ctx.stroke();
  }
}

/** Paint the control faces plus grouped tensor-output plots into the
 *  left side panel's control canvas. The panel scrolls vertically; the
 *  canvas fits the panel width and shows the newest samples that fit at
 *  1 px per 10 ms tick. Hidden sections reserve no vertical space. */
export function drawControlCharts(canvas: HTMLCanvasElement,
                                  trace: ControlTrace,
                                  frameTiming: {
                                    readonly samples: readonly FrameTimingSample[];
                                  } | null = null,
                                  visibility: PlotVisibility | null = null): void {
  const scroller = canvas.parentElement;
  const viewportWidth = scroller?.clientWidth ?? canvas.clientWidth;
  if (viewportWidth <= 0) {
    return;
  }
  const faceHeight = CHART_FACE_HEIGHT;
  const gap = CHART_FACE_GAP;
  const contentWidth = Math.max(1, Math.floor(viewportWidth));
  const frames = trace.frames;
  const latest = frames[frames.length - 1];
  // Keep the tensor faces laid out even when the trace is briefly empty
  // (restart/paused) so the panel never collapses or drops the AI plots.
  // NO_AI runs publish frames with empty outputs and keep tensors hidden.
  const showTensors = latest === undefined
    || Object.keys(latest.outputs).length > 0;
  const tensorGroups = showTensors ? UNIFIED_TENSOR_IDS.map((id) => ({
    id,
    series: (TENSOR_SERIES_LABELS[id] ?? []).map((label) => ({ label })),
  })).filter((group) =>
    isPlotSectionVisible(visibility, tensorPlotSectionId(group.id))) : [];
  const layout = plotChartLayout(visibility, tensorGroups.map((group) => group.id));
  const cssHeight = layout.height;
  canvas.style.height = `${cssHeight}px`;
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
  if (cssHeight <= 0) {
    return;
  }
  const capacity = Math.max(1,
    Math.floor(contentWidth / CHART_SAMPLE_SPACING));
  const startIndex = Math.max(0, frames.length - capacity);
  const endIndex = frames.length - 1;
  const strokeLine = (points: readonly ChartPoint[], top: number,
                      colour: string, lineWidth: number = 1.1): void => {
    if (points.length < 2) {
      return;
    }
    ctx.beginPath();
    ctx.moveTo(points[0]!.x, top + points[0]!.y);
    for (let index = 1; index < points.length; index++) {
      ctx.lineTo(points[index]!.x, top + points[index]!.y);
    }
    ctx.lineWidth = lineWidth;
    ctx.strokeStyle = colour;
    ctx.stroke();
  };

  // PERFORMANCE: frame render/sleep timing and physics error count.
  if (layout.performanceTop !== null) {
    const top = layout.performanceTop;
    const timingSamples = frameTiming?.samples ?? [];
    const timingStart = Math.max(0, timingSamples.length - capacity);
    const timingEnd = timingSamples.length - 1;
    const timingFace = frameTimingChartFace(timingSamples,
      FRAME_RENDER_FACE_HEIGHT, timingStart, timingEnd);
    const errorFace = errorChartFace(timingSamples,
      ERRORS_FACE_HEIGHT, timingStart, timingEnd);
    ctx.font = "10px monospace";
    ctx.textBaseline = "top";
    ctx.fillStyle = FRAME_RENDER_COLOR;
    ctx.font = "600 10px monospace";
    ctx.textBaseline = "middle";
    ctx.fillText(PERFORMANCE_SECTION_HEADER, 4,
      top + CHART_GROUP_HEADER_HEIGHT / 2);
    ctx.fillStyle = "#45606e";
    ctx.textAlign = "right";
    ctx.fillText(
      `0..${FRAME_RENDER_CHART_MAX_MS} ms \u00b7 E ${errorFace.latestCount}`,
      contentWidth - 4, top + CHART_GROUP_HEADER_HEIGHT / 2);
    ctx.textAlign = "left";
    ctx.strokeStyle = "rgba(53, 200, 255, 0.22)";
    ctx.beginPath();
    ctx.moveTo(4, top + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.lineTo(contentWidth - 4, top + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.stroke();
    const timingTop = top + CHART_GROUP_HEADER_HEIGHT;
    ctx.fillStyle = "#02060a";
    ctx.fillRect(0, timingTop, contentWidth, FRAME_RENDER_FACE_HEIGHT);
    ctx.strokeStyle = "rgba(53, 200, 255, 0.10)";
    ctx.beginPath();
    ctx.moveTo(0, timingTop + FRAME_RENDER_FACE_HEIGHT / 2);
    ctx.lineTo(contentWidth, timingTop + FRAME_RENDER_FACE_HEIGHT / 2);
    ctx.stroke();
    strokeLine(timingFace.sleep, timingTop, FRAME_SLEEP_COLOR);
    strokeLine(timingFace.render, timingTop, FRAME_RENDER_COLOR);
    ctx.fillStyle = "#c9e4f2";
    ctx.font = "9px monospace";
    ctx.textBaseline = "top";
    ctx.fillText(FRAME_RENDER_TIME_LABEL, 6, timingTop + 3);
    ctx.fillStyle = "#45606e";
    ctx.textAlign = "right";
    ctx.fillText(
      `R ${timingFace.latestRenderMs.toFixed(1)} \u00b7 S ${timingFace.latestSleepMs.toFixed(1)} ms`,
      contentWidth - 4, timingTop + 3);
    ctx.textAlign = "left";
    const pumpFaces: readonly {
      kind: "physics" | "water" | "lsystems" | "lens";
      label: string; color: string;
    }[] = [
      { kind: "physics", label: PHYSICS_RENDER_TIME_LABEL,
        color: PHYSICS_PUMP_COLOR },
      { kind: "water", label: WATER_RENDER_TIME_LABEL,
        color: WATER_PUMP_COLOR },
      { kind: "lsystems", label: LSYSTEMS_RENDER_TIME_LABEL,
        color: LSYSTEMS_PUMP_COLOR },
      { kind: "lens", label: LENS_RENDER_TIME_LABEL,
        color: LENS_PUMP_COLOR },
    ];
    let pumpTop = timingTop + FRAME_RENDER_FACE_HEIGHT + gap;
    for (const pump of pumpFaces) {
      const face = workerPumpChartFace(timingSamples,
        WORKER_PUMP_FACE_HEIGHT, pump.kind, timingStart, timingEnd);
      ctx.fillStyle = "#02060a";
      ctx.fillRect(0, pumpTop, contentWidth, WORKER_PUMP_FACE_HEIGHT);
      ctx.strokeStyle = "rgba(53, 200, 255, 0.10)";
      ctx.beginPath();
      ctx.moveTo(0, pumpTop + WORKER_PUMP_FACE_HEIGHT / 2);
      ctx.lineTo(contentWidth, pumpTop + WORKER_PUMP_FACE_HEIGHT / 2);
      ctx.stroke();
      strokeLine(face.points, pumpTop, pump.color);
      ctx.fillStyle = "#c9e4f2";
      ctx.font = "9px monospace";
      ctx.textBaseline = "top";
      ctx.fillText(pump.label, 6, pumpTop + 3);
      ctx.fillStyle = "#45606e";
      ctx.textAlign = "right";
      ctx.fillText(`${face.latestMs.toFixed(2)} ms`,
        contentWidth - 4, pumpTop + 3);
      ctx.textAlign = "left";
      pumpTop += WORKER_PUMP_FACE_HEIGHT + gap;
    }
    const errorsTop = pumpTop;
    ctx.fillStyle = "#02060a";
    ctx.fillRect(0, errorsTop, contentWidth, ERRORS_FACE_HEIGHT);
    ctx.strokeStyle = "rgba(53, 200, 255, 0.10)";
    ctx.beginPath();
    ctx.moveTo(0, errorsTop + ERRORS_FACE_HEIGHT / 2);
    ctx.lineTo(contentWidth, errorsTop + ERRORS_FACE_HEIGHT / 2);
    ctx.stroke();
    strokeLine(errorFace.points, errorsTop, ERRORS_COLOR);
    ctx.fillStyle = "#c9e4f2";
    ctx.font = "9px monospace";
    ctx.textBaseline = "top";
    ctx.fillText(ERRORS_LABEL, 6, errorsTop + 3);
    ctx.fillStyle = "#45606e";
    ctx.textAlign = "right";
    ctx.fillText(`${errorFace.latestCount}`, contentWidth - 4,
      errorsTop + 3);
    ctx.textAlign = "left";
  }

  // CONTROL TRACE: four stacked control faces.
  if (layout.controlTop !== null) {
    const y = layout.controlTop;
    ctx.fillStyle = PIC_COLOR;
    ctx.font = "600 10px monospace";
    ctx.textBaseline = "middle";
    ctx.fillText("CONTROL TRACE", 4, y + CHART_GROUP_HEADER_HEIGHT / 2);
    ctx.strokeStyle = "rgba(53, 200, 255, 0.22)";
    ctx.beginPath();
    ctx.moveTo(4, y + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.lineTo(contentWidth - 4, y + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.stroke();
    ctx.font = "10px monospace";
    ctx.textBaseline = "top";
    const controlsTop = y + CHART_GROUP_HEADER_HEIGHT;
    const controlFaces = allControlChartFacesCompat(trace, contentWidth,
      faceHeight, startIndex, endIndex);
    controlFaces.forEach((face, index) => {
      const faceY = controlsTop + index * (faceHeight + gap);
      ctx.fillStyle = index % 2 === 0 ? "#160e07" : "#1a1108";
      ctx.fillRect(0, faceY, contentWidth, faceHeight);
      ctx.strokeStyle = "rgba(53, 200, 255, 0.12)";
      ctx.beginPath();
      ctx.moveTo(0, faceY + faceHeight / 2);
      ctx.lineTo(contentWidth, faceY + faceHeight / 2);
      ctx.stroke();
      strokeFace(ctx, face, 0, faceY);
      ctx.fillStyle = PIC_COLOR;
      ctx.fillText(face.label, 6, faceY + 3);
    });
  }

  // SURFACE AoA: one face per lifting surface.
  if (layout.aoaTop !== null) {
    let y = layout.aoaTop;
    ctx.fillStyle = AOA_COLORS[0]!;
    ctx.font = "600 10px monospace";
    ctx.textBaseline = "middle";
    ctx.fillText(AOA_SECTION_HEADER, 4, y + CHART_GROUP_HEADER_HEIGHT / 2);
    const aoaRangeDeg = aoaChartRangeDeg(trace, startIndex, endIndex);
    ctx.fillStyle = "#45606e";
    ctx.textAlign = "right";
    ctx.fillText(`-${aoaRangeDeg}\u00b0..+${aoaRangeDeg}\u00b0`,
      contentWidth - 4, y + CHART_GROUP_HEADER_HEIGHT / 2);
    ctx.textAlign = "left";
    ctx.strokeStyle = "rgba(53, 200, 255, 0.22)";
    ctx.beginPath();
    ctx.moveTo(4, y + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.lineTo(contentWidth - 4, y + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.stroke();
    y += CHART_GROUP_HEADER_HEIGHT;
    const aoaRangeRad = aoaRangeDeg / DEG_PER_RAD;
    ctx.font = "9px monospace";
    ctx.textBaseline = "top";
    AOA_FACES.forEach((face, faceIndex) => {
      const plotY = y + faceIndex * (AOA_FACE_HEIGHT + gap);
      ctx.fillStyle = faceIndex % 2 === 0 ? "#02060a" : "#04090f";
      ctx.fillRect(0, plotY, contentWidth, AOA_FACE_HEIGHT);
      ctx.strokeStyle = "rgba(53, 200, 255, 0.10)";
      ctx.beginPath();
      ctx.moveTo(0, plotY + AOA_FACE_HEIGHT / 2);
      ctx.lineTo(contentWidth, plotY + AOA_FACE_HEIGHT / 2);
      ctx.stroke();
      const latestValues: number[] = [];
      const seriesPoints: ChartPoint[][] = [];
      face.series.forEach((series) => {
        const points: ChartPoint[] = [];
        let latestValue = 0;
        for (let index = startIndex; index <= endIndex; index++) {
          const frame = frames[index]!;
          const value = frame.surfaceAoA[series.name] ?? 0;
          latestValue = value;
          const clamped = Math.max(-aoaRangeRad,
            Math.min(aoaRangeRad, value));
          points.push({
            x: (index - startIndex) * CHART_SAMPLE_SPACING,
            y: plotY + (0.5 - clamped / (2 * aoaRangeRad))
              * AOA_FACE_HEIGHT,
          });
        }
        latestValues.push(latestValue);
        seriesPoints.push(points);
      });
      // Paint the area between the main surface and its control surface.
      const mainPoints = seriesPoints[0];
      const controlIndex = face.series.findIndex((series) => !series.darker);
      const controlPoints = seriesPoints[
        controlIndex >= 0 ? controlIndex : 1];
      if (mainPoints !== undefined && controlPoints !== undefined
          && mainPoints.length > 1 && controlPoints.length > 1) {
        ctx.beginPath();
        ctx.moveTo(mainPoints[0]!.x, mainPoints[0]!.y);
        for (let index = 1; index < mainPoints.length; index++) {
          ctx.lineTo(mainPoints[index]!.x, mainPoints[index]!.y);
        }
        for (let index = controlPoints.length - 1; index >= 0; index--) {
          ctx.lineTo(controlPoints[index]!.x, controlPoints[index]!.y);
        }
        ctx.closePath();
        ctx.save();
        ctx.globalAlpha = BAND_ALPHA;
        ctx.fillStyle = face.color;
        ctx.fill();
        ctx.restore();
      }
      seriesPoints.forEach((points, seriesIndex) => {
        const series = face.series[seriesIndex]!;
        if (points.length > 1) {
          ctx.beginPath();
          ctx.moveTo(points[0]!.x, points[0]!.y);
          for (let index = 1; index < points.length; index++) {
            ctx.lineTo(points[index]!.x, points[index]!.y);
          }
          ctx.lineWidth = series.flap === true
            ? AOA_FLAP_LINE_WIDTH
            : series.darker ? AOA_WING_LINE_WIDTH : AOA_CONTROL_LINE_WIDTH;
          ctx.strokeStyle = series.flap === true
            ? darkenColour(face.color, AOA_FLAP_COLOR_FACTOR)
            : series.darker
              ? darkenColour(face.color, AOA_WING_COLOR_FACTOR)
              : face.color;
          ctx.stroke();
        }
      });
      ctx.fillStyle = "#c9e4f2";
      ctx.fillText(face.label, 6, plotY + 3);
      ctx.fillStyle = "#45606e";
      ctx.textAlign = "right";
      ctx.fillText(latestValues.map((value) =>
        `${(value * DEG_PER_RAD).toFixed(1)}\u00b0`).join(" / "),
        contentWidth - 4, plotY + 3);
      ctx.textAlign = "left";
    });
  }

  // TENSOR GROUPS: only the visible groups, in layout order.
  layout.tensorTops.forEach((tensorLayout) => {
    const group = tensorGroups.find((entry) => entry.id === tensorLayout.id);
    if (group === undefined) {
      return;
    }
    const groupIndex = tensorGroups.indexOf(group);
    const color = TENSOR_COLORS[groupIndex % TENSOR_COLORS.length]!;
    let y = tensorLayout.top;
    ctx.fillStyle = color;
    ctx.font = "600 10px monospace";
    ctx.textBaseline = "middle";
    ctx.fillText(group.id, 4, y + CHART_GROUP_HEADER_HEIGHT / 2);
    ctx.strokeStyle = "rgba(53, 200, 255, 0.22)";
    ctx.beginPath();
    ctx.moveTo(4, y + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.lineTo(contentWidth - 4, y + CHART_GROUP_HEADER_HEIGHT - 2);
    ctx.stroke();
    y += CHART_GROUP_HEADER_HEIGHT;
    ctx.font = "9px monospace";
    ctx.textBaseline = "top";
    group.series.forEach((series, seriesIndex) => {
      const plotY = y + seriesIndex * (TENSOR_FACE_HEIGHT + gap);
      ctx.fillStyle = seriesIndex % 2 === 0 ? "#02060a" : "#04090f";
      ctx.fillRect(0, plotY, contentWidth, TENSOR_FACE_HEIGHT);
      ctx.strokeStyle = "rgba(53, 200, 255, 0.10)";
      ctx.beginPath();
      ctx.moveTo(0, plotY + TENSOR_FACE_HEIGHT / 2);
      ctx.lineTo(contentWidth, plotY + TENSOR_FACE_HEIGHT / 2);
      ctx.stroke();
      const points: ChartPoint[] = [];
      const classPoints: ChartPoint[] = [];
      let latestValue = 0;
      for (let index = startIndex; index <= endIndex; index++) {
        const frame = frames[index]!;
        const sample = frame.outputs[group.id]?.[seriesIndex];
        const value = sample?.value ?? 0;
        latestValue = value;
        const x = (index - startIndex) * CHART_SAMPLE_SPACING;
        points.push({
          x,
          y: plotY + (1.0 - Math.max(0, Math.min(1, value)))
            * TENSOR_FACE_HEIGHT,
        });
        if (sample?.classFraction !== undefined) {
          classPoints.push({
            x,
            y: plotY + (1.0 - Math.max(0, Math.min(1, sample.classFraction)))
              * TENSOR_FACE_HEIGHT,
          });
        }
      }
      if (points.length > 0) {
        ctx.beginPath();
        ctx.moveTo(points[0]!.x, plotY + TENSOR_FACE_HEIGHT);
        for (const point of points) ctx.lineTo(point.x, point.y);
        ctx.lineTo(points[points.length - 1]!.x, plotY + TENSOR_FACE_HEIGHT);
        ctx.closePath();
        ctx.fillStyle = `${color}1f`;
        ctx.fill();
        if (classPoints.length > 1) {
          ctx.beginPath();
          ctx.moveTo(classPoints[0]!.x, classPoints[0]!.y);
          for (let i = 1; i < classPoints.length; i++) {
            ctx.lineTo(classPoints[i]!.x, classPoints[i]!.y);
          }
          ctx.lineWidth = 1.0;
          ctx.strokeStyle = darkenColour(color);
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.moveTo(points[0]!.x, points[0]!.y);
        for (let i = 1; i < points.length; i++) {
          ctx.lineTo(points[i]!.x, points[i]!.y);
        }
        ctx.lineWidth = 1.1;
        ctx.strokeStyle = color;
        ctx.stroke();
      }
      ctx.fillStyle = "#c9e4f2";
      ctx.fillText(series.label, 6, plotY + 3);
      ctx.fillStyle = "#45606e";
      ctx.textAlign = "right";
      ctx.fillText(latestValue.toFixed(2), contentWidth - 4, plotY + 3);
      ctx.textAlign = "left";
    });
  });
}

function allControlChartFacesCompat(
  trace: ControlTrace, width: number, faceHeight: number,
  startIndex: number, endIndex: number,
): readonly ControlChartFace[] {
  return allControlChartFaces(trace, width, faceHeight, startIndex, endIndex);
}
