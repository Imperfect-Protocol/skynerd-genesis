/**
 * T41: cockpit controls strip — vertical trim, removed labels, RPM text
 * over the bars, and the throttle auto-slider underneath.
 */
import { readFileSync } from "node:fs";
import { check, finish, section } from "./harness.js";
import { drawControlsView, type DroneView } from "../src/app/cockpit.js";
import { TRIM_TAB_DOWN_RAD, TRIM_TAB_UP_RAD } from "../src/physics/surfaces.js";

interface TextCall {
  readonly text: string;
  readonly x: number;
  readonly y: number;
  readonly font: string;
  readonly fillStyle: unknown;
  readonly textAlign: string;
  readonly textBaseline: string;
}

interface RectCall {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
  readonly fillStyle: unknown;
}

interface Segment {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

class RecordingContext {
  fillStyle: unknown = "";
  strokeStyle: unknown = "";
  font = "10px sans-serif";
  textAlign = "left";
  textBaseline = "alphabetic";
  lineWidth = 1;
  lineCap = "butt";
  globalCompositeOperation = "source-over";
  readonly texts: TextCall[] = [];
  readonly strokes: TextCall[] = [];
  readonly rects: RectCall[] = [];
  readonly strokeRects: RectCall[] = [];
  readonly segments: Segment[] = [];
  private lastX = 0;
  private lastY = 0;
  private readonly stack: Array<Record<string, unknown>> = [];

  setTransform(..._args: number[]): void {}
  clearRect(..._args: number[]): void {}
  beginPath(): void {}
  moveTo(x: number, y: number): void { this.lastX = x; this.lastY = y; }
  lineTo(x: number, y: number): void {
    this.segments.push({ x0: this.lastX, y0: this.lastY, x1: x, y1: y });
    this.lastX = x;
    this.lastY = y;
  }
  quadraticCurveTo(_cx: number, _cy: number, x: number, y: number): void {
    this.lastX = x;
    this.lastY = y;
  }
  closePath(): void {}
  save(): void {
    this.stack.push({
      fillStyle: this.fillStyle, strokeStyle: this.strokeStyle,
      font: this.font, textAlign: this.textAlign,
      textBaseline: this.textBaseline, lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      globalCompositeOperation: this.globalCompositeOperation,
    });
  }
  restore(): void {
    const state = this.stack.pop();
    if (state !== undefined) Object.assign(this, state);
  }
  clip(): void {}
  createLinearGradient(): { addColorStop(offset: number, colour: string): void } {
    return { addColorStop() {} };
  }
  fillRect(x: number, y: number, w: number, h: number): void {
    this.rects.push({ x, y, w, h, fillStyle: this.fillStyle });
  }
  strokeRect(x: number, y: number, w: number, h: number): void {
    this.strokeRects.push({ x, y, w, h, fillStyle: this.strokeStyle });
  }
  fillText(text: string, x: number, y: number): void {
    this.texts.push({
      text, x, y, font: this.font, fillStyle: this.fillStyle,
      textAlign: this.textAlign, textBaseline: this.textBaseline,
    });
  }
  strokeText(text: string, x: number, y: number): void {
    this.strokes.push({
      text, x, y, font: this.font, fillStyle: this.strokeStyle,
      textAlign: this.textAlign, textBaseline: this.textBaseline,
    });
  }
  measureText(text: string): { width: number } {
    return { width: text.length * 6.5 };
  }
  arc(..._args: number[]): void {}
  fill(): void {}
  stroke(): void {}
  setLineDash(..._args: unknown[]): void {}
  translate(..._args: number[]): void {}
  rotate(..._args: number[]): void {}
}

function makeCanvas(width: number, height: number): {
  canvas: HTMLCanvasElement; ctx: RecordingContext;
} {
  const ctx = new RecordingContext();
  const canvas = {
    clientWidth: width, clientHeight: height, width: 0, height: 0,
    getContext: (kind: string) => kind === "2d" ? ctx : null,
  } as unknown as HTMLCanvasElement;
  return { canvas, ctx };
}

function makeView(overrides: Partial<DroneView> = {}): DroneView {
  return {
    x: 0, y: 0, z: 100,
    fwdX: 1, fwdY: 0, fwdZ: 0,
    leftX: 0, leftY: 1, leftZ: 0,
    upX: 0, upY: 0, upZ: 1,
    velX: 30, velY: 0,
    pitch: 0, bank: 0, speed: 30, vs: 0,
    throttle: 0.8, engineOn: true, headlightsOn: false,
    ail: 0, elev: 0, rud: 0,
    alive: true, sunk: false, outOfBounds: false,
    handChoices: null, handFresh: false, playerDirections: null,
    trim: 0, flapSelector: 0, flapPositionDeg: 0,
    brakeLeft: 0, brakeRight: 0,
    ...overrides,
  };
}

function drawAt(width: number, height: number, overrides: Partial<DroneView> = {}):
  RecordingContext {
  const { canvas, ctx } = makeCanvas(width, height);
  drawControlsView(canvas, makeView(overrides), {
    climb: 0, descend: 0, stall: 0, spinLeft: 0, spinRight: 0,
  });
  return ctx;
}

function barGeometry(ctx: RecordingContext): {
  barY: number; barH: number; rpmL: number; rpmR: number;
} | null {
  // The 14 RPM segments share one y and height; find that group.
  const byKey = new Map<string, RectCall[]>();
  for (const rect of ctx.rects) {
    if (rect.w < 3 || rect.h < 8 || rect.h > 25) continue;
    const key = `${rect.y.toFixed(2)}:${rect.h.toFixed(2)}`;
    const list = byKey.get(key) ?? [];
    list.push(rect);
    byKey.set(key, list);
  }
  for (const list of byKey.values()) {
    if (list.length < 14) continue;
    const first = list[0]!;
    let minX = Infinity;
    let maxX = -Infinity;
    for (const rect of list) {
      minX = Math.min(minX, rect.x);
      maxX = Math.max(maxX, rect.x + rect.w);
    }
    return {
      barY: first.y, barH: first.h,
      rpmL: minX - 1.5, rpmR: maxX + 1.5,
    };
  }
  return null;
}

section("T41 cockpit controls strip");
{
  const cockpitSource = readFileSync(
    new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");
  const drawStart = cockpitSource.indexOf("export function drawControlsView");
  const drawSource = drawStart >= 0 ? cockpitSource.slice(drawStart) : "";
  check("removed control labels are gone from drawControlsView",
    drawSource.length > 0
    && !drawSource.includes("LEFT RUDDER")
    && !drawSource.includes("RIGHT RUDDER")
    && !drawSource.includes('"YOKE"')
    && !drawSource.includes('"TRIM"')
    && !drawSource.includes("FLAPS")
    && !drawSource.includes("THR %")
    && !drawSource.includes("THR ${"));

  const originalWindow = (globalThis as { window?: unknown }).window;
  (globalThis as { window?: unknown }).window = { devicePixelRatio: 1 };
  try {
    for (const height of [48, 140]) {
      const ctx = drawAt(900, height, { throttle: 0.8, trim: 0.05 });
      const texts = ctx.texts.map((t) => t.text);
      check(`labels removed and RPM text shown over bars at H=${height}`,
        !texts.some((text) => /LEFT RUDDER|RIGHT RUDDER|YOKE|TRIM|FLAPS/.test(text))
        && !texts.some((text) => text.includes("THR") || text.includes("%"))
        && texts.includes("RPM 2300")
        && ctx.strokes.some((t) => t.text === "RPM 2300")
        && texts.every((text) => !text.includes("\uFFFD")));

      const bar = barGeometry(ctx);
      const rpmText = ctx.texts.find((t) => t.text === "RPM 2300");
      check(`RPM text is centred over the bar indicator at H=${height}`,
        bar !== null && rpmText !== undefined
        && rpmText.textBaseline === "middle"
        && rpmText.textAlign === "center"
        && rpmText.y > bar.barY
        && rpmText.y < bar.barY + bar.barH
        && rpmText.x > bar.rpmL && rpmText.x < bar.rpmR);

      // Throttle auto-slider track lies below the bar and spans its width.
      const sliderTrack = bar === null ? undefined : ctx.segments.find((s) =>
        Math.abs(s.y0 - s.y1) < 1e-9
        && Math.abs(s.x0 - bar.rpmL) < 2 && Math.abs(s.x1 - bar.rpmR) < 2
        && s.y0 > bar.barY + bar.barH);
      const throttleMarkers = bar === null ? [] : ctx.rects.filter((r) =>
        Math.abs(r.w - 2) < 1e-6 && Math.abs(r.h - 4) < 1e-6
        && r.y + r.h / 2 > bar.barY + bar.barH
        && r.x + 1 >= bar.rpmL - 1 && r.x + 1 <= bar.rpmR + 1);
      check(`throttle auto-slider sits underneath the RPM bar at H=${height}`,
        bar !== null && sliderTrack !== undefined
        && throttleMarkers.length === 1
        && Math.abs((throttleMarkers[0]!.x + 1)
          - (bar.rpmR - 0.8 * (bar.rpmR - bar.rpmL))) < 2);

      // Throttle marker tracks throttle live: 0.2 vs 0.8 move by 0.6 width.
      const low = drawAt(900, height, { throttle: 0.2 });
      const high = drawAt(900, height, { throttle: 0.8 });
      const lowBar = barGeometry(low);
      const highBar = barGeometry(high);
      const markerOf = (context: RecordingContext, geometry: {
        barY: number; barH: number; rpmL: number; rpmR: number;
      }): number | null => {
        const marker = context.rects.find((r) =>
          Math.abs(r.w - 2) < 1e-6 && Math.abs(r.h - 4) < 1e-6
          && r.y + r.h / 2 > geometry.barY + geometry.barH
          && r.x + 1 >= geometry.rpmL - 1
          && r.x + 1 <= geometry.rpmR + 1);
        return marker === undefined ? null : marker.x + 1;
      };
      const lowMarker = lowBar === null ? null : markerOf(low, lowBar);
      const highMarker = highBar === null ? null : markerOf(high, highBar);
      check(`throttle marker updates live with throttle at H=${height}`,
        lowBar !== null && highBar !== null
        && lowMarker !== null && highMarker !== null
        && Math.abs(Math.abs(lowMarker - highMarker)
          - 0.6 * (lowBar.rpmR - lowBar.rpmL)) < 2);

      // Trim is a vertical track with a horizontal marker that maps the
      // existing positive/negative tab range around the centre.
      const trimX = 900 * 0.385;
      const verticalTrim = ctx.segments.find((s) =>
        Math.abs(s.x0 - trimX) < 1e-6 && Math.abs(s.x1 - trimX) < 1e-6
        && Math.abs(s.y1 - s.y0) > 12);
      const up = drawAt(900, height, { trim: TRIM_TAB_UP_RAD });
      const down = drawAt(900, height, { trim: -TRIM_TAB_DOWN_RAD });
      const zero = drawAt(900, height, { trim: 0 });
      const trimMarkerOf = (context: RecordingContext): RectCall | undefined =>
        context.rects.find((r) =>
          Math.abs(r.w - 14) < 1e-6 && Math.abs(r.h - 2) < 1e-6
          && Math.abs((r.x + r.w / 2) - trimX) < 1e-6);
      const upMarker = trimMarkerOf(up);
      const downMarker = trimMarkerOf(down);
      const zeroMarker = trimMarkerOf(zero);
      check(`trim slider moves down for D (negative/nose-up) and up for E (positive/nose-down) at H=${height}`,
        verticalTrim !== undefined
        && upMarker !== undefined && downMarker !== undefined
        && zeroMarker !== undefined
        && upMarker.y + 1 < height / 2
        && downMarker.y + 1 > height / 2
        && Math.abs(zeroMarker.y + 1 - height / 2) < 1e-6
        && Math.abs((height / 2 - (upMarker.y + 1))
          - (downMarker.y + 1 - height / 2)) < 1e-6);

      check(`trim and flap numeric readouts remain at H=${height}`,
        texts.some((t) => t.endsWith("\u00b0"))
        && drawAt(900, height, { flapPositionDeg: 20 })
          .texts.some((t) => t.text === "20\u00b0"));

      // Flaps sit underneath the AERT direction grid (drawn earlier).
      if (height === 140) {
        const gridBoxes = ctx.strokeRects.filter((r) =>
          r.w >= 20 && r.w <= 30 && r.h >= 16 && r.h <= 26);
        const flapDetents = ctx.rects.filter((r) =>
          Math.abs(r.w - 18) < 1e-6 && Math.abs(r.h - 13) < 1e-6);
        const gridBottom = Math.max(...gridBoxes.map((r) => r.y + r.h));
        const flapTop = Math.min(...flapDetents.map((r) => r.y));
        check("flaps draw underneath the AERT direction grid",
          gridBoxes.length === 8 && flapDetents.length === 4
          && flapTop >= gridBottom
          && drawSource.indexOf("// --- flap selector")
            < drawSource.indexOf("// --- the direction grid"));
      }

      const engineOff = drawAt(900, height, { engineOn: false, throttle: 0.8 });
      check(`engine-off RPM text remains over the bars at H=${height}`,
        engineOff.texts.some((t) => t.text === "RPM 0 \u00b7 ENGINE OFF")
        && engineOff.texts.every((t) => !t.text.includes("THR")));

      const sunk = drawAt(900, height, { alive: false, sunk: true });
      const crashed = drawAt(900, height, { alive: false, sunk: false });
      check(`dead/sunk overlays still render at H=${height}`,
        sunk.texts.some((t) => t.text === "SUNK")
        && crashed.texts.some((t) => t.text === "CONTROLS FROZEN"));
    }
  } finally {
    if (originalWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = originalWindow;
    }
  }
}

finish("cockpit-controls.test");
