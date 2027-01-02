/**
 * T39 map overlays: airport footprint + edge diamond indicators.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  AIRFIELD, RUNWAY,
} from "../src/core/world.js";
import {
  AIRCRAFT_INDICATOR_COLOR, AIRCRAFT_INDICATOR_LABEL,
  AIRPORT_INDICATOR_COLOR, AIRPORT_INDICATOR_LABEL,
  MAP_INDICATOR_INSET, airportVisibleInRect, drawAirportOnMap,
  drawEdgeDiamond, drawMapIndicators, edgeIndicatorPoint,
  ellipseIntersectsRect, mapPointInRect,
} from "../src/app/map-indicators.js";

interface RecordedOp {
  readonly name: string;
  readonly args: readonly unknown[];
}

function fakeCtx(): {
  ctx: CanvasRenderingContext2D;
  ops: RecordedOp[];
  text: string[];
} {
  const ops: RecordedOp[] = [];
  const text: string[] = [];
  const record = (name: string) => (...args: unknown[]): void => {
    ops.push({ name, args });
  };
  const ctx = {
    save: record("save"),
    restore: record("restore"),
    beginPath: record("beginPath"),
    closePath: record("closePath"),
    ellipse: record("ellipse"),
    rect: record("rect"),
    moveTo: record("moveTo"),
    lineTo: record("lineTo"),
    stroke: record("stroke"),
    fill: record("fill"),
    setLineDash: record("setLineDash"),
    translate: record("translate"),
    fillText: (label: string, x: number, y: number): void => {
      text.push(String(label));
      ops.push({ name: "fillText", args: [label, x, y] });
    },
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "",
    font: "",
    textAlign: "",
    textBaseline: "",
  } as unknown as CanvasRenderingContext2D;
  return { ctx, ops, text };
}

section("T39 edge indicator ray-to-rectangle geometry");
{
  const viewport = { x: 0, y: 0, width: 200, height: 100 };
  const center = { x: 100, y: 50 };
  check("mapPointInRect includes edges and excludes outside points",
    mapPointInRect(center, viewport)
    && mapPointInRect({ x: 0, y: 0 }, viewport)
    && mapPointInRect({ x: 200, y: 100 }, viewport)
    && !mapPointInRect({ x: -1, y: 50 }, viewport)
    && !mapPointInRect({ x: 100, y: 101 }, viewport));

  check("targets inside the viewport have no edge indicator",
    edgeIndicatorPoint(center, center, viewport) === null
    && edgeIndicatorPoint(center, { x: 150, y: 50 }, viewport) === null
    && edgeIndicatorPoint(center, { x: 10, y: 90 }, viewport) === null);
  check("zero-vector direction returns null",
    edgeIndicatorPoint(center, center, viewport, 10) === null
    && edgeIndicatorPoint({ x: 0, y: 0 }, { x: 0, y: 0 },
      viewport, 10) === null);

  const right = edgeIndicatorPoint(center, { x: 500, y: 50 },
    viewport, 10);
  check("right-side target clamps to the inset right edge",
    right !== null && Math.abs(right.x - 190) < 1e-9
    && Math.abs(right.y - 50) < 1e-9);
  const left = edgeIndicatorPoint(center, { x: -500, y: 50 },
    viewport, 10);
  check("left-side target clamps to the inset left edge",
    left !== null && Math.abs(left.x - 10) < 1e-9
    && Math.abs(left.y - 50) < 1e-9);
  const top = edgeIndicatorPoint(center, { x: 100, y: -500 },
    viewport, 10);
  check("top-side target clamps to the inset top edge",
    top !== null && Math.abs(top.x - 100) < 1e-9
    && Math.abs(top.y - 10) < 1e-9);
  const bottom = edgeIndicatorPoint(center, { x: 100, y: 500 },
    viewport, 10);
  check("bottom-side target clamps to the inset bottom edge",
    bottom !== null && Math.abs(bottom.x - 100) < 1e-9
    && Math.abs(bottom.y - 90) < 1e-9);

  const corner = edgeIndicatorPoint(center, { x: 280, y: 130 },
    viewport, 10);
  check("diagonal target lands exactly on the inset corner",
    corner !== null && Math.abs(corner.x - 190) < 1e-9
    && Math.abs(corner.y - 90) < 1e-9);

  for (const target of [
    { x: 500, y: 50 }, { x: -500, y: 50 },
    { x: 100, y: -500 }, { x: 100, y: 500 },
    { x: 300, y: 300 }, { x: -300, y: 40 },
  ]) {
    const point = edgeIndicatorPoint(center, target, viewport, 10);
    const tx = target.x - center.x;
    const ty = target.y - center.y;
    const px = point === null ? 0 : point.x - center.x;
    const py = point === null ? 0 : point.y - center.y;
    const cross = tx * py - ty * px;
    const dot = tx * px + ty * py;
    check("indicator lies on the centre-to-target ray",
      point !== null && Math.abs(cross) < 1e-6 && dot > 0
      && point.x >= 10 - 1e-9 && point.x <= 190 + 1e-9
      && point.y >= 10 - 1e-9 && point.y <= 90 + 1e-9);
  }
  check("default inset is used when omitted",
    edgeIndicatorPoint(center, { x: 500, y: 50 }, viewport)!.x
      === 200 - MAP_INDICATOR_INSET);
}

section("T39 airport visibility and map footprint");
{
  const airportCenter = { x: AIRFIELD.cx, y: 0 };
  check("airfield ellipse intersects its own viewport and not far viewports",
    ellipseIntersectsRect(airportCenter, AIRFIELD.rx, AIRFIELD.ry,
      { x: AIRFIELD.cx - 100, y: -100, width: 200, height: 200 })
    && !ellipseIntersectsRect(airportCenter, AIRFIELD.rx, AIRFIELD.ry,
      { x: 4000, y: 4000, width: 200, height: 200 })
    && airportVisibleInRect({
      x: AIRFIELD.cx - 100, y: -100, width: 200, height: 200,
    })
    && !airportVisibleInRect({ x: 4000, y: 4000, width: 200, height: 200 }));
  check("airfield visibility includes partial edge overlap",
    ellipseIntersectsRect(airportCenter, AIRFIELD.rx, AIRFIELD.ry,
      { x: AIRFIELD.cx + AIRFIELD.rx - 5, y: -5, width: 50, height: 10 })
    && !ellipseIntersectsRect(airportCenter, AIRFIELD.rx, AIRFIELD.ry,
      { x: AIRFIELD.cx + AIRFIELD.rx + 5, y: -5, width: 50, height: 10 }));

  const scale = 0.5;
  const sx = (y: number): number => 100 - y * scale;
  const sy = (x: number): number => 100 - x * scale;
  const { ctx, ops, text } = fakeCtx();
  drawAirportOnMap(ctx, sx, sy, scale);
  const ellipseOp = ops.find((op) => op.name === "ellipse");
  const rectOps = ops.filter((op) => op.name === "rect");
  const lineOps = ops.filter((op) => op.name === "lineTo");
  check("airport drawing renders airfield ellipse, paved rects, runway and thresholds",
    ellipseOp !== undefined
    && ellipseOp.args[0] === sx(0)
    && ellipseOp.args[1] === sy(AIRFIELD.cx)
    && Math.abs((ellipseOp.args[2] as number) - AIRFIELD.ry * scale) < 1e-9
    && Math.abs((ellipseOp.args[3] as number) - AIRFIELD.rx * scale) < 1e-9
    && rectOps.length >= 5
    && lineOps.length >= 3
    && text.includes("AIRFIELD")
    && ops.some((op) => op.name === "setLineDash"
      && (op.args[0] as number[]).length > 0));
  check("airport drawing uses the shared RUNWAY geometry",
    rectOps.some((op) => {
      const [x, y, w, h] = op.args as number[];
      return Math.abs((x as number) - sx(RUNWAY.half)) < 1e-9
        && Math.abs((y as number) - sy(RUNWAY.far)) < 1e-9
        && Math.abs((w as number) - (sx(-RUNWAY.half) - sx(RUNWAY.half))) < 1e-9
        && Math.abs((h as number) - (sy(RUNWAY.near) - sy(RUNWAY.far))) < 1e-9;
    }));
}

section("T39 airport and aircraft edge diamonds are independent");
{
  const width = 200;
  const height = 200;
  const scale = 1.0;
  const project = (cameraX: number, cameraY: number) => ({
    sx: (y: number): number => width / 2 - (y - cameraY) * scale,
    sy: (x: number): number => height / 2 - (x - cameraX) * scale,
  });

  // Airport off-screen, aircraft inside the viewport.
  {
    const camX = 4000;
    const camY = 4000;
    const p = project(camX, camY);
    const { ctx, ops, text } = fakeCtx();
    drawMapIndicatorsForTest(ctx, width, height, p, scale, camX, camY,
      { x: camX, y: camY });
    check("off-screen airport draws only its amber AP diamond",
      text.includes(AIRPORT_INDICATOR_LABEL)
      && !text.includes(AIRCRAFT_INDICATOR_LABEL)
      && ops.some((op) => op.name === "fillText"
        && op.args[0] === AIRPORT_INDICATOR_LABEL)
      && String(AIRPORT_INDICATOR_COLOR)
        !== String(AIRCRAFT_INDICATOR_COLOR));
  }

  // Airport visible, aircraft off-screen.
  {
    const camX = AIRFIELD.cx;
    const camY = 0;
    const p = project(camX, camY);
    const { ctx, text } = fakeCtx();
    drawMapIndicators(ctx, {
      width, height, sx: p.sx, sy: p.sy, scale,
      cameraX: camX, cameraY: camY,
      aircraft: { x: camX + 2000, y: camY },
    });
    check("visible airport has no diamond; off-screen aircraft draws AC",
      !text.includes(AIRPORT_INDICATOR_LABEL)
      && text.includes(AIRCRAFT_INDICATOR_LABEL));
  }

  // Both off-screen in different directions.
  {
    const camX = 4000;
    const camY = 4000;
    const p = project(camX, camY);
    const { ctx, text } = fakeCtx();
    drawMapIndicators(ctx, {
      width, height, sx: p.sx, sy: p.sy, scale,
      cameraX: camX, cameraY: camY,
      aircraft: { x: 6000, y: 6000 },
    });
    check("both off-screen targets draw separate diamonds",
      text.includes(AIRPORT_INDICATOR_LABEL)
      && text.includes(AIRCRAFT_INDICATOR_LABEL));
  }

  // Both in view: no diamonds.
  {
    const camX = AIRFIELD.cx;
    const camY = 0;
    const p = project(camX, camY);
    const { ctx, text } = fakeCtx();
    drawMapIndicators(ctx, {
      width, height, sx: p.sx, sy: p.sy, scale,
      cameraX: camX, cameraY: camY,
      aircraft: { x: camX, y: camY },
    });
    check("targets in view draw no edge diamonds",
      text.length === 0);
  }

  // Diamond geometry fits inside the inset and is a diamond.
  {
    const { ctx, ops } = fakeCtx();
    drawEdgeDiamond(ctx, { x: 50, y: 60 }, "#ff0000", "AP");
    const move = ops.find((op) => op.name === "moveTo")!;
    const line = ops.filter((op) => op.name === "lineTo");
    check("edge diamond is a four-point diamond with label",
      move !== undefined && line.length === 3
      && ops.some((op) => op.name === "closePath")
      && ops.some((op) => op.name === "fillText"
        && op.args[0] === "AP"));
  }
}

section("T39 map overlay wiring");
{
  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("drawSky draws airport before trails and indicators after",
    mainSource.includes("drawAirportOnMap(ctx, sx, sy, scale);")
    && mainSource.includes("drawMapIndicators(ctx, {")
    && mainSource.indexOf("drawAirportOnMap(ctx, sx, sy, scale);")
      < mainSource.indexOf("drawWavesSky(ctx, sx, sy, state.waves);")
    && mainSource.indexOf("drawMapIndicators(ctx, {")
      > mainSource.indexOf("drawSchoolSky(ctx, sx, sy);"));
}

function drawMapIndicatorsForTest(
  ctx: CanvasRenderingContext2D,
  width: number, height: number,
  p: { sx: (y: number) => number; sy: (x: number) => number },
  scale: number, cameraX: number, cameraY: number,
  aircraft: { x: number; y: number },
): void {
  drawMapIndicators(ctx, {
    width, height, sx: p.sx, sy: p.sy, scale,
    cameraX, cameraY, aircraft,
  });
}

finish("map-indicators.test");
