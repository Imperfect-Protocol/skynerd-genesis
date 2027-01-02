/**
 * T40 — plots section visibility menu, visible-only chart layout and the
 * Performance Errors face fed by physics max-iteration overruns.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import { CONTROL_CHANNELS } from "../src/app/control-trace.js";
import {
  AOA_FACE_HEIGHT, AOA_FACES, CHART_FACE_GAP, CHART_FACE_HEIGHT,
  CHART_GROUP_GAP, CHART_GROUP_HEADER_HEIGHT, CHART_SECTION_GAP,
  ERRORS_COLOR, ERRORS_FACE_HEIGHT, ERRORS_LABEL,
  FRAME_RENDER_FACE_HEIGHT, LSYSTEMS_PUMP_COLOR,
  LSYSTEMS_RENDER_TIME_LABEL, PHYSICS_RENDER_TIME_LABEL,
  PLOT_SECTION_CONTROL_TRACE,
  PLOT_SECTION_OPTIONS, PLOT_SECTION_PERFORMANCE,
  PLOT_SECTION_SURFACE_AOA, PLOT_TENSOR_ORDER, TENSOR_FACE_HEIGHT,
  WATER_PUMP_COLOR, WATER_RENDER_TIME_LABEL, WORKER_PUMP_FACE_HEIGHT,
  errorChartFace, isPlotSectionVisible, plotChartLayout,
  plotSelectionState, setAllPlotSections, tensorPlotSectionId,
  workerPumpChartFace,
} from "../src/app/control-chart.js";
import {
  FRAME_TIMING_CAPACITY, FrameTimingTrace,
} from "../src/app/frame-timing.js";
import {
  MAX_PHYSICS_STEPS_PER_FRAME, advancePhysics,
} from "../src/app/frame-pacing.js";
import {
  SNAPSHOT_FLOATS, emptySnapshot, readSnapshot, writeSnapshot,
} from "../src/app/physics-snapshot.js";

section("T40 plots section options and visible-only layout");
{
  const labels = PLOT_SECTION_OPTIONS.map((section) => section.label);
  const ids = PLOT_SECTION_OPTIONS.map((section) => section.id);
  check("plot section menu has Performance, Control Trace, Surface AoA and 9 tensors",
    labels.join("|") === "Performance|Control Trace|Surface AoA|"
      + "InertialTensor|NavigationTensor|InteroceptiveTensor|ControlsTensor|"
      + "TemporalTensor|ManoeuvreTensor|SkillsTensor|IntuitionTensor|"
      + "ExecutiveTensor"
    && ids[0] === PLOT_SECTION_PERFORMANCE
    && ids[1] === PLOT_SECTION_CONTROL_TRACE
    && ids[2] === PLOT_SECTION_SURFACE_AOA
    && ids.includes(tensorPlotSectionId("InertialTensor"))
    && ids.includes(tensorPlotSectionId("ExecutiveTensor"))
    && PLOT_TENSOR_ORDER.length === 9);
  check("visibility defaults to all visible and false hides a section",
    isPlotSectionVisible(null, PLOT_SECTION_PERFORMANCE)
    && isPlotSectionVisible({}, tensorPlotSectionId("SkillsTensor"))
    && !isPlotSectionVisible(
      { [PLOT_SECTION_CONTROL_TRACE]: false }, PLOT_SECTION_CONTROL_TRACE));
  const allSelected = plotSelectionState(null);
  const someSelected = plotSelectionState({
    [PLOT_SECTION_CONTROL_TRACE]: false,
  });
  const noneSelected = plotSelectionState(setAllPlotSections(false));
  const overriddenAll = plotSelectionState(setAllPlotSections(true));
  check("Select All is checked for all, indeterminate for some and toggles all/none",
    allSelected.checked && !allSelected.indeterminate
    && !someSelected.checked && someSelected.indeterminate
    && !noneSelected.checked && !noneSelected.indeterminate
    && overriddenAll.checked && !overriddenAll.indeterminate
    && PLOT_SECTION_OPTIONS.every((section) =>
      isPlotSectionVisible(setAllPlotSections(true), section.id))
    && PLOT_SECTION_OPTIONS.every((section) =>
      !isPlotSectionVisible(setAllPlotSections(false), section.id)));

  const performanceBlock = CHART_GROUP_HEADER_HEIGHT
    + FRAME_RENDER_FACE_HEIGHT + CHART_FACE_GAP
    + WORKER_PUMP_FACE_HEIGHT + CHART_FACE_GAP
    + WORKER_PUMP_FACE_HEIGHT + CHART_FACE_GAP
    + WORKER_PUMP_FACE_HEIGHT + CHART_FACE_GAP
    + WORKER_PUMP_FACE_HEIGHT + CHART_FACE_GAP + ERRORS_FACE_HEIGHT;
  const allVisible = plotChartLayout(null, PLOT_TENSOR_ORDER);
  check("default layout places all sections in order with positive height",
    allVisible.performanceTop === 0
    && allVisible.controlTop === performanceBlock + CHART_SECTION_GAP
    && allVisible.aoaTop !== null && allVisible.controlTop !== null
    && allVisible.aoaTop > allVisible.controlTop
    && allVisible.tensorTops.length === 9
    && allVisible.tensorTops[0]!.id === "InertialTensor"
    && allVisible.height > allVisible.tensorTops[8]!.top);

  const hiddenPerformance = plotChartLayout({
    [PLOT_SECTION_PERFORMANCE]: false,
  }, PLOT_TENSOR_ORDER);
  check("hiding Performance reserves no space and shifts later sections up",
    hiddenPerformance.performanceTop === null
    && hiddenPerformance.controlTop === 0
    && hiddenPerformance.height
      === allVisible.height - performanceBlock - CHART_SECTION_GAP);

  const hiddenControl = plotChartLayout({
    [PLOT_SECTION_CONTROL_TRACE]: false,
  }, PLOT_TENSOR_ORDER);
  const controlBlock = CHART_GROUP_HEADER_HEIGHT
    + CHART_FACE_HEIGHT * CONTROL_CHANNELS.length
    + CHART_FACE_GAP * (CONTROL_CHANNELS.length - 1);
  check("hiding Control Trace removes its faces and gap",
    hiddenControl.controlTop === null
    && hiddenControl.aoaTop === performanceBlock + CHART_SECTION_GAP
    && hiddenControl.height
      === allVisible.height - controlBlock - CHART_SECTION_GAP);

  const hiddenAoa = plotChartLayout({
    [PLOT_SECTION_SURFACE_AOA]: false,
  }, PLOT_TENSOR_ORDER);
  const aoaBlock = CHART_GROUP_HEADER_HEIGHT
    + AOA_FACES.length * AOA_FACE_HEIGHT
    + Math.max(0, AOA_FACES.length - 1) * CHART_FACE_GAP;
  check("hiding Surface AoA removes its faces and gap",
    hiddenAoa.aoaTop === null
    && hiddenAoa.height === allVisible.height - aoaBlock - CHART_SECTION_GAP);

  const hiddenTensor = plotChartLayout({
    [tensorPlotSectionId("InertialTensor")]: false,
  }, PLOT_TENSOR_ORDER);
  const firstGroupHeight = CHART_GROUP_HEADER_HEIGHT
    + (allVisible.tensorTops[0] !== undefined
      ? (allVisible.tensorTops[1]!.top - allVisible.tensorTops[0]!.top)
        - CHART_GROUP_GAP : 0);
  check("hiding a tensor group removes its block and closes the gap",
    hiddenTensor.tensorTops.every((entry) => entry.id !== "InertialTensor")
    && hiddenTensor.tensorTops.length === 8
    && hiddenTensor.height < allVisible.height
    && hiddenTensor.tensorTops[0]!.id === "NavigationTensor"
    && firstGroupHeight > 0);

  const noneVisible = plotChartLayout(Object.fromEntries(
    PLOT_SECTION_OPTIONS.map((entry) => [entry.id, false])),
    PLOT_TENSOR_ORDER);
  check("hiding every section collapses the chart to zero height",
    noneVisible.performanceTop === null
    && noneVisible.controlTop === null
    && noneVisible.aoaTop === null
    && noneVisible.tensorTops.length === 0
    && noneVisible.height === 0);
}

section("T40 Errors face and frame timing history");
{
  const height = 36;
  const zero = errorChartFace([
    { renderMs: 1, sleepMs: 1, errorCount: 0 },
    { renderMs: 1, sleepMs: 1, errorCount: 0 },
    { renderMs: 1, sleepMs: 1, errorCount: 0 },
  ], height);
  check("Errors plot is a flat line at 0 when no physics errors occurred",
    ERRORS_LABEL === "Errors"
    && ERRORS_FACE_HEIGHT === height
    && (ERRORS_COLOR as string) !== "#57d9a3"
    && zero.points.length === 3
    && zero.points.every((point) => point.y === height)
    && zero.maxCount === 1
    && zero.latestCount === 0);
  const rising = errorChartFace([
    { renderMs: 1, sleepMs: 1, errorCount: 0 },
    { renderMs: 1, sleepMs: 1, errorCount: 2 },
    { renderMs: 1, sleepMs: 1, errorCount: 1 },
  ], height);
  const pumpSamples = [
    { renderMs: 1, sleepMs: 1, errorCount: 0,
      physicsPumpMs: 2, waterPumpMs: 4, lsystemsPumpMs: 6 },
    { renderMs: 1, sleepMs: 1, errorCount: 0,
      physicsPumpMs: 8, waterPumpMs: 12, lsystemsPumpMs: 16 },
  ];
  const physicsFace = workerPumpChartFace(pumpSamples, 36, "physics");
  const waterFace = workerPumpChartFace(pumpSamples, 36, "water");
  const lsystemsFace = workerPumpChartFace(pumpSamples, 36, "lsystems");
  check("Physics/Water/L-systems pump faces map per-tick ms and labels exist",
    PHYSICS_RENDER_TIME_LABEL === "Physics Render Time"
    && WATER_RENDER_TIME_LABEL === "Water Render Time"
    && LSYSTEMS_RENDER_TIME_LABEL === "L-systems Render Time"
    && WORKER_PUMP_FACE_HEIGHT > 0
    && physicsFace.points.length === 2
    && waterFace.points.length === 2
    && lsystemsFace.points.length === 2
    && physicsFace.maxMs === 20
    && physicsFace.points[0]!.y > physicsFace.points[1]!.y
    && waterFace.points[0]!.y > waterFace.points[1]!.y
    && lsystemsFace.points[0]!.y > lsystemsFace.points[1]!.y
    && physicsFace.latestMs === 8
    && waterFace.latestMs === 12
    && lsystemsFace.latestMs === 16
    && (LSYSTEMS_PUMP_COLOR as string) !== (WATER_PUMP_COLOR as string));

  check("Errors plot scales 0..max count and reports the latest count",
    rising.points.length === 3
    && rising.points[0]!.y === height
    && rising.points[1]!.y === 0
    && rising.points[2]!.y === height / 2
    && rising.points[2]!.x === 2
    && rising.maxCount === 2
    && rising.latestCount === 1);

  const trace = new FrameTimingTrace(3);
  trace.sample(2, 14);
  trace.sample(4, 10, 3);
  trace.sample(6, 8, 2);
  trace.sample(-1, Number.NaN, -5);
  check("FrameTimingTrace records per-frame error counts with clamping",
    FRAME_TIMING_CAPACITY === 600
    && trace.samples.length === 3
    && trace.samples[0]!.errorCount === 3
    && trace.samples[1]!.errorCount === 2
    && trace.samples[2]!.errorCount === 0);
}

section("T40 physics overrun count propagation");
{
  const capped = advancePhysics(10, 10, 0, 0.01);
  const normal = advancePhysics(0.1, 1, 0, 0.01);
  const justOver = advancePhysics(1.01, 1, 0, 0.01);
  check("advancePhysics reports overrun and dropped steps at the 100-step cap",
    MAX_PHYSICS_STEPS_PER_FRAME === 100
    && capped.steps === 100 && capped.accumulator === 0
    && capped.overrun === true && capped.droppedSteps === 9900
    && normal.steps === 10 && normal.overrun === false
    && normal.droppedSteps === 0
    && justOver.overrun === true && justOver.droppedSteps === 1);

  const snapshot = emptySnapshot();
  snapshot.physicsErrorCount = 7;
  snapshot.physicsPumpMs = 1.25;
  const f64 = new Float64Array(SNAPSHOT_FLOATS);
  writeSnapshot(f64, snapshot);
  const read = readSnapshot(f64, 12, 34);
  check("snapshot ring carries physicsErrorCount and pump time to the render thread",
    emptySnapshot().physicsErrorCount === 0
    && emptySnapshot().physicsPumpMs === 0
    && read.physicsErrorCount === 7
    && read.physicsPumpMs === 1.25
    && read.tick === 12 && read.timeMs === 34);
  const worker = readFileSync(
    new URL("../../src/app/physics-worker.ts", import.meta.url).pathname,
    "utf8");
  const client = readFileSync(
    new URL("../../src/app/physics-client.ts", import.meta.url).pathname,
    "utf8");
  check("worker increments monotonic physicsErrorCount on overrun and pump error",
    worker.includes("let physicsErrorCount = 0")
    && worker.includes("if (advance.overrun)")
    && worker.includes("physicsErrorCount += 1")
    && worker.includes("out.physicsErrorCount = physicsErrorCount")
    && worker.includes("Physics Thread pump failed")
    && client.includes("get physicsErrorCount(): number")
    && client.includes("this.lastSnapshot?.physicsErrorCount ?? 0"));
  check("Physics Thread measures pump duration and publishes it in the ring",
    worker.includes("let physicsPumpMs = 0")
    && worker.includes("const pumpStart = pumpNowMs()")
    && worker.includes("physicsPumpMs = Math.max(0, pumpNowMs() - pumpStart)")
    && worker.includes("out.physicsPumpMs = physicsPumpMs")
    && client.includes("get physicsPumpMs(): number")
    && client.includes("this.lastSnapshot?.physicsPumpMs ?? 0"));
  const lsystemsWorker = readFileSync(
    new URL("../../src/app/lsystems-worker.ts", import.meta.url).pathname,
    "utf8");
  const lsystemsClient = readFileSync(
    new URL("../../src/app/lsystems-client.ts", import.meta.url).pathname,
    "utf8");
  const frameTimingSource = readFileSync(
    new URL("../../src/app/frame-timing.ts", import.meta.url).pathname,
    "utf8");
  const mainSource = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("L-Systems Worker measures generate time and feeds the chart",
    lsystemsWorker.includes("const start = pumpNowMs()")
    && lsystemsWorker.includes("const renderMs = Math.max(0, pumpNowMs() - start)")
    && lsystemsWorker.includes("renderMs,")
    && lsystemsClient.includes("get renderMs(): number")
    && lsystemsClient.includes("this.lastRenderMs = Number.isFinite(message.renderMs)")
    && frameTimingSource.includes("lsystemsPumpMs?: number")
    && frameTimingSource.includes("lsystemsPumpMs: this.lsystemsPumpMs")
    && mainSource.includes("lsystems?.renderMs ?? 0"));
}

section("T40 plots menu DOM, styles and main wiring");
{
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const chart = readFileSync(
    new URL("../../src/app/control-chart.ts", import.meta.url).pathname,
    "utf8");
  const leftStart = html.indexOf('<aside id="leftPanel"');
  const leftEnd = html.indexOf('<div id="leftGrip"');
  const leftPanel = html.slice(leftStart, leftEnd);
  check("plots panel has a right-pointing triangle button and hidden checkbox menu",
    leftPanel.includes('id="plotsMenuButton"')
    && leftPanel.includes("&#9654;")
    && leftPanel.includes('aria-expanded="false"')
    && leftPanel.includes('id="plotsMenu"')
    && leftPanel.includes('role="menu"')
    && leftPanel.includes(" hidden>")
    && leftPanel.includes('id="plotsSelectAll"')
    && leftPanel.includes(">Select All</label>")
    && leftPanel.indexOf('id="plotsSelectAll"')
      < leftPanel.indexOf('data-plot-section="performance"')
    && PLOT_SECTION_OPTIONS.every((option) =>
      leftPanel.includes(`data-plot-section="${option.id}"`))
    && (leftPanel.match(/data-plot-section=/g) ?? []).length === 12
    && (leftPanel.match(/checked/g) ?? []).length >= 13);
  check("plots menu CSS positions the triangle and fullscreen menu",
    css.includes(".plots-menu-button")
    && css.includes('.plots-menu-button[aria-expanded="true"]')
    && css.includes(".plots-menu[hidden] { display: none; }")
    && css.includes("#app.fullscreen #leftPanel .plots-menu-button")
    && css.includes("#app.fullscreen #leftPanel .plots-menu"));
  check("main wires visibility state, menu open/close and error sampling",
    main.includes("PLOT_SECTION_OPTIONS")
    && main.includes("let plotVisibility: PlotVisibility")
    && main.includes("initPlotsMenu()")
    && main.includes("setPlotsMenuOpen")
    && main.includes("aria-expanded")
    && main.includes("data-plot-section")
    && main.includes("#plotsSelectAll")
    && main.includes("plotSelectionState(plotVisibility)")
    && main.includes("setAllPlotSections(visible)")
    && main.includes("selectAll.indeterminate")
    && main.includes("syncSelectAll()")
    && main.includes('document.addEventListener("pointerdown"')
    && main.includes('event.key === "Escape"')
    && main.includes("state.physics?.physicsErrorCount ?? 0")
    && main.includes("frameTiming.sample(frameRenderTime, sleepTime, physicsErrorCount)")
    && (main.match(/drawControlCharts\(els\.aiControlsChart, trace, frameTiming,\s*plotVisibility\)/g)
      ?? []).length >= 2);
  check("chart layout and drawing honor visibility and the Errors face",
    chart.includes("export function plotChartLayout")
    && chart.includes("export function errorChartFace")
    && chart.includes("isPlotSectionVisible(visibility, tensorPlotSectionId(group.id))")
    && chart.includes("layout.performanceTop")
    && chart.includes("layout.controlTop")
    && chart.includes("layout.aoaTop")
    && chart.includes("layout.tensorTops")
    && chart.includes("export function workerPumpChartFace")
    && chart.includes("PHYSICS_RENDER_TIME_LABEL")
    && chart.includes("WATER_RENDER_TIME_LABEL")
    && chart.includes("LSYSTEMS_RENDER_TIME_LABEL")
    && chart.includes("errorFace = errorChartFace")
    && chart.includes("ERRORS_LABEL")
    && chart.includes("ERRORS_COLOR")
    && chart.includes("errorsTop")
    && chart.includes("errorFace.latestCount"));
}

finish("plots-menu-errors.test");
