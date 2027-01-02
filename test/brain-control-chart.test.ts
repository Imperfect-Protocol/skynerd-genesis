/**
 * AI State control charts: both hands are sampled at the simulator's
 * 20 ms cadence, and each of the four faces keeps one vertex per frame.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  AOA_SURFACES, CONTROL_CHANNELS, ControlTrace, TRACE_CAPACITY,
  TRACE_SECONDS_PER_TICK, channelFraction,
} from "../src/app/control-trace.js";
import {
  AOA_CHART_RANGE_DEG, AOA_FACE_HEIGHT, AOA_FACES, AOA_FLAP_COLOR_FACTOR,
  AOA_FLAP_LINE_WIDTH, AOA_SECTION_HEADER, AOA_WING_COLOR_FACTOR,
  AOA_WING_LINE_WIDTH, BAND_ALPHA, CHART_SAMPLE_SPACING,
  FRAME_RENDER_CHART_MAX_MS, FRAME_RENDER_COLOR, FRAME_RENDER_FACE_HEIGHT,
  FRAME_RENDER_TIME_LABEL, FRAME_SLEEP_COLOR, PERFORMANCE_SECTION_HEADER,
  allControlChartFaces,
  aoaChartRangeDeg, controlChartContentWidth, controlChartFace,
  frameTimingChartFace,
} from "../src/app/control-chart.js";
import {
  FRAME_TIMING_CAPACITY, FrameTimingTrace,
} from "../src/app/frame-timing.js";
import { FlightSchoolShow } from "../src/app/school-show.js";

section("the control trace is a 10 ms, four-channel history");
{
  check("the four chart faces have the requested names and channel order",
    CONTROL_CHANNELS.map((entry) => entry.label).join("|")
      === "Steering X|Steering Y|Rudder|Throttle"
    && CONTROL_CHANNELS.every((entry, index) => entry.channel === index));
  check("one trace frame represents exactly 10 ms",
    TRACE_SECONDS_PER_TICK === 0.01);

  const trace = new ControlTrace(3);
  trace.sample(1, [0.0, 0.1, -0.1, 0.8], [0.1, 0.0, 0.1, 0.7]);
  trace.sample(2, [0.1, 0.1, 0.0, 0.8], [0.0, 0.1, 0.0, 0.8]);
  trace.sample(3, [0.2, 0.2, 0.1, 0.9], [0.1, 0.1, 0.1, 0.8]);
  trace.sample(4, [0.3, 0.2, 0.2, 1.0], [0.2, 0.2, 0.0, 0.9]);
  check("the trace is a bounded ring of whole 10 ms frames",
    trace.frames.length === 3 && trace.frames[0].tick === 2
    && trace.frames[2].tick === 4
    && trace.seconds === 3 * TRACE_SECONDS_PER_TICK
    && trace.frames.every((frame) => frame.instructor.length === 4
      && frame.ai.length === 4));
  check("the default history holds six seconds at 100 Hz",
    TRACE_CAPACITY === 600);
}

section("each chart face uses every frame and a 25% inter-line band");
{
  const trace = new ControlTrace();
  trace.sample(1, [-0.35, -0.35, -0.35, 0.0], [0.35, 0.35, 0.35, 1.0]);
  trace.sample(2, [0.35, 0.35, 0.35, 1.0], [-0.35, -0.35, -0.35, 0.0]);
  const face = controlChartFace(trace, 0, 200, 40, "Steering X");
  check("both lines have one vertex per 10 ms sample, exactly 1 px apart",
    face.instructor.length === 2 && face.ai.length === 2
    && CHART_SAMPLE_SPACING === 1.0
    && face.instructor[0].x === 0 && face.instructor[1].x === 1.0
    && face.ai[0].x === 0 && face.ai[1].x === 1.0
    && controlChartContentWidth(trace, 1.0) === 2.0);
  check("the band closes instructor-forward and AI-backward",
    face.band.length === 4
    && face.band[0] === face.instructor[0]
    && face.band[1] === face.instructor[1]
    && face.band[2] === face.ai[1]
    && face.band[3] === face.ai[0]);
  check("Steering X inverts vertically: left is up, right is down",
    face.instructor[0].y === 0 && face.instructor[1].y === 40
    && face.ai[0].y === 40 && face.ai[1].y === 0
    && channelFraction(3, 0.5) === 0.5);
  const rudder = controlChartFace(trace, 2, 200, 40, "Rudder");
  check("Rudder inverts vertically: left is up, right is down",
    rudder.instructor[0].y === 0 && rudder.instructor[1].y === 40);
  check("the translucent area between the lines is 25% filled",
    BAND_ALPHA === 0.25);
  const faces = allControlChartFaces(trace, 200, 40);
  check("the renderer builds all four independent faces",
    faces.length === 4
    && faces.every((entry, index) =>
      entry.label === CONTROL_CHANNELS[index].label
      && entry.instructor.length === trace.frames.length
      && entry.ai.length === trace.frames.length));
}

section("FlightSchoolShow records live instructor and AI samples");
{
  const show = FlightSchoolShow.withFreshPolicy();
  for (let tick = 0; tick < 25; tick++) {
    show.step();
  }
  const frames = show.controlTrace.frames;
  check("the live chart has one frame per simulation tick",
    frames.length === 25
    && frames.every((frame, index) => frame.tick === index + 1));
  check("both live lines contain finite four-lever samples",
    frames.every((frame) =>
      [...frame.instructor, ...frame.ai].every((value) =>
        Number.isFinite(value))));
  const last = frames[frames.length - 1];
  check("the AI line is the active AI controls (finite and bounded)",
    last !== undefined
    && last.ai.every((value, index) =>
      Number.isFinite(value) && value >= -0.35 && value <= 1.0));
  check("every live frame carries a local AoA for each lifting surface",
    frames.every((frame) => AOA_SURFACES.every((surface) =>
      Number.isFinite(frame.surfaceAoA[surface.name])))
    && AOA_SURFACES.length === 10
    && AOA_SURFACES.some((surface) => surface.name === "left_flap")
    && AOA_SURFACES.some((surface) => surface.name === "right_flap"));
  check("the AoA section sits after Throttle with paired surface faces",
    AOA_SECTION_HEADER === "SURFACE AoA (deg)"
    && AOA_FACE_HEIGHT > 0
    && AOA_FACES.length === 4
    && AOA_FACES.map((face) => face.series.map((s) => s.name).join("+"))
      .join("|") === "left_wing+left_flap+left_aileron"
        + "|right_wing+right_flap+right_aileron"
        + "|stabilizer+elevator|fin+rudder"
    && AOA_FACES[0]!.series[0]!.darker === true
    && AOA_FACES[1]!.series[0]!.darker === true
    && AOA_FACES[3]!.series[0]!.darker === true
    && AOA_FACES[0]!.series[1]!.flap === true
    && AOA_FACES[1]!.series[1]!.flap === true
    && AOA_FACES[0]!.series[2]!.flap !== true
    && AOA_CHART_RANGE_DEG === 20
    && aoaChartRangeDeg(show.controlTrace) === 20
    && aoaChartRangeDeg(new ControlTrace()) === 20);
  check("wing flaps plot deeper and stronger than their parent wings",
    AOA_FLAP_COLOR_FACTOR < AOA_WING_COLOR_FACTOR
    && AOA_FLAP_LINE_WIDTH > AOA_WING_LINE_WIDTH);
  show.flyLesson("level_cruise");
  check("a new attempt starts a fresh 10 ms trace",
    show.controlTrace.frames.length === 0);
}

section("Performance section: frame render time and sleep time");
{
  const trace = new FrameTimingTrace(3);
  trace.sample(2, 14);
  trace.sample(4, 10);
  trace.sample(6, 8);
  trace.sample(-1, Number.NaN);
  check("FrameTimingTrace keeps a bounded rolling history and clamps samples",
    FRAME_TIMING_CAPACITY === 600
    && trace.samples.length === 3
    && trace.samples[0]!.renderMs === 4
    && trace.samples[1]!.renderMs === 6
    && trace.samples[2]!.renderMs === 0
    && trace.samples[2]!.sleepMs === 0);
  const face = frameTimingChartFace(trace.samples, 44, 0, 2);
  const high = frameTimingChartFace(
    [{ renderMs: 40, sleepMs: 20, errorCount: 0 }], 44);
  check("Performance plot maps render and sleep milliseconds on fixed 0..20 ms scale",
    PERFORMANCE_SECTION_HEADER === "Performance"
    && FRAME_RENDER_TIME_LABEL === "Frame Render Time"
    && FRAME_RENDER_FACE_HEIGHT > 0
    && FRAME_RENDER_CHART_MAX_MS === 20
    && (FRAME_RENDER_COLOR as string) !== (FRAME_SLEEP_COLOR as string)
    && face.render.length === 3 && face.sleep.length === 3
    && face.maxMs === 20
    && face.render[0]!.x === 0 && face.render[1]!.x === 1
    && face.sleep[0]!.y < face.render[0]!.y
    && face.latestRenderMs === 0 && face.latestSleepMs === 0
    && high.render[0]!.y === 0
    && Math.abs(high.sleep[0]!.y - 0) < 1e-9);
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("main records frame render/sleep timing and passes it to the plots",
    main.includes("const frameTiming = new FrameTimingTrace()")
    && main.includes("const startTime = performance.now()")
    && main.includes("const endTime = performance.now()")
    && main.includes("const frameRenderTime = endTime - startTime")
    && main.includes("const targetRenderTime = RENDER_STATE.fpsCap > 0")
    && main.includes("const sleepTime = targetRenderTime > 0")
    && main.includes("Math.max(0, targetRenderTime - frameRenderTime)")
    && main.includes("state.physics?.physicsErrorCount ?? 0")
    && main.includes("frameTiming.sample(frameRenderTime, sleepTime, physicsErrorCount)")
    && main.includes("function renderFrame(_ts: number): void")
    && (main.match(/drawControlCharts\(els\.aiControlsChart, trace, frameTiming,\s*plotVisibility\)/g)
      ?? []).length >= 2);
}

section("takeoff AI line tracks the instructor Steering Y");
{
  const show = FlightSchoolShow.withFreshPolicy();
  show.flyLesson("takeoff");
  // Default seating is PIC AI + Second Seat Instructor: compare the AI's
  // Steering Y against the instructor reference across the whole takeoff.
  const thresholdRad = 0.1;
  let errorSamples = 0;
  let frames = 0;
  let ticks = 0;
  while (ticks < 20000) {
    show.step();
    ticks += 1;
    const trace = show.controlTrace.frames;
    if (trace.length > 0) {
      const last = trace[trace.length - 1];
      if (Math.abs(last.ai[1] - last.instructor[1]) > thresholdRad) {
        errorSamples += 1;
      }
      frames += 1;
    }
    if (show.moment.finished) {
      break;
    }
  }
  check("takeoff finishes with few Steering Y samples beyond threshold",
    show.moment.finished && frames > 5000
    && errorSamples / frames < 0.05);
}

finish("brain-control-chart.test");
