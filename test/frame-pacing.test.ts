/**
 * T20 — FPS cap control + frame pacing: pure pacing helper tests, exact
 * option-list / accessibility assertions, and main-loop wiring checks.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  FRAME_PACING_TOLERANCE_MS, MAX_CATCH_UP_WALL_SECONDS,
  MAX_PHYSICS_STEPS_PER_FRAME, advancePhysics, frameIntervalMs,
  nextFrameDue, simulationWallSeconds,
} from "../src/app/frame-pacing.js";
import {
  FPS_OPTIONS, RENDER_STATE, parseFpsCap,
} from "../src/app/render-state.js";

section("FPS pacing helpers");
{
  check("FPS options are exactly Off/10/15/20/25/30/40/50/60/100/120",
    FPS_OPTIONS.join(",") === "0,10,15,20,25,30,40,50,60,100,120"
    && RENDER_STATE.fpsCap === 100
    && parseFpsCap("0") === 0
    && parseFpsCap("60") === 60
    && parseFpsCap("7") === 0
    && parseFpsCap(null) === 0);
  check("Off is uncapped and caps map to 1000/cap ms",
    frameIntervalMs(0) === 0
    && Math.abs(frameIntervalMs(10) - 100) < 1e-9
    && Math.abs(frameIntervalMs(30) - 1000 / 30) < 1e-9
    && Math.abs(frameIntervalMs(60) - 1000 / 60) < 1e-9);
  check("nextFrameDue respects the cap interval and Off always runs",
    nextFrameDue(1000, null, 0)
    && nextFrameDue(1016, 1000, 0)
    && nextFrameDue(1000, null, 10)
    && !nextFrameDue(1098, 1000, 10)
    && nextFrameDue(1100, 1000, 10)
    && !nextFrameDue(1032, 1000, 30)
    && nextFrameDue(1033.4, 1000, 30)
    && !nextFrameDue(1015.6, 1000, 60)
    && nextFrameDue(1016.7, 1000, 60)
    && FRAME_PACING_TOLERANCE_MS > 0);
  check("simulation wall time is real elapsed, capped against stalls",
    Math.abs(simulationWallSeconds(1100, 1000) - 0.1) < 1e-12
    && Math.abs(simulationWallSeconds(1066.6667, 1000) - 0.0666667) < 1e-6
    && simulationWallSeconds(11000, 1000) === MAX_CATCH_UP_WALL_SECONDS
    && simulationWallSeconds(500, 1000) === 0
    && simulationWallSeconds(1000, null) === 0);
  check("low FPS advances real-time fixed physics steps",
    advancePhysics(0.1, 1, 0, 0.01).steps === 10
    && advancePhysics(0.0666667, 1, 0, 0.01).steps === 6);
  {
    let acc = 0;
    let total = 0;
    for (let i = 0; i < 15; i++) {
      const next = advancePhysics(1 / 15, 1, acc, 0.01);
      acc = next.accumulator;
      total += next.steps;
    }
    check("15 FPS stays real-time over one second (100 physics ticks)",
      total === 100);
  }
  {
    const capped = advancePhysics(10, 10, 0, 0.01);
    check("catch-up step cap is 100 steps (1 simulated second) and drops backlog",
      MAX_PHYSICS_STEPS_PER_FRAME === 100
      && capped.steps === 100
      && capped.accumulator === 0
      && advancePhysics(1.01, 1, 0, 0.01).steps === 100
      && advancePhysics(1.01, 1, 0, 0.01).accumulator === 0);
  }
}

section("FPS control DOM and main-loop wiring");
{
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const capSelect = /<select id="fpsCap"[^>]*>([\s\S]*?)<\/select>/
    .exec(html)?.[1] ?? "";
  const optionPairs = [...capSelect.matchAll(
    /<option value="(\d+)"([^>]*)>([^<]+)<\/option>/g)]
    .map((m) => [m[1], m[3]] as const);
  check("toolbar FPS control has exactly the required options, default 100",
    optionPairs.length === 11
    && optionPairs.map((p) => p[0]).join(",") === "0,10,15,20,25,30,40,50,60,100,120"
    && optionPairs.map((p) => p[1]).join(",") ===
      "Off,10,15,20,25,30,40,50,60,100,120"
    && optionPairs[0]![1] === "Off"
    && /<option value="100" selected>100<\/option>/.test(capSelect));
  check("FPS control is labelled/accessible and mirrored in fullscreen",
    /<label[^>]*aria-label="FPS cap"[^>]*>FPS/.test(html)
    && html.includes('id="fpsCap" aria-label="FPS cap"')
    && html.includes('id="fullscreenFps" aria-label="FPS cap"')
    && main.includes("fps.innerHTML = els.fpsCap.innerHTML")
    && main.includes("applyFpsCap(fps.value)")
    && main.includes("RENDER_STATE.fpsCap = cap"));
  check("main capped loop uses setInterval + prepareNextFrame and renders snapshots only",
    main.includes("setInterval(() => prepareNextFrame(renderFrame), 1000 / RENDER_STATE.fpsCap)")
    && main.includes("function prepareNextFrame(f: (ts: number) => void): void")
    && main.includes("function renderFrame(_ts: number): void")
    && main.includes("state.physics?.consumeSnapshot()")
    && main.includes("prepareNextFrame(renderFrame);")
    && main.includes("clearInterval(frameIntervalId)")
    && main.includes("rafPending")
    && main.includes("function resetFrameClock()")
    && main.includes('document.addEventListener("visibilitychange"')
    && main.includes("resetFrameClock();")
    && !main.includes("doPhysics")
    && !main.includes("advancePhysics")
    && !main.includes("simulationWallSeconds")
    && !main.includes("nextFrameDue")
    && !main.includes("Math.min(0.05"));
}

finish("frame-pacing.test");
