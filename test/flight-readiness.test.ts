/**
 * T19: dimmed in-flight readiness overlay (progress/spinner).
 */
import { check, section, finish } from "./harness.js";
import { readFileSync } from "node:fs";
import {
  FLIGHT_LOADING_MIN_VISIBLE_MS, FLIGHT_LOADING_PREPARING_TITLE,
  FLIGHT_LOADING_RENDERING_TITLE, FLIGHT_LOADING_SUBTITLE,
  FLIGHT_LOADING_TIMEOUT_MS, flightReadiness,
} from "../src/app/readiness.js";

const base = {
  gpuAttempted: true,
  gpuReady: false,
  gpuUnavailable: false,
  sidesAttempted: false,
  sidesReady: false,
  sidesUnavailable: false,
  needsSides: true,
  firstFrame: false,
  elapsedMs: 0,
  timeoutMs: FLIGHT_LOADING_TIMEOUT_MS,
};

section("T19 flight readiness state");
{
  const gpuPending = flightReadiness(base);
  check("overlay waits while GPU world is still pending",
    !gpuPending.ready && gpuPending.stage === "gpu"
    && gpuPending.indeterminate && gpuPending.title ===
      FLIGHT_LOADING_RENDERING_TITLE
    && gpuPending.subtitle === FLIGHT_LOADING_SUBTITLE);

  const sidesPending = flightReadiness({
    ...base, gpuReady: true, sidesAttempted: true, firstFrame: true,
  });
  check("overlay waits for side panes when projection needs them",
    !sidesPending.ready && sidesPending.stage === "sides");

  const flatNoSides = flightReadiness({
    ...base, gpuReady: true, needsSides: false, firstFrame: true,
  });
  check("flat projection does not wait for side panes",
    flatNoSides.ready && flatNoSides.stage === "ready"
    && flatNoSides.progress === 1);

  const framePending = flightReadiness({
    ...base, gpuReady: true, sidesAttempted: true, sidesReady: true,
    firstFrame: false,
  });
  check("GPU + side ready still waits for the first in-flight frame",
    !framePending.ready && framePending.stage === "frame");

  const allReady = flightReadiness({
    ...base, gpuReady: true, sidesAttempted: true, sidesReady: true,
    firstFrame: true,
  });
  check("overlay is ready when GPU, side panes and first frame are ready",
    allReady.ready && !allReady.timedOut && allReady.fallback === "none"
    && allReady.progress === 1);

  const cpuPending = flightReadiness({
    ...base, gpuAttempted: true, gpuUnavailable: true, firstFrame: false,
  });
  const cpuReady = flightReadiness({
    ...base, gpuAttempted: true, gpuUnavailable: true, firstFrame: true,
  });
  check("GPU failure/null falls back to CPU after the first frame",
    !cpuPending.ready && cpuPending.fallback === "cpu"
    && cpuReady.ready && cpuReady.stage === "cpu"
    && cpuReady.fallback === "cpu");

  const sideFail = flightReadiness({
    ...base, gpuReady: true, sidesAttempted: true,
    sidesUnavailable: true, firstFrame: true,
  });
  check("side-renderer failure falls back without hanging",
    sideFail.ready && sideFail.fallback === "cpu");

  const timedOut = flightReadiness({
    ...base, gpuReady: false, firstFrame: false,
    elapsedMs: FLIGHT_LOADING_TIMEOUT_MS + 1,
  });
  check("safety timeout always releases the overlay",
    timedOut.ready && timedOut.timedOut && timedOut.fallback === "timeout"
    && timedOut.stage === "timeout" && timedOut.progress === 1);
}

section("T19 overlay DOM, style and wiring");
{
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  check("overlay markup has status semantics, spinner, title, subtitle and progress bar",
    html.includes('id="flightLoading"')
    && html.includes('role="status"')
    && html.includes('aria-live="polite"')
    && html.includes('class="flight-loading-ring"')
    && html.includes("Preparing flight school")
    && html.includes("Rendering the world")
    && html.includes("Preparing terrain, textures and lighting")
    && html.includes('id="flightLoadingProgress"')
    && html.includes('role="progressbar"')
    && html.includes('id="flightLoadingFill"'));
  check("overlay CSS dims/blurs with ring spin, progress, fade and z-index above boot/splash",
    css.includes(".flight-loading {")
    && css.includes("position: fixed")
    && css.includes("inset: 0")
    && css.includes("z-index: 160")
    && css.includes("rgba(4, 7, 11, 0.78)")
    && css.includes("backdrop-filter: blur(8px)")
    && css.includes("width: 42px")
    && css.includes("border-top-color: var(--accent)")
    && css.includes("flight-loading-spin 900ms linear infinite")
    && css.includes(".flight-loading.fading")
    && css.includes("pointer-events: none")
    && css.includes(".flight-loading[hidden]"));
  check("main wires overlay on boot/skip/no-AI entry and hides after readiness",
    main.includes("showFlightLoading()")
    && main.includes("refreshFlightLoading(")
    && main.includes("flightReadiness(")
    && main.includes("FLIGHT_LOADING_TIMEOUT_MS")
    && main.includes("gpuWorldUnavailable")
    && main.includes("sideWorldsReady")
    && main.includes("flightLoadingFirstFrame")
    && main.includes("aria-hidden")
    && main.includes("setTimeout"));
  check("overlay stays visible on top of fading splash and Train Done rebuild",
    FLIGHT_LOADING_MIN_VISIBLE_MS > 0
    && main.includes("FLIGHT_LOADING_MIN_VISIBLE_MS")
    && main.includes("splashDismissed")
    && main.includes("await splashDismissed")
    && main.includes("markSplashDismissed()")
    && main.includes("completeFlightEntry()")
    && main.includes("flightLoadingEntryPending")
    && main.includes("await nextPaint()"));
}

finish("flight-readiness.test");
