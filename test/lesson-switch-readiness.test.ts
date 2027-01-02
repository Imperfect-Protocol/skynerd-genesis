/**
 * T25 — first Free Flight → lesson switch freeze / Rendering overlay:
 * no goalSpec in label/report paths, async scenario switching, splash
 * preload gating, explicit preload failures and non-blocking fallback.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  DemoFlight, FlightSchool, type Lesson,
} from "../src/learning/school.js";
import { FlightSchoolShow } from "../src/app/school-show.js";
import { FlightInstruments } from "../src/learning/instruments.js";
import { TRIM_SPEED } from "../src/learning/flight.js";
import {
  getInstructorData, preloadInstructorData, setInstructorData,
} from "../src/learning/instructor-data.js";
import {
  getUnifiedNetwork, preloadUnifiedNetwork, setUnifiedNetwork,
} from "../src/app/weights-store.js";
import { FLIGHT_LOADING_SHOW_DELAY_MS } from "../src/app/readiness.js";

const mainSource = readFileSync(
  new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
const schoolShowSource = readFileSync(
  new URL("../../src/app/school-show.ts", import.meta.url).pathname, "utf8");
const schoolSource = readFileSync(
  new URL("../../src/learning/school.ts", import.meta.url).pathname, "utf8");

function staticGoalLabels(lesson: Lesson): string[] {
  return lesson.phases.flatMap((phase) =>
    phase.goals?.map((goal) => goal.label) ?? []);
}

section("T25 report/wiki labels never call goalSpec");
{
  const baseline = getUnifiedNetwork();
  if (baseline === null) {
    throw new Error("test: unified network weights not loaded");
  }
  const school = new FlightSchool(new FlightInstruments(TRIM_SPEED), undefined, {
    instructorData: null,
    synchronousDryRun: false,
  });
  const show = new FlightSchoolShow(school, baseline, true, null, []);
  let goalSpecCalls = 0;
  (school as unknown as { goalSpec: (lesson: Lesson) => unknown }).goalSpec =
    () => {
      goalSpecCalls += 1;
      throw new Error("goalSpec called from a label/report path");
    };
  const wiki = show.wiki;
  const rows = show.reportRows([]);
  const lesson = school.lessons.get(show.currentScenario())!;
  check("wiki reads static lesson phase goal labels without goalSpec",
    goalSpecCalls === 0
    && wiki.goals.join("|") === staticGoalLabels(lesson).join("|"));
  check("reportRows([]) lists every lesson without goalSpec",
    goalSpecCalls === 0
    && rows.length === school.lessons.size
    && rows.every((row) => row.attempts === 0 && row.score === null
      && row.grade === null));
  check("school-show no longer references goalSpec",
    !schoolShowSource.includes("goalSpec"));
}

section("T25 metadata-missing fallback never dry-runs synchronously");
{
  const baseline = getUnifiedNetwork()!;
  const originalStep = DemoFlight.prototype.step;
  let dryRunSteps = 0;
  DemoFlight.prototype.step = function (): boolean {
    dryRunSteps += 1;
    throw new Error("synchronous DemoFlight dry-run attempted");
  };
  try {
    const school = new FlightSchool(new FlightInstruments(TRIM_SPEED),
      undefined, { instructorData: null, synchronousDryRun: false });
    const spin = school.lessons.get("spin_recovery_left")!;
    const start = Date.now();
    const spec = school.goalSpec(spin);
    const seconds = school.demoSeconds(spin);
    const show = new FlightSchoolShow(school, baseline, true, null, []);
    show.flyLesson("spin_recovery_left");
    const elapsed = Date.now() - start;
    check("goalSpec/demoSeconds/SoloFlight construction use fallback without DemoFlight",
      dryRunSteps === 0
      && spec.goals.length > 0
      && seconds >= 30.0
      && elapsed < 1000
      && show.currentScenario() === "spin_recovery_left"
      && school.synchronousDryRun === false);
  } finally {
    DemoFlight.prototype.step = originalStep;
  }
  const nodeDefault = new FlightSchool(new FlightInstruments(TRIM_SPEED),
    undefined, { instructorData: null });
  check("Node tools keep the explicit synchronous dry-run default",
    nodeDefault.synchronousDryRun === true);
  check("school show passes the browser fallback mode to free flight",
    schoolShowSource.includes("synchronousDryRun: school.synchronousDryRun"));
  check("school implements the non-blocking prepareLesson fallback",
    schoolSource.includes("readonly synchronousDryRun: boolean")
    && schoolSource.includes("if (!this.synchronousDryRun)")
    && schoolSource.includes("fallback: true"));
}

section("T25 preload failures are explicit");
{
  const originalData = getInstructorData();
  const originalFetch = globalThis.fetch;
  try {
    setInstructorData(null);
    let calls = 0;
    (globalThis as { fetch: typeof fetch }).fetch = (async () => {
      calls += 1;
      return {
        ok: false, status: 503, text: async () => "",
      };
    }) as unknown as typeof fetch;
    let message = "";
    try {
      await preloadInstructorData("http://test/instructor.json");
    } catch (error) {
      message = error instanceof Error ? error.message : String(error);
    }
    check("preloadInstructorData rejects HTTP failure instead of returning null",
      calls === 1 && message.includes("HTTP 503")
      && getInstructorData() === null);

    const sample = JSON.stringify({
      version: "instructor-phase-ticks/1",
      maxTicks: 10,
      gustSeed: 0,
      lessons: {
        takeoff: {
          phaseTicks: [1, 1, 1, 1], totalTicks: 4, completed: true,
        },
      },
    });
    (globalThis as { fetch: typeof fetch }).fetch = (async () => ({
      ok: true, status: 200, text: async () => sample,
    })) as unknown as typeof fetch;
    const loaded = await preloadInstructorData("http://test/instructor.json");
    check("preloadInstructorData caches parsed metadata on success",
      loaded.lessons.takeoff?.phaseTicks.length === 4
      && getInstructorData() === loaded);

    const originalModel = getUnifiedNetwork();
    setUnifiedNetwork(null);
    (globalThis as { fetch: typeof fetch }).fetch = (async () => ({
      ok: false, status: 502, text: async () => "",
    })) as unknown as typeof fetch;
    let networkMessage = "";
    try {
      await preloadUnifiedNetworkForTest();
    } catch (error) {
      networkMessage = error instanceof Error ? error.message : String(error);
    }
    setUnifiedNetwork(originalModel);
    check("preloadUnifiedNetwork rejects HTTP failure explicitly",
      networkMessage.includes("HTTP 502"));
  } finally {
    (globalThis as { fetch: typeof fetch }).fetch = originalFetch;
    setInstructorData(originalData);
  }
  async function preloadUnifiedNetworkForTest(): Promise<void> {
    await preloadUnifiedNetwork();
  }
}

section("T25 async scenario switch and splash preload ordering");
{
  const applyStart = mainSource.indexOf("async function applyScenario(");
  const setStart = mainSource.indexOf("async function setScenario(");
  const setEnd = mainSource.indexOf("const BOOT_SKIP", setStart);
  const setBlock = setStart >= 0 ? mainSource.slice(setStart, setEnd) : "";
  const beginAt = setBlock.indexOf("beginDelayedFlightLoading();");
  const paintAt = setBlock.indexOf("await nextPaint();");
  const applyAt = setBlock.indexOf("await applyScenario(id);");
  const settleAt = setBlock.indexOf("settleDelayedFlightLoading(reveal)");
  const completeAt = setBlock.indexOf("completeFlightEntry();");
  const frameAt = setBlock.indexOf("await waitForFlightEntryFrame();");
  check("applyScenario/setScenario are async and overlay-delay/skip ordered",
    applyStart >= 0 && setStart >= 0
    && FLIGHT_LOADING_SHOW_DELAY_MS === 1000
    && beginAt >= 0 && paintAt > beginAt && applyAt > paintAt
    && settleAt > applyAt && completeAt > settleAt && frameAt > completeAt
    && !setBlock.includes("showFlightLoading();")
    && !setBlock.includes("scheduleDelayedFlightLoading"));
  check("Rendering overlay reveals only after the 1 s delay when needed",
    mainSource.includes("function beginDelayedFlightLoading()")
    && mainSource.includes("FLIGHT_LOADING_SHOW_DELAY_MS")
    && mainSource.includes("performance.now() - state.startedAt >= FLIGHT_LOADING_SHOW_DELAY_MS")
    && mainSource.includes("settleDelayedFlightLoading(reveal)"));
  check("scenario dropdown handlers and boot/Train callers await setScenario",
    (mainSource.match(/void setScenario\(/g) ?? []).length >= 2
    && (mainSource.match(/await setScenario\(/g) ?? []).length >= 2);
  check("splash dismiss is gated on both preloads succeeding",
    mainSource.includes("const splashPreloadGate")
    && mainSource.includes("void splashPreloadGate.then(")
    && !mainSource.includes("if (BOOT_SKIP || NO_AI)")
    && mainSource.includes("showBootFailure(error)"));
  const bootStart = mainSource.indexOf("async function boot(): Promise<void>");
  const bootBlock = mainSource.slice(bootStart,
    mainSource.indexOf("boot().catch", bootStart));
  const unifiedAt = bootBlock.indexOf("preloadUnifiedNetwork()");
  const instructorAt = bootBlock.indexOf("preloadInstructorData()");
  const releaseAt = bootBlock.indexOf("allowSplashDismiss();");
  const splashAt = bootBlock.indexOf("await splashDismissed;");
  const worldAt = bootBlock.indexOf("await startUntrainedWorld();");
  check("boot awaits preloads before releasing splash and starting the world",
    unifiedAt >= 0 && instructorAt >= 0 && releaseAt > instructorAt
    && releaseAt > unifiedAt && splashAt > releaseAt && worldAt > splashAt);
  check("updateBadge returns early when no golden scores exist",
    mainSource.includes("const golden = state.golden;")
    && mainSource.includes("if (golden === null || golden.length === 0)")
    && mainSource.includes("school.reportRows(golden)")
    && !mainSource.includes("school.reportRows(state.golden ?? [])"));
  const workerSource = readFileSync(
    new URL("../../src/app/physics-worker.ts", import.meta.url).pathname,
    "utf8");
  check("browser FlightSchool instances disable synchronous dry-runs",
    workerSource.includes("synchronousDryRun: false"));
}

finish("lesson-switch-readiness.test");
