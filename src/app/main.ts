/**
 * Skynerd Genesis web app — LIVE.
 *
 * ALL of the simulation happens as you watch it: every physics tick is
 * computed in real time. Nothing is recorded, nothing is played back,
 * nothing waits.
 *
 * ONE Aircraft class (physics/aircraft.ts) is the machine for every
 * pilot — the instructor's deterministic hand, the student's AI, the
 * swarm's drones. The SCENE holds every aircraft in the world right
 * now; exactly one is SELECTED and the panel shows its instruments and
 * its controls.
 *
 * The scenario dropdown picks the world:
 *  - every flight school lesson: the endless classroom — instructor
 *    demonstrates, the student repeats, graded against the maneuver's
 *    known goals; fail and the instructor shows it again, forever; ONE
 *    student (same brain, same tensors, every weight carried over)
 *    for the whole page life;
 *  - drone attack: the swarm as a conveyor of PAIRS — two drones lift
 *    off from the runway abreast, the next pair five seconds behind,
 *    pair after pair; each flies the attack mission and then its own
 *    will decides; the flock maintains one shared SingularityTensor
 *    — updated from every neighbour and every neighbour's neighbour —
 *    whose super-goal keeps the carpet in formation; every drone
 *    connects to every nearby drone, and the dying scream their memory
 *    to whoever hears.
 *
 * The aircraft dropdown lists the scene's aircraft. Only a page reload
 * or the restart button ever starts anything over.
 *
 * The clock is a fixed-dt accumulator: wall time x speed becomes sim
 * ticks at exactly 1/100 s (10 ms) each — physics never sees a variable dt.
 */
import { mphOf, vsHundredsOf, altFtOf, rpmOf } from "./units.js";
import {
  HEADING_INDICATION_BOTTOM, drawCockpitView, drawControlsView,
  drawPanelLensFlare, drawSideViewport, droneViewOf,
  panelFlareWorkerRequest, panelSunTarget, zenMfdButtonHits,
  type DroneView,
} from "./cockpit.js";
import {
  PROJECTION_FOV, clampProjectionFov, focalForFov,
} from "./windshield-projection.js";
import type { FlightSchoolShow } from "./school-show.js";
import {
  PLOT_SECTION_OPTIONS, drawControlCharts, isPlotSectionVisible,
  plotSelectionState, setAllPlotSections, type PlotVisibility,
} from "./control-chart.js";
import { FrameTimingTrace } from "./frame-timing.js";
import { PlayRecorder } from "./play-recorder.js";
import type { WavesShow } from "./waves-show.js";
import { PhysicsClient } from "./physics-client.js";
import { WaterClient } from "./water-client.js";
import { FlareClient } from "./flare-client.js";
import { LSystemsClient } from "./lsystems-client.js";
import { nearHalfForRenderRange }
  from "imperfect-graphics/kernels/terrain-quads.js";
import {
  AstraMonitor, type AstraSnapshot, type AstraTensorView,
} from "./astra-monitor.js";
import type { Aircraft } from "../physics/aircraft.js";
import type { BootPretrainRow } from "./unified-boot-pretrainer.js";
import {
  PretrainOrchestrator, PRETRAIN_STUDENTS, PRETRAIN_WORKERS,
  type PretrainProgress,
} from "./pretrain-orchestrator.js";
import {
  pretrainBootRows, pretrainDiagramActivity,
} from "./pretrain-boot-rows.js";
import { elementNameOf, RNG0_STATE, RNG0_INC }
  from "../learning/school.js";
import { NumpyPcg64 } from "../core/rng.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import { type PretrainedBrain }
  from "../brain/learning/pretrained-brain.js";
import type { TensorStateView } from "../learning/servo-tensor.js";
import type { HudDelta } from "./hud-delta.js";
import type { ControlMode } from "../learning/guardian.js";
import { controlModeLabel } from "../learning/guardian.js";
import { PLAYER_CONTROL_CODES, playerInput } from "../learning/player-pilot.js";
import {
  ASTRA_CUBE_SPOTS, drawBrainView, setBrainGpuDevice,
} from "./boot-brain.js";
import { deltaWingBackgroundSvg } from "./delta-wing-art.js";
import { UNIFIED_TENSOR_IDS } from "./unified-tensor-view.js";
import { getAiBaselineSnapshot, preloadUnifiedNetwork } from "./weights-store.js";
import {
  DEFAULT_PIC, DEFAULT_SECOND_SEAT, picOptions, secondSeatOptions,
} from "./seating.js";
import { isEditableTarget } from "./keyboard-focus.js";
import {
  FREE_FLIGHT_1500_SCENARIO, FREE_FLIGHT_SCENARIO, WAVES_SCENARIO,
  isFreeFlightScenario, scenarioOptions,
} from "./scenario-options.js";
import {
  MFD_BEZEL_CHROME_PX, MFD_PANEL_PAD_PX, PANEL_HIDE_PX, dragPanelWidth,
  mfdDisplaySize,
} from "./panel-layout.js";
import type { ZenCockpitLayout } from "./cockpit.js";
import { syncLessonScenario } from "./scenario-sync.js";
import {
  resolveSeatingDefaults, scenarioDefaultsFor,
} from "./scenario-defaults.js";
import {
  getInstructorData, preloadInstructorData,
} from "../learning/instructor-data.js";
import type { UnifiedNetworkSnapshot } from "../brain/learning/unified-network.js";
import { cloneUnifiedSnapshot } from "../brain/learning/unified-network.js";
import type { Scene, SceneAircraft } from "./scene.js";
import { LandUse, setErosionEnabled } from "./land.js";
import {
  drawPeakTriangles, isMapMode, renderTerrainMap, terrainMapKey,
  type MapMode, type TerrainMapFrame,
} from "./map-terrain.js";
import {
  drawAirportOnMap, drawMapIndicators,
} from "./map-indicators.js";
import {
  DEFAULT_FEATURES, GpuWorldRenderer,
  type FloraDetailBuffers, type RenderFeatures, type TimeOfDay,
  type WgpuCanvasElement,
} from "imperfect-graphics";
import {
  GpuTensorEngine, type WgpuDeviceLike,
} from "../brain/gpu/index.js";

/** The library's minimal WebGPU canvas shape (HTMLCanvasElement at
 *  runtime; the DOM lib has no "webgpu" overload). */
function gpuCanvas(canvas: HTMLCanvasElement | null):
  WgpuCanvasElement | null {
  return canvas as unknown as WgpuCanvasElement | null;
}
import {
  FPS_OPTIONS, RENDER_STATE, parseFpsCap, setTimeOfDay, workerRateHz,
  type FpsCap, type LensFlare, type ProjectionMode,
} from "./render-state.js";
import { MAX_BOOT_TRAINING_ITERATIONS } from "../core/loop-limits.js";
import { groundRender } from "./ground-render.js";
import {
  FLIGHT_LOADING_MIN_VISIBLE_MS, FLIGHT_LOADING_PREPARING_TITLE,
  FLIGHT_LOADING_RENDERING_TITLE, FLIGHT_LOADING_SHOW_DELAY_MS,
  FLIGHT_LOADING_SUBTITLE, FLIGHT_LOADING_TIMEOUT_MS, flightReadiness,
} from "./readiness.js";

interface GoldenLesson {
  lesson: string;
  attempts: number;
  score: number;
  goals: { label: string; fraction: number }[];
}


const els = {
  app: document.getElementById("app")!,
  bar: document.getElementById("bar")!,
  sideGrip: document.getElementById("sideGrip")!,
  leftGrip: document.getElementById("leftGrip")!,
  bottomGrip: document.getElementById("bottomGrip")!,
  sky: document.getElementById("sky") as HTMLCanvasElement,
  status: document.getElementById("status")!,
  narration: document.getElementById("narration")!,
  play: document.getElementById("play") as HTMLButtonElement,
  speed: document.getElementById("speed") as HTMLSelectElement,
  fpsCap: document.getElementById("fpsCap") as HTMLSelectElement | null,
  fullscreenFps: document.getElementById("fullscreenFps") as HTMLSelectElement | null,
  scenario: document.getElementById("scenario") as HTMLSelectElement,
  fullscreenScenario:
    document.getElementById("fullscreenScenario") as HTMLSelectElement | null,
  aircraft: document.getElementById("aircraft") as HTMLSelectElement,
  pic: document.getElementById("pic") as HTMLSelectElement,
  secondSeat: document.getElementById("secondSeat") as HTMLSelectElement,
  next: document.getElementById("next") as HTMLButtonElement,
  restart: document.getElementById("restart") as HTMLButtonElement,
  train: document.getElementById("train") as HTMLButtonElement | null,
  fullscreenTrain:
    document.getElementById("fullscreenTrain") as HTMLButtonElement | null,
  downloadCorrections:
    document.getElementById("downloadCorrections") as HTMLButtonElement | null,
  fullscreenDownloadCorrections:
    document.getElementById("fullscreenDownloadCorrections") as HTMLButtonElement | null,
  zoomIn: document.getElementById("zoomIn") as HTMLButtonElement,
  zoomOut: document.getElementById("zoomOut") as HTMLButtonElement,
  zoomReset: document.getElementById("zoomReset") as HTMLButtonElement,
  mapMode: document.getElementById("mapMode") as HTMLSelectElement | null,
  zen: document.getElementById("zen") as HTMLButtonElement | null,
  fullscreen: document.getElementById("fullscreen") as HTMLButtonElement | null,
  fullscreenRestart: document.getElementById("fullscreenRestart") as
    HTMLButtonElement | null,
  fullscreenSpeed: document.getElementById("fullscreenSpeed") as
    HTMLSelectElement | null,
  projection: document.getElementById("projection") as HTMLSelectElement | null,
  fullscreenProjection:
    document.getElementById("fullscreenProjection") as HTMLSelectElement | null,
  fov: document.getElementById("fov") as HTMLInputElement | null,
  fovOut: document.getElementById("fovOut") as HTMLElement | null,
  timeOfDay: document.getElementById("timeOfDay") as HTMLSelectElement | null,
  lensFlare: document.getElementById("lensFlare") as HTMLSelectElement | null,
  brightness: document.getElementById("brightness") as HTMLInputElement | null,
  renderRange: document.getElementById("renderRange") as HTMLInputElement | null,
  renderRangeOut: document.getElementById("renderRangeOut") as HTMLElement | null,
  badge: document.getElementById("badge")!,
  tabWiki: document.getElementById("tabWiki")!,
  tabAi: document.getElementById("tabAi")!,
  stage: document.getElementById("stage") as HTMLElement,
  leftPanel: document.getElementById("leftPanel") as HTMLElement,
  plotsMenuButton:
    document.getElementById("plotsMenuButton") as HTMLButtonElement | null,
  plotsMenu: document.getElementById("plotsMenu") as HTMLElement | null,
  aiControlPanel: document.getElementById("aiControlPanel") as HTMLElement,
  aiControlsChart: document.getElementById("aiControlsChart") as HTMLCanvasElement,
  aiTable: document.getElementById("aiTable")!,
  results: document.getElementById("results") as HTMLElement,
  cockpit: document.getElementById("cockpit") as HTMLElement,
  cockpitFoot: document.getElementById("cockpit-foot")!,
  cockpitView: document.getElementById("cockpit-view") as HTMLElement | null,
  mfd: document.getElementById("mfd") as HTMLElement | null,
  mfdCanvas: document.getElementById("mfdCanvas") as HTMLCanvasElement | null,
  worldCanvas: document.getElementById("worldCanvas") as HTMLCanvasElement | null,
  objectsCanvas: document.getElementById("objectsCanvas") as HTMLCanvasElement | null,
  lightCanvas: document.getElementById("lightCanvas") as HTMLCanvasElement | null,
  worldCanvasL: document.getElementById("worldCanvasL") as HTMLCanvasElement | null,
  worldCanvasR: document.getElementById("worldCanvasR") as HTMLCanvasElement | null,
  objectsCanvasL: document.getElementById("objectsCanvasL") as HTMLCanvasElement | null,
  objectsCanvasR: document.getElementById("objectsCanvasR") as HTMLCanvasElement | null,
  lightCanvasL: document.getElementById("lightCanvasL") as HTMLCanvasElement | null,
  lightCanvasR: document.getElementById("lightCanvasR") as HTMLCanvasElement | null,
  flareCanvas: document.getElementById("flareCanvas") as HTMLCanvasElement | null,
  glareCanvas: document.getElementById("glareCanvas") as HTMLCanvasElement | null,
  glareCanvasL: document.getElementById("glareCanvasL") as HTMLCanvasElement | null,
  glareCanvasR: document.getElementById("glareCanvasR") as HTMLCanvasElement | null,
  cockpitCanvas: document.getElementById("cockpitCanvas") as HTMLCanvasElement,
  controlsCanvas: document.getElementById("controlsCanvas") as HTMLCanvasElement,
  boot: document.getElementById("boot") as HTMLElement,
  bootFill: document.getElementById("bootFill") as HTMLElement,
  bootLog: document.getElementById("bootLog") as HTMLElement,
  bootBrain: document.getElementById("bootBrain") as HTMLCanvasElement,
  bootExpand: document.getElementById("bootExpand") as HTMLButtonElement,
  bootDone: document.getElementById("bootDone") as HTMLButtonElement,
  splash: document.getElementById("splash") as HTMLElement,
  flightLoading: document.getElementById("flightLoading") as HTMLElement | null,
  flightLoadingTitle:
    document.getElementById("flightLoadingTitle") as HTMLElement | null,
  flightLoadingSub:
    document.getElementById("flightLoadingSub") as HTMLElement | null,
  flightLoadingProgress:
    document.getElementById("flightLoadingProgress") as HTMLElement | null,
  flightLoadingFill:
    document.getElementById("flightLoadingFill") as HTMLElement | null,
};

/** The opening classroom scenario: Lesson 1 — Takeoff. */
const DEFAULT_SCENARIO = FREE_FLIGHT_1500_SCENARIO;

// --- the world renderer: the GPU pipeline when the browser grants one
// (the cockpit falls back to its CPU path per frame otherwise) --------
const renderFeatures: RenderFeatures = { ...DEFAULT_FEATURES };
let gpuWorld: GpuWorldRenderer | null = null;
/** The separate Water CFD Thread client (heightmap ring buffer). */
let waterCfd: WaterClient | null = null;
let wavesEnabled = true;
/** Dedicated CPU-side L-Systems Worker (cached tree templates + detail). */
let lsystems: LSystemsClient | null = null;
let latestFloraDetail: FloraDetailBuffers | null = null;
/** Dedicated Flare Renderer Worker (CPU geometry + GPU components). */
let flareCfd: FlareClient | null = null;
let flareWorkerFailed = false;
let flareImageSunX = 0;
let flareImageSunY = 0;

function applyFloraDetail(buffers: FloraDetailBuffers | null): void {
  latestFloraDetail = buffers;
  gpuWorld?.setFloraDetail(buffers);
  for (const side of sideWorlds) {
    side.setFloraDetail(buffers);
  }
}

function applyWavesEnabled(enabled: boolean): void {
  wavesEnabled = enabled;
  waterCfd?.setEnabled(enabled);
  if (!enabled) {
    gpuWorld?.clearWaterMap();
    for (const side of sideWorlds) {
      side.clearWaterMap();
    }
  }
}
/** Queued GPU tensor inference on the same device as the renderer. */
let gpuTensorEngine: GpuTensorEngine | null = null;
/** The side viewport panes' own renderers — created on the MAIN
 *  renderer's device once it exists (one device, three canvases);
 *  empty until then (and forever on the CPU-path machines — the
 *  strips stay hidden without a GPU world). */
const sideWorlds: GpuWorldRenderer[] = [];
let gpuWorldUnavailable = false;
let sideWorldsReady = false;
let sideWorldsUnavailable = false;
{
  const world = new LandUse();   // the plan's own arrays, shared
  const textures = {
    heights: world.heightsOf(),
    biomes: world.biomesOf(),
    smooth: world.smoothWeightsOf(),
    bogs: world.bogsOf(),
    depths: world.waterDepthsOf(),
    smooth60: world.smoothWeights60Of(),
    smooth120: world.smoothWeights120Of(),
    bogs60: world.bogs60Of(),
    bogs120: world.bogs120Of(),
    depths60: world.waterDepths60Of(),
    depths120: world.waterDepths120Of(),
    heights60: world.heights60Of(),
    heights120: world.heights120Of(),
    erosionMap: world.secondaryHeightmapOf(),
    heightAt: (x: number, y: number, distance: number): number => {
      const nearWeight = renderFeatures.hexTerrain
        ? world.nearWeightAtDistance(distance) : 0;
      return world.heightAt(x, y, nearWeight);
    },
  };
  void GpuWorldRenderer.create(gpuCanvas(els.worldCanvas), textures)
    .then(async (renderer) => {
      gpuWorld = renderer;
      if (gpuWorld === null) {
        gpuWorldUnavailable = true;
        sideWorldsUnavailable = true;
        return;
      }
      waterCfd = new WaterClient({
        heights: textures.heights,
        smooth: textures.smooth,
        depths: textures.depths,
        size: 512,
        texel: world.texel,
        rateHz: workerRateHz(RENDER_STATE.fpsCap),
      });
      waterCfd.setEnabled(wavesEnabled);
      (window as unknown as { __skynerdWater?: () => unknown })
        .__skynerdWater = () => waterCfd?.status ?? null;
      lsystems = new LSystemsClient({
        data: {
          biomes: textures.biomes,
          heights: textures.heights,
          smooth: textures.smooth,
          bogs: textures.bogs,
          heights60: textures.heights60,
          heights120: textures.heights120,
          erosionMap: textures.erosionMap,
        },
        onDetail: (buffers) => applyFloraDetail(buffers),
        onError: () => applyFloraDetail(null),
      });
      lsystems.setEnabled(renderFeatures.lsystems);
      (window as unknown as { __skynerdLSystems?: () => unknown })
        .__skynerdLSystems = () => lsystems?.status ?? null;
      flareWorkerFailed = false;
      flareCfd = new FlareClient({
        heights: textures.heights,
        size: 512,
        texel: world.texel,
        rateHz: workerRateHz(RENDER_STATE.fpsCap),
        onError: () => { flareWorkerFailed = true; },
      });
      (window as unknown as { __skynerdFlare?: () => unknown })
        .__skynerdFlare = () => flareCfd?.status ?? null;
      if (!NO_AI) {
        setBrainGpuDevice(gpuWorld.gpuDevice);
        gpuTensorEngine = new GpuTensorEngine({
          device: gpuWorld.gpuDevice.device as unknown as WgpuDeviceLike,
        });
        syncGpuPretrained();
      }
      gpuWorld.setFeatures(renderFeatures);
      gpuWorld.setTimeOfDay(RENDER_STATE.tod);
      gpuWorld.setBrightness(RENDER_STATE.brightness);
      gpuWorld.setRenderRange(RENDER_STATE.renderRange);
      gpuWorld.setFlare(GPU_FLARE_MODE);
      // the side panes: the same world on the same device, one
      // renderer per strip canvas
      const sides = await Promise.all([
        GpuWorldRenderer.create(gpuCanvas(els.worldCanvasL), textures,
                                gpuWorld.gpuDevice),
        GpuWorldRenderer.create(gpuCanvas(els.worldCanvasR), textures,
                                gpuWorld.gpuDevice),
      ]);
      for (const side of sides) {
        if (side !== null) {
          side.setFeatures(renderFeatures);
          side.setTimeOfDay(RENDER_STATE.tod);
          side.setBrightness(RENDER_STATE.brightness);
          side.setRenderRange(RENDER_STATE.renderRange);
          side.setFlare(GPU_FLARE_MODE);
          if (latestFloraDetail !== null) {
            side.setFloraDetail(latestFloraDetail);
          }
          sideWorlds.push(side);
        }
      }
      sideWorldsReady = sides.length === 2
        && sides.every((side) => side !== null && side.ready);
      sideWorldsUnavailable = !sideWorldsReady;
    })
    .catch(() => {
      waterCfd?.terminate();
      waterCfd = null;
      lsystems?.terminate();
      lsystems = null;
      flareCfd?.terminate();
      flareCfd = null;
      flareWorkerFailed = true;
      gpuWorld = null;
      gpuWorldUnavailable = true;
      sideWorldsReady = false;
      sideWorldsUnavailable = true;
    });
}

// the toolbar's render toggles (plan §5), next to RESET; absent
// headlessly — the harness stubs have no checkbox elements
const FEATURE_CHECKS: readonly (readonly [string,
                                        keyof RenderFeatures])[] = [
  ["cbRelief", "relief"],
  ["cbGlare", "glare"],
  ["cbHaze", "haze"],
  ["cbSunShadows", "sunShadows"],
  ["cbHexTerrain", "hexTerrain"],
  ["cbErosion", "erosion"],
  ["cbLSystems", "lsystems"],
];

const cbWaves = document.getElementById("cbWaves") as HTMLInputElement | null;
if (cbWaves !== null) {
  wavesEnabled = cbWaves.checked;
  cbWaves.addEventListener("change", () => {
    applyWavesEnabled(cbWaves.checked);
  });
}
/** The toolbar's choices reach EVERY pane: the windshield and the two
 *  side strips — one features object, fanned out. */
function applyFeatures(): void {
  if (gpuWorld !== null) {
    gpuWorld.setFeatures(renderFeatures);
  }
  for (const side of sideWorlds) {
    side.setFeatures(renderFeatures);
  }
  lsystems?.setEnabled(renderFeatures.lsystems);
}

/** The hour reaches every pane too. */
/** Brightness reaches every pane's HDR tone-map pass. */
function applyBrightness(): void {
  if (gpuWorld !== null) {
    gpuWorld.setBrightness(RENDER_STATE.brightness);
  }
  for (const side of sideWorlds) {
    side.setBrightness(RENDER_STATE.brightness);
  }
}

/** Lens flares are drawn as 2D screen-space ink in cockpit.ts; the GPU
 *  world's polar world-angular flare is permanently disabled (mode 0)
 *  so no flare can rotate with the camera roll or attitude. */
const GPU_FLARE_MODE = 0;

/** The 2D lens flare is drawn on the whole-panel flareCanvas, not in the
 *  GPU world shader; the old world-polar shader stays disabled (mode 0). */
function applyFlare(): void {
  if (gpuWorld !== null) {
    gpuWorld.setFlare(GPU_FLARE_MODE);
  }
  for (const side of sideWorlds) {
    side.setFlare(GPU_FLARE_MODE);
  }
}

function applyTimeOfDay(tod: TimeOfDay): void {
  if (gpuWorld !== null) {
    gpuWorld.setTimeOfDay(tod);
  }
  for (const side of sideWorlds) {
    side.setTimeOfDay(tod);
  }
}

for (const [id, key] of FEATURE_CHECKS) {
  const el = document.getElementById(id) as HTMLInputElement | null;
  if (el === null) {
    continue;
  }
  renderFeatures[key] = el.checked;
  if (key === "sunShadows") {
    groundRender.sunShadows = el.checked;
  }
  if (key === "glare") {
    groundRender.glare = el.checked;
  }
  if (key === "hexTerrain") {
    groundRender.hexTerrain = el.checked;
  }
  if (key === "erosion") {
    groundRender.erosion = el.checked;
    setErosionEnabled(el.checked);
  }
  el.addEventListener("change", () => {
    renderFeatures[key] = el.checked;
    if (key === "sunShadows") {
      groundRender.sunShadows = el.checked;
    }
    if (key === "glare") {
      groundRender.glare = el.checked;
    }
    if (key === "hexTerrain") {
      groundRender.hexTerrain = el.checked;
    }
    if (key === "erosion") {
      groundRender.erosion = el.checked;
      setErosionEnabled(el.checked);
    }
    applyFeatures();
  });
}

// the render-range slider: one scale for high-detail terrain, texture
// detail distances and haze across all panes (GPU uniform extras.x + CPU)
function applyRenderRange(): void {
  const raw = els.renderRange !== null ? Number(els.renderRange.value) : 2.4;
  const scale = Math.max(0.1, Math.min(4.0, Number.isFinite(raw) ? raw : 2.4));
  RENDER_STATE.renderRange = scale;
  groundRender.renderRange = scale;
  if (els.renderRangeOut !== null) {
    els.renderRangeOut.textContent = `${scale.toFixed(2)}\u00d7`;
  }
  gpuWorld?.setRenderRange(scale);
  for (const side of sideWorlds) {
    side.setRenderRange(scale);
  }
}
els.renderRange?.addEventListener("input", applyRenderRange);
applyRenderRange();

/** Main thread picks the next water map at the worker rate. */
let waterPickMs = 1000 / workerRateHz(RENDER_STATE.fpsCap);

// the FPS cap control: 0 = Off (uncapped); any change resets the frame clock
function applyFpsCap(value?: string | number): void {
  const raw = value !== undefined ? value
    : (els.fpsCap !== null ? els.fpsCap.value : "0");
  const cap = parseFpsCap(raw) as FpsCap;
  RENDER_STATE.fpsCap = cap;
  if (els.fpsCap !== null) {
    els.fpsCap.value = String(cap);
  }
  if (els.fullscreenFps !== null) {
    els.fullscreenFps.value = String(cap);
  }
  const rateHz = workerRateHz(cap);
  waterPickMs = 1000 / rateHz;
  flareCfd?.setRateHz(rateHz);
  waterCfd?.setRateHz(rateHz);
  resetFrameClock();
}

// the sky's moods (plan §5): the uniform carries them on GPU, the
// CPU path reads the same table — one source, both renderers
function applyTimeOfDaySelection(tod: TimeOfDay): void {
  setTimeOfDay(tod);                          // the CPU twin
  groundRender.setMood(RENDER_STATE.mood);
  applyTimeOfDay(tod);
  if (els.timeOfDay !== null) {
    els.timeOfDay.value = tod;
  }
}

function applyFlareSelection(flare: LensFlare): void {
  RENDER_STATE.flare = flare;
  applyFlare();
  if (els.lensFlare !== null) {
    els.lensFlare.value = flare;
  }
}

let picUserChosen = false;
let secondSeatUserChosen = false;

function applyScenarioDefaults(id: string): void {
  const defaults = scenarioDefaultsFor(id);
  applyTimeOfDaySelection(defaults.tod);
  applyFlareSelection(defaults.flare);
  if (!NO_AI && id !== WAVES_SCENARIO) {
    const seating = resolveSeatingDefaults(defaults, {
      pic: els.pic.value,
      secondSeat: els.secondSeat.value,
    }, picUserChosen, secondSeatUserChosen);
    applySeatingDefaults(seating.pic, seating.secondSeat);
  }
}

{
  const el = els.timeOfDay;
  if (el !== null) {
    el.addEventListener("change", () => {
      const tod = el.value as TimeOfDay;
      if (flightLoadingVisible) {
        applyTimeOfDaySelection(tod);
        return;
      }
      scheduleDelayedFlightLoading();
      applyTimeOfDaySelection(tod);
    });
  }
}
{
  const el = els.lensFlare;
  if (el !== null) {
    el.addEventListener("change", () => {
      applyFlareSelection(el.value as LensFlare);
    });
  }
}
/** Per-mode remembered FOV values (defaults: 90 flat, 120 three-view /
 *  partly-curved). */
const projectionFov: Record<ProjectionMode, number> = {
  flat: PROJECTION_FOV.flat.default,
  "three-view": PROJECTION_FOV["three-view"].default,
  "partly-curved": PROJECTION_FOV["partly-curved"].default,
};

function syncFovSlider(mode: ProjectionMode): void {
  const range = PROJECTION_FOV[mode];
  const value = clampProjectionFov(mode, projectionFov[mode]);
  projectionFov[mode] = value;
  RENDER_STATE.fov = value;
  if (els.fov !== null) {
    els.fov.min = String(range.min);
    els.fov.max = String(range.max);
    els.fov.value = String(value);
  }
  if (els.fovOut !== null) {
    els.fovOut.textContent = `${Math.round(value)}°`;
  }
}

/** Apply the Projection dropdown choice to both the toolbar and the
 *  full-screen controls, then relayout the panes. */
function applyProjection(value: string): void {
  const mode = value as ProjectionMode;
  RENDER_STATE.projection = mode;
  if (els.projection !== null) {
    els.projection.value = mode;
  }
  if (els.fullscreenProjection !== null) {
    els.fullscreenProjection.value = mode;
  }
  syncFovSlider(mode);
  layoutSidebar();
}
if (els.projection !== null) {
  RENDER_STATE.projection = els.projection.value as ProjectionMode;
  els.projection.addEventListener("change", () => {
    applyProjection(els.projection!.value);
  });
}
if (els.fullscreenProjection !== null) {
  els.fullscreenProjection.value = RENDER_STATE.projection;
  els.fullscreenProjection.addEventListener("change", () => {
    applyProjection(els.fullscreenProjection!.value);
  });
}
syncFovSlider(RENDER_STATE.projection);
els.fov?.addEventListener("input", () => {
  const value = clampProjectionFov(RENDER_STATE.projection,
    Number(els.fov!.value));
  projectionFov[RENDER_STATE.projection] = value;
  RENDER_STATE.fov = value;
  if (els.fovOut !== null) {
    els.fovOut.textContent = `${Math.round(value)}°`;
  }
});
{
  const el = els.brightness;
  const out = document.getElementById("brightnessOut");
  const wrap = el?.closest(".brightness-wrap") ?? null;
  const sync = (): void => {
    const db = Number(el?.value ?? 0.0);
    RENDER_STATE.brightness = 10 ** (db / 20);
    if (out !== null) {
      out.textContent = `${db >= 0 ? "+" : ""}${db.toFixed(1)} dB`;
      out.style.setProperty(
        "--pos", String((db + 12) / 18));
    }
    el?.setAttribute("aria-valuetext", `${db.toFixed(1)} dB`);
  };
  if (el !== null) {
    sync();
    const dragging = (on: boolean): void => {
      wrap?.classList.toggle("dragging", on);
    };
    el.addEventListener("pointerdown", () => dragging(true));
    window.addEventListener("pointerup", () => dragging(false));
    el.addEventListener("input", () => {
      sync();
      applyBrightness();
    });
  }
}

const state = {
  /** The classroom — ONE student for the whole page life (or null). */
  school: null as FlightSchoolShow | null,
  /** The drone attack waves (or null). */
  waves: null as WavesShow | null,
  /** T35 render-side physics client (worker + SAB rings). */
  physics: null as PhysicsClient | null,
  /** Instance 0: the pristine whole AI model loaded from the CSV. */
  brain: null as UnifiedNetworkSnapshot | null,
  /** Stage A frozen backprop-pretrained perception classifiers for the
   *  Astra brain (from the boot dialog). */
  pretrained: null as PretrainedBrain | null,
  /** Instances 1..N: the persistent fine-tuned Student whole models. */
  students: [] as UnifiedNetworkSnapshot[],
  /** Which scenario is running. */
  scenario: "" as string,
  /** The frozen classroom reference (per-maneuver golden scores). */
  golden: null as GoldenLesson[] | null,
  /** The waves master dice (from reference/rng-ref.json). */
  seed: null as { state: string; inc: string } | null,
  acc: 0.0,
  playing: true,
  reportKey: "",
  /** The user pinned an aircraft in the dropdown (stop auto-following). */
  pinned: false,
  /** The camera: where the sky looks, world metres. While tracking is
   *  on it follows the action; a two-finger drag (the trackpad's wheel)
   *  pans it and turns tracking OFF until the view is reset. */
  camera: { x: 0.0, y: 0.0, tracking: true },
  /** The school top-view zoom: metres spanned across the canvas. */
  span: 520.0,
};

/** Attach the queued GPU engine to the pretrained brain whenever both
 *  exist (the renderer device and the graduated Stage A brain). */
function syncGpuPretrained(): void {
  if (gpuTensorEngine !== null && state.pretrained !== null) {
    state.pretrained.attachGpu(gpuTensorEngine);
  }
}

// --- the active world ------------------------------------------------------------

/** The scene of the running scenario. */
function scene(): Scene | null {
  if (state.scenario === WAVES_SCENARIO) {
    return state.waves?.scene ?? null;
  }
  return state.school?.scene ?? null;
}

/** The aircraft to follow: the pinned one, else the action. */
function followTarget(): SceneAircraft | null {
  const world = scene();
  if (world === null) {
    return null;
  }
  if (state.pinned && world.current !== null) {
    return world.current;
  }
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    return world.current;
  }
  const school = state.school;
  if (school === null) {
    return null;
  }
  // ONE aircraft: it is the classroom's whole sky — on the ground or
  // in the air, whoever holds the levers. A manual dropdown pick pins
  // whichever aircraft the person chose (here, always this one).
  return school.flyingEntry;
}/** Keep the scene's selection honest: follow the action unless pinned. */
function autoSelect(): void {
  const world = scene();
  if (world === null || state.pinned) {
    return;
  }
  if (state.scenario === WAVES_SCENARIO) {
    return;                 // the waves keep whatever the dropdown holds
  }
  const target = followTarget();
  if (target !== null && world.current !== target) {
    world.select(target);
  }
}

// --- canvas helpers ---------------------------------------------------------------

/** Size both sidebar panels from the sidebar's own height: each canvas
 *  exactly 3:2, both the same size, the two of them filling the whole
 *  vertical area — so the sidebar (an auto grid column) is exactly as
 *  wide as the panels need and no space is left under the controls. */
/** The sidebar's explicit width once the grip has dragged it (null: the
 *  column sizes itself to its panels). */
let leftWidth: number | null = null;
let mapWidth: number | null = null;
let mapHidden = false;
let plotsHidden = false;
let plotsDataVisible = true;
const frameTiming = new FrameTimingTrace();
let plotVisibility: PlotVisibility = Object.fromEntries(
  PLOT_SECTION_OPTIONS.map((section) => [section.id, true]));
let fullscreenMode = false;
let zenMode = false;
let cockpitZenLayout: ZenCockpitLayout | null = null;

function layoutSidebar(): void {
  const aside = els.cockpit;
  const mfdVisible = fullscreenMode || zenMode;
  if (els.mfd !== null) {
    els.mfd.hidden = !mfdVisible;
  }
  const style = getComputedStyle(aside);
  const padY = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
  const padX = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
  const gap = parseFloat(style.rowGap) || 8.0;
  // The flow children that are not the view: the title head and the
  // foot readout. The controls strip FLOATS on the view now — it is
  // not a row, so the view takes every metre the column has. The MFD is
  // sized explicitly as its own bottom strip, never double-counted here.
  const others = [...aside.children].filter(
    (child): child is HTMLElement =>
      child instanceof HTMLElement
      && !(child instanceof HTMLCanvasElement) && child !== els.cockpitView
      && child !== els.mfd
      && child.offsetHeight > 0);
  const used = others.reduce((sum, child) => sum + child.offsetHeight, 0.0);
  const gaps = gap * others.length;   // head|view and view|foot
  const avail = aside.clientHeight - padY;
  // THE VIEW = THE CURVED WINDSHIELD: the whole content area, split
  // into three seamless panes when the GPU world renders (left, centre,
  // right — the eye at the centre, the side cameras yawed for a
  // continuous projection). One pane only on the CPU path — the
  // reference view keeps the whole width.
  // THE WIDTH LAW (the original anchor, kept): the sidebar is an
  // AUTO grid track — its width follows its content — so the view's
  // width must come from the HEIGHT (the 16:9 law), never from
  // aside.clientWidth (that feeds the track back into itself and
  // collapses the column to a stub). When the GRIP has pinned the
  // column, the pinned width wins and the panes fill it exactly.
  let viewH = Math.max(120.0, avail - used - gaps);
  let viewW = Math.round(viewH * 16 / 9);
  // the grid gives the cockpit the middle flexible track; fill it
  const colW = Math.round(aside.clientWidth - padX);
  if (fullscreenMode || zenMode) {
    viewW = Math.max(2.0, colW);
    // The MFD is a centered instrument bezel over the lower dashboard;
    // the cockpit view and all side viewports keep their full height.
    viewH = Math.max(2.0, avail - used - gaps);
  } else if (colW > 0) {
    if (colW < viewW) {
      viewW = colW;
      viewH = Math.round(viewW * 9 / 16);
    } else {
      viewW = colW;
    }
  }
  const thirds = RENDER_STATE.projection !== "flat"
    && gpuWorld !== null && gpuWorld.ready
    && sideWorlds.length === 2 && sideWorlds.every((w) => w.ready);
  let centreW = viewW;
  let centerX = 0;
  if (thirds) {
    // the three panes tile the view exactly — widths rounded so they
    // SUM to the view (no subpixel seams), the centre keeps the rest
    const wL = Math.floor(viewW / 3.0);
    const wR = Math.floor((viewW - wL) / 2.0);
    const wC = Math.round(viewW - wL - wR);
    centreW = wC;
    centerX = wL;
  }
  if (els.cockpitView !== null) {
    els.cockpitView.style.width = `${Math.round(viewW)}px`;
    els.cockpitView.style.height = `${Math.round(viewH)}px`;
  }
  const stripH = Math.max(48.0,
    Math.min(140.0, Math.round(viewH * 0.22)));
  const stripW = Math.min(viewW, Math.round(centreW * 1.5));
  const stripLeft = Math.round((viewW - stripW) / 2);
  const mfdSize = mfdVisible
    ? mfdDisplaySize(viewH, stripW)
    : { width: 0, height: 0 };
  const hasMfd = mfdVisible && mfdSize.width > 0 && mfdSize.height > 0;
  // All three viewports keep the full cockpit height (no black bar above
  // the cockpit; the middle is not taller than the sides). The whole
  // cockpit overlay renders on top of them at the original cockpit width
  // with rounded shoulders: controls around the centered MFD.
  const panelH = hasMfd
    ? mfdSize.height + 2 * MFD_PANEL_PAD_PX
    : stripH;
  if (thirds) {
    const wL = Math.floor(viewW / 3.0);
    const wR = Math.floor((viewW - wL) / 2.0);
    placeCanvas(els.worldCanvasL, 0, wL, viewH);
    placeCanvas(els.objectsCanvasL, 0, wL, viewH);
    placeCanvas(els.lightCanvasL, 0, wL, viewH);
    placeCanvas(els.glareCanvasL, 0, wL, viewH);
    placeCanvas(els.worldCanvas, centerX, centreW, viewH);
    placeCanvas(els.objectsCanvas, centerX, centreW, viewH);
    placeCanvas(els.lightCanvas, centerX, centreW, viewH);
    placeCanvas(els.cockpitCanvas, centerX, centreW, viewH);
    placeCanvas(els.glareCanvas, centerX, centreW, viewH);
    placeCanvas(els.worldCanvasR, centerX + centreW, wR, viewH);
    placeCanvas(els.objectsCanvasR, centerX + centreW, wR, viewH);
    placeCanvas(els.lightCanvasR, centerX + centreW, wR, viewH);
    placeCanvas(els.glareCanvasR, centerX + centreW, wR, viewH);
    placeCanvas(els.flareCanvas, 0, viewW, viewH);
  } else {
    hideCanvas(els.worldCanvasL);
    hideCanvas(els.worldCanvasR);
    hideCanvas(els.objectsCanvasL);
    hideCanvas(els.objectsCanvasR);
    hideCanvas(els.lightCanvasL);
    hideCanvas(els.lightCanvasR);
    hideCanvas(els.glareCanvasL);
    hideCanvas(els.glareCanvasR);
    placeCanvas(els.worldCanvas, 0, viewW, viewH);
    placeCanvas(els.objectsCanvas, 0, viewW, viewH);
    placeCanvas(els.lightCanvas, 0, viewW, viewH);
    placeCanvas(els.cockpitCanvas, 0, viewW, viewH);
    placeCanvas(els.glareCanvas, 0, viewW, viewH);
    placeCanvas(els.flareCanvas, 0, viewW, viewH);
  }
  // THE WHOLE COCKPIT OVERLAY: original cockpit width, rounded shoulders,
  // rendered on top of the views. In Zen/Fullscreen it holds the MFD
  // bezel centered with button strips and controls around it.
  els.controlsCanvas.style.left = `${stripLeft}px`;
  els.controlsCanvas.style.width = `${Math.round(stripW)}px`;
  els.controlsCanvas.style.height = `${Math.round(panelH)}px`;
  els.controlsCanvas.style.bottom = "0px";
  const mfdPxW = Math.round(mfdSize.width);
  const mfdPxH = Math.round(mfdSize.height);
  cockpitZenLayout = hasMfd
    ? { mfdWidth: mfdPxW, mfdHeight: mfdPxH, activeMapMode: mapMode }
    : null;
  if (els.mfd !== null && els.mfdCanvas !== null) {
    if (hasMfd) {
      els.mfd.style.width = `${mfdPxW}px`;
      els.mfd.style.height = `${mfdPxH}px`;
      els.mfd.style.left = `${Math.round(stripLeft + (stripW - mfdPxW) / 2)}px`;
      els.mfd.style.bottom = `${MFD_PANEL_PAD_PX}px`;
      els.mfd.style.transform = "none";
      const innerW = Math.max(1, mfdPxW - 2 * MFD_BEZEL_CHROME_PX);
      const innerH = Math.max(1, mfdPxH - 2 * MFD_BEZEL_CHROME_PX);
      els.mfdCanvas.style.width = `${innerW}px`;
      els.mfdCanvas.style.height = `${innerH}px`;
      const dpr = window.devicePixelRatio || 1;
      const backingW = Math.max(1, Math.round(innerW * dpr));
      const backingH = Math.max(1, Math.round(innerH * dpr));
      if (els.mfdCanvas.width !== backingW) {
        els.mfdCanvas.width = backingW;
      }
      if (els.mfdCanvas.height !== backingH) {
        els.mfdCanvas.height = backingH;
      }
    } else {
      els.mfd.style.width = "0px";
      els.mfd.style.height = "0px";
    }
  }
}

/** Place one pane canvas inside the view (guarded: an unchanged
 *  placement writes nothing — the drag's layout stays cheap). */
function placeCanvas(canvas: HTMLCanvasElement | null, x: number,
                     w: number, h: number): void {
  if (canvas === null) {
    return;
  }
  if (canvas.style.display === "none") {
    canvas.style.display = "block";
  }
  const left = `${Math.round(x)}px`;
  const width = `${Math.round(w)}px`;
  const height = `${Math.round(h)}px`;
  if (canvas.style.left !== left || canvas.style.width !== width
      || canvas.style.height !== height) {
    canvas.style.left = left;
    canvas.style.width = width;
    canvas.style.height = height;
  }
}

/** Rest one pane: out of the layout entirely. */
function hideCanvas(canvas: HTMLCanvasElement | null): void {
  if (canvas !== null && canvas.style.display !== "none") {
    canvas.style.display = "none";
  }
}

function fitCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function altitudeTint(z: number): string {
  const t = Math.max(0.0, Math.min(1.0, z / 180.0));
  const r = Math.round(30 + (140 - 30) * t);
  const g = Math.round(110 + (235 - 110) * t);
  const b = Math.round(150 + (255 - 150) * t);
  return `rgb(${r},${g},${b})`;
}

function drawDroneTriangle(ctx: CanvasRenderingContext2D, px: number, py: number,
                           heading: number, size: number, fill: string): void {
  ctx.save();
  ctx.translate(px, py);
  // Right-handed FLU top view: +X (north) points UP, +Y (left/west) points
  // LEFT. Heading is CCW, so the triangle (drawn pointing screen-right)
  // rotates by −heading − 90° (Canvas positive rotation is clockwise).
  ctx.rotate(-heading - Math.PI / 2);
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.moveTo(size * 1.6, 0);
  ctx.lineTo(-size, size * 0.8);
  ctx.lineTo(-size * 0.55, 0);
  ctx.lineTo(-size, -size * 0.8);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

// --- the sky -----------------------------------------------------------------------

let mapMode: MapMode = "grid";
let mapPeaksEnabled = true;
const mapLand = new LandUse();
let mapTerrainCache: {
  key: string; canvas: HTMLCanvasElement; frame: TerrainMapFrame;
} | null = null;

/** Draw the map's background layer: grid, topographic or hypsometric. */
function drawMapBackground(ctx: CanvasRenderingContext2D,
                           W: number, H: number,
                           cx: number, cy: number, span: number,
                           sx: (y: number) => number,
                           sy: (x: number) => number): void {
  if (mapMode === "grid") {
    const scale = W / span;
    const halfY = H / 2 / scale;
    ctx.strokeStyle = "#0c2334";
    ctx.lineWidth = 1;
    for (let gy = Math.floor((cy - span / 2) / 50) * 50;
         gy <= cy + span / 2; gy += 50) {
      ctx.beginPath();
      ctx.moveTo(sx(gy), 0);
      ctx.lineTo(sx(gy), H);
      ctx.stroke();
    }
    for (let gx = Math.floor((cx - halfY) / 50) * 50;
         gx <= cx + halfY; gx += 50) {
      ctx.beginPath();
      ctx.moveTo(0, sy(gx));
      ctx.lineTo(W, sy(gx));
      ctx.stroke();
    }
    return;
  }
  if (W <= 0 || H <= 0) {
    return;
  }
  const maxPixels = 60000;
  const rasterScale = Math.min(1,
    Math.sqrt(maxPixels / Math.max(1, W * H)));
  const view = {
    width: W, height: H,
    pixelWidth: Math.max(1, Math.round(W * rasterScale)),
    pixelHeight: Math.max(1, Math.round(H * rasterScale)),
    cameraX: cx, cameraY: cy, span,
  };
  const key = terrainMapKey(mapMode, view);
  if (mapTerrainCache === null || mapTerrainCache.key !== key) {
    const frame = renderTerrainMap(mapMode, mapLand, view,
      { peaks: mapPeaksEnabled });
    const canvas = mapTerrainCache?.canvas ?? document.createElement("canvas");
    canvas.width = frame.width;
    canvas.height = frame.height;
    const octx = canvas.getContext("2d");
    if (octx !== null) {
      const image = octx.createImageData(frame.width, frame.height);
      image.data.set(frame.pixels);
      octx.putImageData(image, 0, 0);
    }
    mapTerrainCache = { key, canvas, frame };
  }
  ctx.drawImage(mapTerrainCache.canvas, 0, 0, W, H);
  drawPeakTriangles(ctx, mapTerrainCache.frame.peaks, sx, sy);
}

/** One reusable live map renderer: the main map panel and the Zen/
 *  Fullscreen MFD both draw through this exact function, sharing the map
 *  mode, camera centre/span, terrain cache, airport, indicators, trails
 *  and swarm links. */
function drawMapCanvas(canvas: HTMLCanvasElement): void {
  const ctx = fitCanvas(canvas);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const world = scene();
  const focus = followTarget() ?? world?.current ?? null;
  if (world === null || W <= 0 || H <= 0) {
    return;
  }
  // follow camera: the selected aircraft stays centred. FROM-SKY top view:
  // north (+X) points up the screen, +Y (left/west) points left.
  // While tracking, the camera rides the action; once a two-finger drag
  // pans the view, it stays where you put it until the view is reset.
  if (state.camera.tracking && focus !== null) {
    state.camera.x = focus.aircraft.body.position.x;
    state.camera.y = focus.aircraft.body.position.y;
  }
  const cx = state.camera.x;
  const cy = state.camera.y;
  const span = state.span;                    // metres across the canvas (zoom)
  const scale = W / span;
  // Right-handed FLU top-down projection: +X (forward) up, +Y (left) left.
  const sx = (y: number) => W / 2 - (y - cy) * scale;
  const sy = (x: number) => H / 2 - (x - cx) * scale;

  // map background: grid, topographic or hypsometric terrain
  drawMapBackground(ctx, W, H, cx, cy, span, sx, sy);

  // Airport footprint stays over the map background in every map mode.
  drawAirportOnMap(ctx, sx, sy, scale);
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    drawWavesSky(ctx, sx, sy, state.waves);
  } else {
    drawSchoolSky(ctx, sx, sy);
  }
  drawMapIndicators(ctx, {
    width: W, height: H, sx, sy, scale,
    cameraX: cx, cameraY: cy,
    aircraft: focus === null ? null : {
      x: focus.aircraft.body.position.x,
      y: focus.aircraft.body.position.y,
    },
  });
}

function drawSky(): void {
  drawMapCanvas(els.sky);
}

/** The MFD map (Zen / Fullscreen): same renderer and camera centre/span
 *  as the map panel, drawn live into the cockpit's bottom strip. */
function drawMfd(): void {
  if (els.mfd === null || els.mfdCanvas === null || els.mfd.hidden) {
    return;
  }
  drawMapCanvas(els.mfdCanvas);
}

/** The classroom's sky: the ONE aircraft's flight path. */
function drawSchoolSky(ctx: CanvasRenderingContext2D,
                       sx: (y: number) => number,
                       sy: (x: number) => number): void {
  const school = state.school!;
  const entry = school.aircraftEntry;
  drawTrail(ctx, entry, sx, sy);
  drawAircraftTop(ctx, entry, sx, sy, 10);
}

/** The waves' sky: every drone's trail, the swarm's connections, and
 *  every machine in the air. */
function drawWavesSky(ctx: CanvasRenderingContext2D,
                     sx: (y: number) => number,
                     sy: (x: number) => number,
                     waves: WavesShow): void {
  // the swarm's mesh: every nearby pair, across waves
  ctx.strokeStyle = "rgba(255,184,74,0.22)";
  ctx.lineWidth = 1;
  for (const link of waves.links()) {
    const a = link.a.aircraft.body.position;
    const b = link.b.aircraft.body.position;
    ctx.beginPath();
    ctx.moveTo(sx(a.y), sy(a.x));
    ctx.lineTo(sx(b.y), sy(b.x));
    ctx.stroke();
  }
  for (const entry of waves.scene.aircraft) {
    drawTrail(ctx, entry, sx, sy);
    drawAircraftTop(ctx, entry, sx, sy, 7);
  }
}

/** One aircraft's flight path, altitude-tinted. */
function drawTrail(ctx: CanvasRenderingContext2D, entry: SceneAircraft,
                   sx: (y: number) => number, sy: (x: number) => number): void {
  if (entry.trail.length < 2) {
    return;
  }
  ctx.lineWidth = 1.8;
  for (let i = 1; i < entry.trail.length; i++) {
    const a = entry.trail[i - 1];
    const b = entry.trail[i];
    ctx.globalAlpha = 0.15 + 0.55 * (i / entry.trail.length);
    ctx.strokeStyle = altitudeTint(b.z);
    ctx.beginPath();
    ctx.moveTo(sx(a.y), sy(a.x));
    ctx.lineTo(sx(b.y), sy(b.x));
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;
}

/** One aircraft from the sky, or its crash site. */
function drawAircraftTop(ctx: CanvasRenderingContext2D, entry: SceneAircraft,
                         sx: (y: number) => number, sy: (x: number) => number,
                         size: number): void {
  const body = entry.aircraft.body;
  const px = sx(body.position.y);
  const py = sy(body.position.x);
  const [fwdX, fwdY] = entry.aircraft.forward;
  const heading = Math.atan2(fwdY, fwdX);
  const deadColour = entry.sunk === true ? "#4aa8ff" : "#ff4a3a";
  drawDroneTriangle(ctx, px, py, heading, size,
                    entry.dead ? deadColour : altitudeTint(body.position.z));
  if (entry.dead) {
    ctx.strokeStyle = deadColour;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px - 6, py - 6);
    ctx.lineTo(px + 6, py + 6);
    ctx.stroke();
  }
  // the selected one wears the ring
  if (scene()?.current === entry) {
    ctx.strokeStyle = "#ffb84a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, size + 6, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

// --- the panel: the selected aircraft's instruments and controls -------------------

function drawPanel(): void {
  const world = scene();
  const entry = world?.current ?? null;
  if (world === null || entry === null) {
    return;
  }
  const view = droneViewOf(entry);
  const foot = view.outOfBounds
    ? "left mission area \u2014 the flight ended in bounds"
    : view.alive
      ? `${altFtOf(view.z).toFixed(0)} ft \u00b7 ` +
        `${view.vs >= 0 ? "+" : ""}${vsHundredsOf(view.vs).toFixed(1)}\u00d7100fpm \u00b7 ` +
        `${mphOf(view.speed).toFixed(0)} mph \u00b7 ` +
        `${rpmOf(view.throttle, view.engineOn).toFixed(0)} rpm`
      : view.sunk
        ? "sunk \u2014 the aircraft is swallowed by bog or water"
        : "crashed \u2014 the flight ended on the ground";
  // THE CURVED WINDSHIELD: the view is three seamless panes — left,
  // centre, right — one eye, one shared focal (the whole view spans
  // the 90° law, so every pane renders at the same px-per-degree and
  // the seams continue the projection), the side cameras yawed by
  // exactly the continuity angle: half the centre pane's span plus
  // half the side pane's span. What the centre pane's edge shows, the
  // side pane's edge continues — a curved projection in three facets.
  const viewW = els.cockpitView !== null
    ? els.cockpitView.clientWidth : 0;
  const centreW = els.cockpitCanvas.clientWidth;
  const sideW = els.worldCanvasL !== null
    ? els.worldCanvasL.clientWidth : 0;
  const paneW = sideW > 0 ? (centreW + sideW) * 0.5 : viewW / 3.0;
  const focal = focalForFov(RENDER_STATE.projection, RENDER_STATE.fov,
    viewW, paneW);
  const viewH = els.cockpitCanvas.clientHeight;
  const stripH = els.controlsCanvas.clientHeight;
  // HUD centre = midpoint between the bottom of the bearing indication
  // (HEADING_INDICATION_BOTTOM) and the top edge of the cockpit panel.
  const centerY = stripH > 0 && stripH < viewH
    ? ((viewH - stripH) + HEADING_INDICATION_BOTTOM) * 0.5 : viewH * 0.5;
  // Shared-device frame gate: all three panes submit at most one frame
  // before waiting for the GPU, preventing Safari's WebGPU queue from
  // building up unbounded work while flying in fullscreen.
  const threePane = RENDER_STATE.projection !== "flat"
    && gpuWorld !== null && gpuWorld.ready
    && sideWorlds.length === 2 && sideWorlds.every((w) => w.ready);
  const leftW = threePane
    ? (els.worldCanvasL?.clientWidth ?? 0) : 0;
  const rightW = threePane
    ? (els.worldCanvasR?.clientWidth ?? 0) : 0;
  const panelCentreW = threePane ? centreW : viewW;
  const layout = {
    projection: (threePane ? RENDER_STATE.projection : "flat") as
      "flat" | "three-view" | "partly-curved",
    viewWidth: viewW,
    viewHeight: viewH,
    centerY,
    focal,
    leftWidth: leftW,
    centreWidth: panelCentreW,
    rightWidth: rightW,
  };
  if (flareCfd !== null && !flareWorkerFailed) {
    const flare = flareCfd.consume();
    if (flare !== null && flareCfd.fresh) {
      flareImageSunX = flare.sunX;
      flareImageSunY = flare.sunY;
      gpuWorld?.setFlareComponents(flare.bytes, flare.count);
      for (const side of sideWorlds) {
        side.setFlareComponents(flare.bytes, flare.count);
      }
    }
  }
  if (viewW > 0) {
    const target = panelSunTarget(view, layout);
    const deltaX = target === null ? 0 : target.x - flareImageSunX;
    const deltaY = target === null ? 0 : target.y - flareImageSunY;
    const setPane = (renderer: GpuWorldRenderer | null | undefined,
                     paneX: number, paneW: number): void => {
      renderer?.setFlarePane(paneX, 0, paneW, viewH);
      renderer?.setFlareDelta(deltaX, deltaY);
    };
    setPane(gpuWorld, threePane ? leftW : 0, panelCentreW);
    setPane(sideWorlds[0], 0, threePane ? leftW : viewW);
    setPane(sideWorlds[1], threePane ? leftW + panelCentreW : 0,
      threePane ? rightW : viewW);
  }
  // Shared-device frame gate: all three panes submit at most one frame
  // before waiting for the GPU, preventing Safari's WebGPU queue from
  // building up unbounded work while flying in fullscreen.
  const gpuDevice = gpuWorld?.gpuDevice ?? null;
  gpuDevice?.beginFrame();
  drawCockpitView(els.cockpitCanvas, undefined, view, [], foot,
                  undefined, els.cockpitFoot, gpuWorld,
                  els.lightCanvas, focal, els.glareCanvas,
                  els.objectsCanvas, centerY);
  const snapshot = astraSnapshotFor(aiSubject().subject);
  drawControlsView(els.controlsCanvas, view, snapshot === null ? null : {
    climb: snapshot.interoceptive.climb,
    descend: snapshot.interoceptive.descend,
    stall: snapshot.interoceptive.stall,
    spinLeft: snapshot.interoceptive.spinLeft,
    spinRight: snapshot.interoceptive.spinRight,
  }, cockpitZenLayout);
  const sideProjection = RENDER_STATE.projection === "three-view"
    ? "three-view" : "partly-curved";
  drawSideViewport(els.worldCanvasL, els.lightCanvasL, view,
                   sideWorlds[0] ?? null, -1, focal, centreW,
                   els.glareCanvasL, els.objectsCanvasL, sideProjection,
                   centerY);
  drawSideViewport(els.worldCanvasR, els.lightCanvasR, view,
                   sideWorlds[1] ?? null, 1, focal, centreW,
                   els.glareCanvasR, els.objectsCanvasR, sideProjection,
                   centerY);
  gpuDevice?.endFrame();
  if (flareCfd !== null && !flareWorkerFailed) {
    flareCfd.setFlare(panelFlareWorkerRequest(view, layout));
    clearFlareCanvas(els.flareCanvas);
  } else {
    drawPanelLensFlare(els.flareCanvas, view, layout);
  }
}

function clearFlareCanvas(canvas: HTMLCanvasElement | null): void {
  if (canvas === null) {
    return;
  }
  const ctx = canvas.getContext("2d");
  if (ctx === null) {
    return;
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// --- narration + status ------------------------------------------------------------

function renderNarration(): void {
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    const waves = state.waves;
    els.narration.textContent =
      `drone attack \u00b7 pair ${waves.pairCount} lifted off \u00b7 ` +
      `${waves.aliveCount} flying \u00b7 the will decides after the mission`;
    els.narration.className = "narration stage-waves";
    els.status.textContent =
      `t ${waves.simSeconds.toFixed(1)}s \u00b7 pair ${waves.pairCount} \u00b7 ` +
      `${waves.aliveCount} flying \u00b7 ${waves.births} born \u00b7 ` +
      `${waves.obituaries} screams heard \u00b7 flock ${waves.flockSize}` +
      ` \u00b7 links ${waves.links().length}` +
      ` \u00b7 singularity ${waves.singularityGoal}` +
      ` (${waves.singularityRounds} rounds)`;
    els.results.hidden = false;
    els.badge.textContent = "";
    els.badge.className = "";
    return;
  }
  const school = state.school;
  if (school === null) {
    return;
  }
  const moment = school.moment;
  els.narration.textContent = moment.narration;
  els.narration.className = moment.sunk
    ? "narration stage-sunk" : `narration stage-${moment.stage}`;
  const attempt = moment.attempt > 1 ? ` \u00b7 attempt ${moment.attempt}` : "";
  const score = school.scores.get(moment.lessonName);
  const scoreText = score === undefined ? "" : ` \u00b7 last flight ${score.toFixed(2)}/6`;
  const intent = moment.flying
    ? ` \u00b7 goal: ${moment.goalName} \u00b7 element: ${moment.elementName}` : "";
  const finishedText = moment.finished ? " \u00b7 flight finished" : "";
  const byText = moment.scoreByInstructor ? " (the instructor's hands)" : "";
  const whoText = `PIC: ${moment.picLabel} at the controls`
    + ` \u00b7 Second Seat: ${moment.secondSeatLabel}`;
  const maneuverText = moment.lessonName.startsWith("free_flight")
    ? moment.lessonName === "free_flight_1500"
      ? "free flight: 1500ft" : "free flight: runway"
    : `maneuver ${moment.lessonIndex}/${moment.lessonCount} \u00b7 ${moment.lessonName}`;
  els.status.textContent =
    `${maneuverText}${attempt}${scoreText}${byText}${intent}${finishedText} \u00b7 t ${moment.seconds.toFixed(1)}s \u00b7 ` +
    whoText;
  els.results.hidden = false;
  updateBadge();
}

// --- the bottom panel's TAB GROUP --------------------------------------------
// Tab 1: the scenario's wiki-style description. Tab 2: the live AI state
// log — one row per decision window of the selected AI, newest on top.

const tabButtons =
  [...document.querySelectorAll<HTMLButtonElement>(".tab")];

/** How many decision rows the live log keeps (newest first). */
const AI_LOG_ROWS = 20;

const tabs = {
  active: "ai" as "wiki" | "ai",
  wikiKey: "",
  /** Which AI the log belongs to (a new subject clears the log). */
  aiKey: "",
  aiLastDecision: -1,
  rows: [] as AiLogRow[],
};

/** One row of the live log. The same state held over many decision
 *  windows collapses into ONE row: firstTick is where it began,
 *  lastTick is where it is now (the tick cell shows both). */
interface AiLogRow {
  firstTick: number;
  lastTick: number;
  /** What makes this row THIS row — labels only, the drifting
 *      shares and the live delta never take part in the identity. */
  key: string;
  /** The row's <td> cells after the tick cell. */
  cells: string;
}

for (const button of tabButtons) {
  button.addEventListener("click", () => {
    tabs.active = button.dataset.tab as "wiki" | "ai";
    for (const other of tabButtons) {
      other.classList.toggle("active", other === button);
    }
    els.tabWiki.hidden = tabs.active !== "wiki";
    els.tabAi.hidden = tabs.active !== "ai";
  });
}

/** The selected AI's state, per scenario: the classroom's student, or
 *  the drone the aircraft dropdown holds. */
function aiSubject(): {
  view: TensorStateView | null;
  subject: { aircraft: Aircraft; tick: number; missionName?: string;
    phaseIndex?: number; snapshot?: UnifiedNetworkSnapshot | null } | null;
  goalName: string;
  delta: HudDelta | null;
  key: string;
  note: string;
} {
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    const waves = state.waves;
    const label = waves.scene.current?.label ?? "";
    return {
      view: waves.selectedStateView,
      subject: waves.selectedMonitorSubject === null ? null
        : { ...waves.selectedMonitorSubject,
            snapshot: waves.selectedModelSnapshot },
      goalName: "free flight",
      delta: waves.carpetDelta,
      key: `waves|${label}`,
      note: "select a flying drone in the aircraft dropdown",
    };
  }
  const school = state.school;
  if (school === null) {
    return { view: null, subject: null, goalName: "", delta: null,
      key: "", note: "" };
  }
  const moment = school.moment;
  return {
    view: school.aircraftStateView,
    subject: school.monitorSubject === null ? null
      : { ...school.monitorSubject,
          snapshot: school.activeModelSnapshot },
    goalName: moment.goalName,
    delta: school.picVsStudentDelta,
    key: `school|${moment.lessonName}|${moment.attempt}`,
    note: moment.finished
      ? `the result holds \u2014 the next attempt begins in a moment`
      : "the aircraft is waiting to fly",
  };
}

/** Read-only Astra monitors, one per observed aircraft (kept small). */
const astraMonitors = new Map<object, AstraMonitor>();
const astraSnapshots = new Map<object, UnifiedNetworkSnapshot | null>();
function astraSnapshotFor(
  subject: { aircraft: Aircraft; tick: number; missionName?: string;
    phaseIndex?: number; snapshot?: UnifiedNetworkSnapshot | null } | null,
): AstraSnapshot | null {
  if (NO_AI) {
    return null;
  }
  if (state.physics !== null) {
    return state.physics.astraSnapshot;
  }
  if (subject === null) {
    return null;
  }
  let monitor = astraMonitors.get(subject.aircraft);
  if (monitor === undefined) {
    monitor = new AstraMonitor(DEFAULT_PROFILE, undefined, state.pretrained,
      subject.snapshot ?? null);
    astraMonitors.set(subject.aircraft, monitor);
    astraSnapshots.set(subject.aircraft, subject.snapshot ?? null);
    if (astraMonitors.size > 64) {
      const oldest = astraMonitors.keys().next().value;
      if (oldest !== undefined) {
        astraMonitors.delete(oldest);
        astraSnapshots.delete(oldest);
      }
    }
  } else if (astraSnapshots.get(subject.aircraft) !== (subject.snapshot ?? null)) {
    astraSnapshots.set(subject.aircraft, subject.snapshot ?? null);
    monitor.setSnapshot(subject.snapshot ?? null);
  }
  return monitor.update(subject.aircraft, subject.tick,
    subject.missionName, subject.phaseIndex);
}

/** A class label split for display: the text, and the parenthetical
 *  detail that belongs on the grey row below it ("accelerating
 *  descent" / "(gaining speed, losing altitude)"). */
function splitLabel(label: string): { main: string; detail: string } {
  const at = label.indexOf(" (");
  if (at < 0) {
    return { main: label, detail: "" };
  }
  return { main: label.slice(0, at), detail: label.slice(at + 1) };
}

/** The grey detail line (empty when the label has no parenthetical). */
function detailLine(detail: string): string {
  return detail === "" ? "" : `<div class="dom">${detail}</div>`;
}

/** Minimal HTML escaping for label text rendered into table cells. */
function esc(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/** Wrap a highlighted token in the probability-highlight span. */
function probHighlight(text: string): string {
  return `<span class="prob-highlight">${esc(text)}</span>`;
}

/** Highlight the first (highest-probability) class on a summary line. */
function highlightLine(line: string): string {
  const colon = line.indexOf(": ");
  if (colon >= 0) {
    const prefix = esc(line.slice(0, colon + 2));
    const parts = line.slice(colon + 2).split(" \u00b7 ");
    const first = parts.shift() ?? "";
    if (first.includes("%")) {
      const match = /^(\S+)\s+(\d+%)$/.exec(first);
      const rest = parts.length > 0
        ? ` \u00b7 ${esc(parts.join(" \u00b7 "))}` : "";
      if (match !== null) {
        return `${prefix}${probHighlight(match[1])} ${esc(match[2])}${rest}`;
      }
      return `${prefix}${probHighlight(first)}${rest}`;
    }
  }
  return esc(line);
}

/** Highlight a whole value after the first colon (fallback for non-% axes). */
function highlightAfterColon(line: string): string {
  const colon = line.indexOf(": ");
  if (colon < 0) return probHighlight(line);
  return `${esc(line.slice(0, colon + 2))}` +
    `${probHighlight(line.slice(colon + 2))}`;
}

/** Highlight the token at a raw substring position. */
function highlightToken(line: string, token: string): string {
  const at = line.indexOf(token);
  if (at < 0) return esc(line);
  return `${esc(line.slice(0, at))}${probHighlight(token)}` +
    `${esc(line.slice(at + token.length))}`;
}

/** One Astra tensor cell: tensor name, then each output axis's live
 *  dominant class / value (or explicit unknown), with the highest
 *  probability output highlighted. Every non-ignored tensor gets at
 *  least one highlighted output. */
function astraTensorCell(tensor: AstraTensorView): string {
  const lines = tensor.lines;
  const rendered: string[] = [];
  const highlighted: boolean[] = [];
  for (const line of lines) {
    const html = highlightLine(line);
    rendered.push(html);
    highlighted.push(html !== esc(line));
  }
  if (tensor.id === "InteroceptiveTensor") {
    let maxIndex = -1;
    let maxValue = -1;
    lines.forEach((line, index) => {
      const match = /(\d+)%$/.exec(line);
      const value = match === null ? -1 : Number(match[1]);
      if (value > maxValue) { maxValue = value; maxIndex = index; }
    });
    if (maxIndex >= 0) {
      const line = lines[maxIndex]!;
      const match = /^(\S+)\s+(\d+%)$/.exec(line);
      rendered[maxIndex] = match === null ? probHighlight(line)
        : `${probHighlight(match[1])} ${esc(match[2])}`;
      highlighted[maxIndex] = true;
    }
  } else if (tensor.id === "ManoeuvreTensor") {
    const index = lines.findIndex((line) => line.startsWith("manoeuvre:"));
    if (index >= 0) {
      rendered[index] = highlightAfterColon(lines[index]!);
      highlighted[index] = true;
    }
  } else if (tensor.id === "IntuitionTensor") {
    const index = lines.findIndex((line) => line.startsWith("urgency:"));
    if (index >= 0) {
      rendered[index] = highlightAfterColon(lines[index]!);
      highlighted[index] = true;
    }
  } else if (tensor.id === "TemporalTensor") {
    let maxIndex = -1;
    let maxToken = "";
    let maxValue = -1;
    lines.forEach((line, index) => {
      const match = /max\s+([0-9.]+)/.exec(line);
      const value = match === null ? -1 : Number(match[1]);
      if (value > maxValue) {
        maxValue = value;
        maxIndex = index;
        maxToken = match?.[0] ?? "";
      }
    });
    if (maxIndex >= 0 && maxToken !== "") {
      rendered[maxIndex] = highlightToken(lines[maxIndex]!, maxToken);
      highlighted[maxIndex] = true;
    }
  } else if (tensor.id === "ExecutiveTensor") {
    let bestLine = -1;
    let bestToken = "";
    let bestValue = -1;
    lines.forEach((line, index) => {
      for (const match of line.matchAll(/([XYRT])\s+(-?\d+(?:\.\d+)?)/g)) {
        const value = Math.abs(Number(match[2]));
        if (value > bestValue) {
          bestValue = value;
          bestLine = index;
          bestToken = match[0];
        }
      }
    });
    if (bestLine >= 0 && bestToken !== "") {
      rendered[bestLine] = highlightToken(lines[bestLine]!, bestToken);
      highlighted[bestLine] = true;
    }
  }
  if (lines.length > 0 && !highlighted.some(Boolean)) {
    rendered[0] = highlightAfterColon(lines[0]!);
  }
  const html = rendered.map((line, index) => {
    const wraps = tensor.id === "ManoeuvreTensor"
      && (lines[index] ?? "").startsWith("parameters:");
    return `<div${wraps ? ' class="wrap-line"' : ''}>${line}</div>`;
  }).join("");
  return `<td title="${esc(tensor.shape)}">` +
    `<div class="cls">${esc(tensor.id)}</div>` +
    `<div class="dom">${html}</div></td>`;
}

/** The log's header: tick, then every unified tensor. */
const AI_TABLE_HEAD =
  "<thead><tr><th>tick</th>" +
  UNIFIED_TENSOR_IDS.map((id) => `<th>${id}</th>`).join("") +
  "</tr></thead>";

/** One log row for one decision window of the unified monitor. */
function astraRowCells(snapshot: AstraSnapshot): string {
  return snapshot.tensors.map(astraTensorCell).join("");
}

/** The row's identity: qualitative state only (labels, not drifting
 *  shares), so a held state collapses into one row. */
function astraRowKey(snapshot: AstraSnapshot): string {
  return snapshot.tensors.map((tensor) =>
    `${tensor.id}:${tensor.lines.join(";")}`).join("|");
}

/** The tick cell: the current tick, and — once the row has spanned more
 *  than one window — the first tick it held this state, in braces. */
function tickCellOf(row: AiLogRow): string {
  const origin = row.lastTick === row.firstTick ? "" :
    `<br><span class="dom">(${row.firstTick})</span>`;
  return `<td>${row.lastTick}${origin}</td>`;
}

/** Render both tabs (cheap guards: only redraw on real change). */
function renderTabs(): void {
  // TAB 1 — the wiki.
  let wiki: { title: string; goal: string; elements: readonly string[];
              goals: readonly string[] } | null = null;
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    wiki = state.waves.wiki;
  } else if (state.school !== null) {
    wiki = state.school.wiki;
  }
  if (wiki !== null) {
    const key = `${wiki.title}|${wiki.elements.join(">")}`;
    if (key !== tabs.wikiKey) {
      tabs.wikiKey = key;
      els.tabWiki.innerHTML =
        `<h3>${wiki.title}</h3>` +
        `<p>${wiki.goal}</p>` +
        `<p class="chain">elements: ${wiki.elements.join(" \u2192 ")}</p>` +
        `<p>known goals:</p>` +
        `<ul>${wiki.goals.map((g) => {
          const entry = splitLabel(g);
          return `<li>${entry.main}${detailLine(entry.detail)}</li>`;
        }).join("")}</ul>`;
    }
  }
  if (NO_AI) {
    // No AI/tensor logs, but the physics plots (controls + surface AoA) stay.
    const trace = state.school?.controlTrace ?? null;
    plotsDataVisible = trace !== null;
    syncPlotsVisibility();
    if (trace !== null) {
      drawControlCharts(els.aiControlsChart, trace, frameTiming,
        plotVisibility);
    }
    return;
  }
  // TAB 2 — the live AI state log (all Astra tensors, read-only monitor).
  const subject = aiSubject();
  if (subject.key !== tabs.aiKey) {
    tabs.aiKey = subject.key;
    tabs.rows.length = 0;
    tabs.aiLastDecision = -1;
  }
  const snapshot = astraSnapshotFor(subject.subject);
  if (snapshot !== null && snapshot.decisionCount !== tabs.aiLastDecision) {
    tabs.aiLastDecision = snapshot.decisionCount;
    const key = astraRowKey(snapshot);
    const cells = astraRowCells(snapshot);
    const head = tabs.rows[0];
    if (head !== undefined && head.key === key) {
      // the SAME state, held another window: no new row, the span grows
      head.lastTick = snapshot.decisionCount;
      head.cells = cells;
    } else {
      tabs.rows.unshift({
        firstTick: snapshot.decisionCount,
        lastTick: snapshot.decisionCount,
        key,
        cells,
      });
      if (tabs.rows.length > AI_LOG_ROWS) {
        tabs.rows.length = AI_LOG_ROWS;
      }
    }
  }
  // The chart is a separate panel above the table, so the log's keyed
  // innerHTML update never destroys its canvas or its 10 ms history.
  const trace = state.scenario === WAVES_SCENARIO
    ? state.waves?.controlTrace ?? null
    : state.school?.controlTrace ?? null;
  plotsDataVisible = trace !== null;
  syncPlotsVisibility();
  if (trace !== null) {
    drawControlCharts(els.aiControlsChart, trace, frameTiming,
      plotVisibility);
  }
  const bodyHtml = tabs.rows.length > 0
    ? `<table>${AI_TABLE_HEAD}<tbody>` +
      `${tabs.rows.map((r) => `<tr>${tickCellOf(r)}${r.cells}</tr>`).join("")}` +
      `</tbody></table>`
    : `<p class="chain">${subject.note}</p>`;
  const bodyKey = `${tabs.rows.length}|${tabs.aiLastDecision}|${subject.note}|` +
                  `${tabs.rows[0]?.lastTick ?? -1}`;
  if (els.aiTable.dataset.key !== bodyKey) {
    els.aiTable.dataset.key = bodyKey;
    els.aiTable.innerHTML = bodyHtml;
  }
}

function updateBadge(): void {
  const school = state.school;
  if (school === null || state.scenario === WAVES_SCENARIO
      || isFreeFlightScenario(state.scenario)) {
    els.badge.textContent = "";
    els.badge.className = "";
    return;
  }
  // No golden reference yet: nothing to compare, and reportRows must
  // not walk every lesson just to render an empty badge.
  const golden = state.golden;
  if (golden === null || golden.length === 0) {
    els.badge.textContent = "";
    els.badge.className = "";
    return;
  }
  // Live against the frozen reference: every maneuver the student has
  // already repeated is compared as it happens.
  const graded = school.reportRows(golden)
    .filter((r) => r.exact !== null);
  if (graded.length === 0) {
    els.badge.textContent = "";
    els.badge.className = "";
    return;
  }
  const exact = graded.every((r) => r.exact === true);
  els.badge.textContent = exact
    ? `golden: \u2713 bit-exact so far (${graded.length})`
    : "golden: \u2717 mismatch";
  els.badge.className = exact ? "ok" : "bad";
}

// --- the aircraft dropdown ----------------------------------------------------------

/** Refresh the aircraft dropdown from the scene (labels are stable). */
function refreshAircraftDropdown(): void {
  const world = scene();
  if (world === null) {
    els.aircraft.innerHTML = "";
    return;
  }
  const labels = world.aircraft.map((e) => e.label);
  const key = labels.join("|");
  if (els.aircraft.dataset.key !== key) {
    els.aircraft.dataset.key = key;
    els.aircraft.innerHTML = labels
      .map((label) => `<option value="${label}">${label}</option>`)
      .join("");
  }
  const current = world.current;
  if (current !== null && els.aircraft.value !== current.label) {
    els.aircraft.value = current.label;
  }
}

// --- the in-flight readiness overlay (T19) -------------------------------------------

let flightLoadingVisible = false;
let flightLoadingShownAt = 0;
let flightLoadingFirstFrame = false;
let flightLoadingEntryPending = false;
let flightLoadingTimeoutTimer: ReturnType<typeof setTimeout> | null = null;
let flightLoadingFadeTimer: ReturnType<typeof setTimeout> | null = null;

/** Let the browser paint the current DOM (e.g. the readiness overlay)
 *  before a synchronous world rebuild blocks the main thread. */
function nextPaint(): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (): void => {
      if (settled) {
        return;
      }
      settled = true;
      resolve();
    };
    requestAnimationFrame(() => requestAnimationFrame(finish));
    setTimeout(finish, 120);
  });
}

/** Show the dimmed readiness overlay for a new in-flight entry. */
function showFlightLoading(): void {
  const overlay = els.flightLoading;
  if (overlay === null) {
    return;
  }
  if (flightLoadingTimeoutTimer !== null) {
    clearTimeout(flightLoadingTimeoutTimer);
    flightLoadingTimeoutTimer = null;
  }
  if (flightLoadingFadeTimer !== null) {
    clearTimeout(flightLoadingFadeTimer);
    flightLoadingFadeTimer = null;
  }
  overlay.hidden = false;
  overlay.classList.remove("fading", "hidden");
  overlay.setAttribute("aria-hidden", "false");
  if (els.flightLoadingTitle !== null) {
    els.flightLoadingTitle.textContent = FLIGHT_LOADING_PREPARING_TITLE;
  }
  if (els.flightLoadingSub !== null) {
    els.flightLoadingSub.textContent = FLIGHT_LOADING_SUBTITLE;
  }
  if (els.flightLoadingFill !== null) {
    els.flightLoadingFill.style.width = "0%";
  }
  if (els.flightLoadingProgress !== null) {
    els.flightLoadingProgress.setAttribute("aria-valuenow", "0");
  }
  flightLoadingVisible = true;
  flightLoadingFirstFrame = false;
  flightLoadingEntryPending = true;
  flightLoadingShownAt = performance.now();
  // Safety timeout: the overlay can never hang even if the world/frame loop
  // fails or a GPU device stalls forever.
  flightLoadingTimeoutTimer = setTimeout(() => {
    flightLoadingTimeoutTimer = null;
    refreshFlightLoading(performance.now());
  }, FLIGHT_LOADING_TIMEOUT_MS + 25);
  refreshFlightLoading(flightLoadingShownAt);
}

let delayedRevealTimer: ReturnType<typeof setTimeout> | null = null;
let delayedRevealSeq = 0;

/** Start a 1 s delayed Rendering reveal. Fast switches finish before the
 *  timer fires and skip the overlay entirely. */
function beginDelayedFlightLoading(): { token: number; startedAt: number } {
  const token = ++delayedRevealSeq;
  const startedAt = performance.now();
  if (delayedRevealTimer !== null) {
    clearTimeout(delayedRevealTimer);
    delayedRevealTimer = null;
  }
  if (!flightLoadingVisible) {
    delayedRevealTimer = setTimeout(() => {
      delayedRevealTimer = null;
      if (token === delayedRevealSeq && !flightLoadingVisible) {
        showFlightLoading();
      }
    }, FLIGHT_LOADING_SHOW_DELAY_MS);
  }
  return { token, startedAt };
}

/** Cancel the delay timer; reveal now only if the work already took at
 *  least the delay (the main thread was blocked and could not paint it). */
function settleDelayedFlightLoading(state: {
  token: number; startedAt: number;
}): boolean {
  if (state.token !== delayedRevealSeq) {
    return flightLoadingVisible;
  }
  if (delayedRevealTimer !== null) {
    clearTimeout(delayedRevealTimer);
    delayedRevealTimer = null;
  }
  if (!flightLoadingVisible
      && performance.now() - state.startedAt >= FLIGHT_LOADING_SHOW_DELAY_MS) {
    showFlightLoading();
  }
  return flightLoadingVisible;
}

/** The new world is installed: allow the next rendered frame to settle
 *  the readiness gate. */
function completeFlightEntry(): void {
  flightLoadingEntryPending = false;
  flightLoadingFirstFrame = false;
  refreshFlightLoading(performance.now());
}

let flightEntryFrameWaiters: Array<() => void> = [];

function waitForFlightEntryFrame(): Promise<void> {
  if (!flightLoadingVisible) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    flightEntryFrameWaiters.push(resolve);
  });
}

function resolveFlightEntryFrameWaiters(): void {
  const waiters = flightEntryFrameWaiters;
  flightEntryFrameWaiters = [];
  for (const resolve of waiters) {
    resolve();
  }
}

function hideFlightLoading(): void {
  const overlay = els.flightLoading;
  if (overlay === null || !flightLoadingVisible) {
    return;
  }
  flightLoadingVisible = false;
  resolveFlightEntryFrameWaiters();
  if (flightLoadingTimeoutTimer !== null) {
    clearTimeout(flightLoadingTimeoutTimer);
    flightLoadingTimeoutTimer = null;
  }
  overlay.setAttribute("aria-hidden", "true");
  overlay.classList.remove("indeterminate");
  overlay.classList.add("fading");
  if (els.flightLoadingFill !== null) {
    els.flightLoadingFill.style.width = "100%";
  }
  if (els.flightLoadingProgress !== null) {
    els.flightLoadingProgress.setAttribute("aria-valuenow", "100");
  }
  flightLoadingFadeTimer = setTimeout(() => {
    flightLoadingFadeTimer = null;
    overlay.classList.remove("fading");
    overlay.classList.add("hidden");
    overlay.hidden = true;
  }, 320);
}

/** Delayed reveal for scenario/time switches: wait the delay before
 *  showing the overlay; cancel it if the next frame renders in time. */
let delayedLoadingPending = false;
let delayedLoadingTimer: ReturnType<typeof setTimeout> | null = null;

function scheduleDelayedFlightLoading(): void {
  if (flightLoadingVisible) {
    return;
  }
  delayedLoadingPending = true;
  if (delayedLoadingTimer !== null) {
    clearTimeout(delayedLoadingTimer);
  }
  delayedLoadingTimer = setTimeout(() => {
    delayedLoadingTimer = null;
    if (delayedLoadingPending) {
      showFlightLoading();
    }
  }, FLIGHT_LOADING_SHOW_DELAY_MS);
}

function finishDelayedFlightLoading(): void {
  if (!delayedLoadingPending) {
    return;
  }
  delayedLoadingPending = false;
  if (delayedLoadingTimer !== null) {
    clearTimeout(delayedLoadingTimer);
    delayedLoadingTimer = null;
  }
  if (flightLoadingVisible) {
    completeFlightEntry();
  }
}

function refreshFlightLoading(nowMs: number): void {
  if (!flightLoadingVisible) {
    return;
  }
  const elapsedMs = nowMs - flightLoadingShownAt;
  const status = flightReadiness({
    gpuAttempted: true,
    gpuReady: gpuWorld !== null && gpuWorld.ready,
    gpuUnavailable: gpuWorldUnavailable,
    sidesAttempted: gpuWorld !== null,
    sidesReady: sideWorldsReady && sideWorlds.length === 2
      && sideWorlds.every((world) => world.ready),
    sidesUnavailable: sideWorldsUnavailable,
    needsSides: RENDER_STATE.projection !== "flat",
    firstFrame: flightLoadingFirstFrame && !flightLoadingEntryPending,
    elapsedMs,
    timeoutMs: FLIGHT_LOADING_TIMEOUT_MS,
  });
  const overlay = els.flightLoading;
  if (overlay !== null) {
    overlay.classList.toggle("indeterminate", status.indeterminate);
  }
  if (els.flightLoadingTitle !== null) {
    els.flightLoadingTitle.textContent = status.title;
  }
  if (els.flightLoadingSub !== null) {
    els.flightLoadingSub.textContent = status.subtitle;
  }
  if (els.flightLoadingFill !== null && !status.indeterminate) {
    els.flightLoadingFill.style.width =
      `${Math.round(status.progress * 100)}%`;
  }
  if (els.flightLoadingProgress !== null) {
    els.flightLoadingProgress.setAttribute("aria-valuenow",
      String(Math.round(status.progress * 100)));
  }
  if (status.ready && elapsedMs >= FLIGHT_LOADING_MIN_VISIBLE_MS) {
    hideFlightLoading();
  }
}

// --- the clock -----------------------------------------------------------------------

let frameRunning = false;
let frameIntervalId: ReturnType<typeof setInterval> | null = null;
let frameLoopGeneration = 0;
let rafPending = false;
let lastPhysicsSpeed = Number.NaN;
let lastWaterMapPickMs = -Infinity;

/** Render only: snapshot decode + drawing/UI/panels. Physics and AI run
 *  in the dedicated Physics Thread worker. */
function renderFrame(_ts: number): void {
  const startTime = performance.now();
  const speed = Number(els.speed.value);
  if (speed !== lastPhysicsSpeed) {
    lastPhysicsSpeed = speed;
    state.physics?.sendCommand({ type: "speed", value: speed });
  }
  state.physics?.consumeSnapshot();
  if (lsystems !== null && renderFeatures.lsystems) {
    const target = followTarget();
    const camX = target?.aircraft.body.position.x ?? state.camera.x;
    const camY = target?.aircraft.body.position.y ?? state.camera.y;
    lsystems.setCamera(camX, camY, renderFeatures.hexTerrain,
      renderFeatures.erosion);
  }
  if (waterCfd !== null && wavesEnabled
      && startTime - lastWaterMapPickMs >= waterPickMs) {
    lastWaterMapPickMs = startTime;
    const target = followTarget();
    const camX = target?.aircraft.body.position.x ?? state.camera.x;
    const camY = target?.aircraft.body.position.y ?? state.camera.y;
    waterCfd.setCamera(camX, camY,
      nearHalfForRenderRange(RENDER_STATE.renderRange));
    const waterMap = waterCfd.consume();
    if (waterMap !== null && waterCfd.fresh) {
      gpuWorld?.setWaterMap(waterMap);
      for (const side of sideWorlds) {
        side.setWaterMap(waterMap);
      }
    }
  }
  autoSelect();
  layoutSidebar();
  layoutBottom();
  drawSky();
  drawMfd();
  drawPanel();
  finishDelayedFlightLoading();
  renderNarration();
  renderTabs();
  refreshAircraftDropdown();
  refreshSeatingDropdowns();
  refreshScenarioDropdown();
  updateCorrectionDownloads();
  if (flightLoadingVisible) {
    if (!flightLoadingEntryPending && !flightLoadingFirstFrame) {
      flightLoadingFirstFrame = true;
      resolveFlightEntryFrameWaiters();
    }
    refreshFlightLoading(performance.now());
  }
  const endTime = performance.now();
  const frameRenderTime = endTime - startTime;
  const targetRenderTime = RENDER_STATE.fpsCap > 0
    ? 1000 / RENDER_STATE.fpsCap : 0;
  const sleepTime = targetRenderTime > 0
    ? Math.max(0, targetRenderTime - frameRenderTime) : 0;
  const physicsErrorCount = state.physics?.physicsErrorCount ?? 0;
  frameTiming.setWorkerTimings(
    state.physics?.physicsPumpMs ?? 0,
    waterCfd?.pumpMs ?? 0,
    lsystems?.renderMs ?? 0,
    flareCfd?.pumpMs ?? 0);
  frameTiming.sample(frameRenderTime, sleepTime, physicsErrorCount);
}

/** One frame preparation: request one rAF render. In capped mode the
 *  setInterval drives this; Off re-arms after each render. Physics/AI
 *  live in the Physics Thread worker. */
function prepareNextFrame(f: (ts: number) => void): void {
  if (!frameRunning || rafPending) {
    return;
  }
  const generation = frameLoopGeneration;
  rafPending = true;
  requestAnimationFrame((ts) => {
    if (generation !== frameLoopGeneration) {
      return;
    }
    rafPending = false;
    if (!frameRunning) {
      return;
    }
    f(ts);
    if (RENDER_STATE.fpsCap <= 0 && generation === frameLoopGeneration) {
      prepareNextFrame(renderFrame);
    }
  });
}

function clearFrameScheduler(): void {
  frameLoopGeneration += 1;
  if (frameIntervalId !== null) {
    clearInterval(frameIntervalId);
    frameIntervalId = null;
  }
  rafPending = false;
}

function startFrameScheduler(): void {
  clearFrameScheduler();
  if (!frameRunning) {
    return;
  }
  if (RENDER_STATE.fpsCap > 0) {
    frameIntervalId = setInterval(() => prepareNextFrame(renderFrame), 1000 / RENDER_STATE.fpsCap);
  } else {
    prepareNextFrame(renderFrame);
  }
}

function resetFrameClock(): void {
  if (frameRunning && !document.hidden) {
    startFrameScheduler();
  } else {
    clearFrameScheduler();
  }
}

function ensureFrameLoop(): void {
  if (frameRunning) {
    return;
  }
  frameRunning = true;
  startFrameScheduler();
}

// --- scenario plumbing ----------------------------------------------------------------

/** Switch the running scenario. The classroom's ONE student and the
 *  waves each keep living across switches — resuming is not restarting.
 *  The chosen maneuver begins: the instructor demonstrates and the
 *  student launches 10 s behind it. */
async function applyScenario(id: string): Promise<void> {
  state.scenario = id;
  els.scenario.value = id;
  if (els.fullscreenScenario !== null) {
    els.fullscreenScenario.value = id;
  }
  applyScenarioDefaults(id);
  state.pinned = false;
  state.reportKey = "";
  state.camera.tracking = true;   // a fresh world: the view follows the action
  state.physics?.sendCommand({ type: "scenario", id });
  els.next.disabled = id === WAVES_SCENARIO || isFreeFlightScenario(id);
  state.playing = true;
  state.physics?.sendCommand({ type: "play", playing: true });
  els.play.textContent = "\u23f8 pause";
}

let scenarioSwitchSeq = 0;

/** Switch scenario asynchronously. The Rendering overlay waits a full
 *  second before appearing and is skipped entirely when the switch and
 *  first frame finish before then. If it does appear, it stays up until
 *  the first frame of the new world has rendered. */
async function setScenario(id: string): Promise<void> {
  const seq = ++scenarioSwitchSeq;
  const reveal = beginDelayedFlightLoading();
  await nextPaint();
  if (seq !== scenarioSwitchSeq) {
    return;
  }
  await applyScenario(id);
  if (seq !== scenarioSwitchSeq) {
    return;
  }
  if (settleDelayedFlightLoading(reveal)) {
    completeFlightEntry();
    await waitForFlightEntryFrame();
  }
}

/** The developer's fast path: ?boot=skip — no offline pre-learning,
 *  a fresh untrained brain, straight into the live world (the classroom's
 *  student and every newborn drone fly on beginner's luck). */
const BOOT_SKIP =
  new URLSearchParams(location.search).get("boot") === "skip";

/** The physics-only fast path: ?no_ai=1 — no weights, no training,
 *  no tensors, no AI decisions; only the human pilot at the controls. */
const NO_AI =
  new URLSearchParams(location.search).get("no_ai") === "1";

/** Play-session telemetry: auto-on for ?no_ai=1, opt-in with ?record=1. */
const RECORD =
  NO_AI || new URLSearchParams(location.search).get("record") === "1";
const playRecorder: PlayRecorder | null = RECORD ? new PlayRecorder() : null;
(window as unknown as { __skynerdPlay?: PlayRecorder }).__skynerdPlay
  = playRecorder ?? undefined;

/** Resolves when the splash starts fading so the readiness overlay can
 *  appear on top of it while the world builds. */
let resolveSplashDismissed: (() => void) | null = null;
const splashDismissed = new Promise<void>((resolve) => {
  resolveSplashDismissed = resolve;
});
function markSplashDismissed(): void {
  if (resolveSplashDismissed !== null) {
    const resolve = resolveSplashDismissed;
    resolveSplashDismissed = null;
    resolve();
  }
}

/** Released by boot() only after every required preload succeeds. Until
 *  then the splash stays up (and clicks cannot skip the preload). */
let releaseSplashGate: (() => void) | null = null;
const splashPreloadGate = new Promise<void>((resolve) => {
  releaseSplashGate = resolve;
});
function allowSplashDismiss(): void {
  if (releaseSplashGate !== null) {
    const resolve = releaseSplashGate;
    releaseSplashGate = null;
    resolve();
  }
}

function showBootFailure(error: unknown): void {
  const message = error instanceof Error ? error.message : String(error);
  els.status.textContent = `boot failed: ${message}`;
  const status = els.splash?.querySelector<HTMLElement>(".splash-status")
    ?? null;
  if (status !== null) {
    status.textContent = `failed to load: ${message}`;
    status.classList.add("error");
  }
}

/** THE SPLASH SCREEN: the poster's own moment — the page loads behind
 *  the full-bleed splash.png and stays there until boot() confirms the
 *  instructor metadata and network weights have preloaded successfully.
 *  It then holds a beat and fades out while the Rendering overlay shows
 *  on top of it. The developer's ?boot=skip fast path never sees it. */
(function mountSplash(): void {
  const splash = els.splash;
  if (splash === null) { markSplashDismissed(); return; }
  if (BOOT_SKIP) {
    splash.classList.add("gone");
    markSplashDismissed();
    return;
  }
  let clock: ReturnType<typeof setTimeout> | null = null;
  let dismissed = false;
  let gateOpen = false;
  let clicked = false;
  const dismiss = (): void => {
    if (dismissed || !gateOpen) { return; }
    dismissed = true;
    if (clock !== null) { clearTimeout(clock); }
    splash.classList.add("fading");
    markSplashDismissed();
    setTimeout(() => {
      splash.classList.add("gone");
    }, 900);
  };
  splash.addEventListener("click", () => {
    clicked = true;
    dismiss();
  });
  void splashPreloadGate.then(() => {
    gateOpen = true;
    if (clicked) {
      dismiss();
      return;
    }
    clock = setTimeout(dismiss, 2600);
  });
})();

/** Skip mode's world: a new classroom around a beginner's brain — the
 *  same world shape bootTraining lands, minus the training. */
async function startUntrainedWorld(): Promise<void> {
  const reveal = beginDelayedFlightLoading();
  await nextPaint();
  const brain = getAiBaselineSnapshot();
  if (brain === null) {
    throw new Error("unified network weights not loaded");
  }
  const students = Array.from({ length: PRETRAIN_STUDENTS },
    () => cloneUnifiedSnapshot(brain));
  state.brain = brain;
  state.students = students;
  state.pretrained = null;
  state.golden = [];
  state.physics?.terminate();
  const client = await PhysicsClient.create({
    seed: state.seed,
    brain,
    students,
    aiEnabled: !NO_AI,
    instructorData: getInstructorData(),
  });
  state.physics = client;
  state.school = client.school as unknown as FlightSchoolShow;
  state.waves = client.waves as unknown as WavesShow;
  if (NO_AI) {
    state.school.setSeating("player", "none");
  }
  populateScenarioDropdown(client.lessonNames);
  populateSeatingDropdowns(students.length);
  els.boot.classList.add("hidden");
  ensureFrameLoop();
  settleDelayedFlightLoading(reveal);
  await setScenario(els.scenario.value || DEFAULT_SCENARIO);
}

/** The restart button: start the CURRENT SCENARIO over — and only
 *  it. The student's trained brain, the golden reference, and the
 *  waves all stay alive; the chosen maneuver (or the drone waves)
 *  simply begins again from its start. A full world reset (new brain,
 *  new boot) is the scenario dropdown's job, not this button's. */
function restart(): void {
  state.reportKey = "";
  state.camera.tracking = true;
  state.physics?.sendCommand({ type: "restart" });
}

function populateScenarioDropdown(lessons: readonly string[]): void {
  const html = scenarioOptions(lessons)
    .map((option) => `<option value="${option.value}">${option.label}</option>`)
    .join("");
  els.scenario.innerHTML = html;
  els.scenario.value = DEFAULT_SCENARIO;
  if (els.fullscreenScenario !== null) {
    els.fullscreenScenario.innerHTML = html;
    els.fullscreenScenario.value = DEFAULT_SCENARIO;
  }
}

/** The two independent in-flight dropdowns: PIC and Student. */
function renderSeatOptions(options: readonly {
  value: string; label: string; title?: string;
}[]): string {
  return options.map((option) =>
    `<option value="${option.value}"`
    + `${option.title ? ` title="${option.title}"` : ""}>`
    + `${option.label}</option>`).join("");
}

function populateSeatingDropdowns(studentCount: number): void {
  const defaultPic = NO_AI ? "player" : DEFAULT_PIC;
  const defaultSecond = NO_AI ? "none" : DEFAULT_SECOND_SEAT;
  const pic = picUserChosen ? els.pic.value : defaultPic;
  const secondSeat = secondSeatUserChosen
    ? els.secondSeat.value : defaultSecond;
  els.pic.innerHTML = renderSeatOptions(picOptions(studentCount));
  els.secondSeat.innerHTML = renderSeatOptions(secondSeatOptions(studentCount));
  els.pic.value = pic;
  els.secondSeat.value = secondSeat;
}

// --- controls -------------------------------------------------------------------------

/** Download all recorded Second Seat = Player runs + Student snapshots. */
function downloadCorrections(): void {
  const client = state.physics;
  if (client === null) {
    return;
  }
  const count = state.school?.correctionRecorder.count ?? 0;
  if (count === 0) {
    return;
  }
  void client.requestCorrections().then(({ filename, csv }) => {
    if (csv === "") {
      return;
    }
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.style.display = "none";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  });
}

function updateCorrectionDownloads(): void {
  const count = state.school?.correctionRecorder.count ?? 0;
  const disabled = count === 0;
  for (const button of [els.downloadCorrections,
    els.fullscreenDownloadCorrections]) {
    if (button !== null) {
      button.disabled = disabled;
      button.title = disabled
        ? "no Second Seat Player corrections recorded"
        : `download ${count} recorded correction rows as CSV`;
    }
  }
}

els.downloadCorrections?.addEventListener("click", downloadCorrections);
els.fullscreenDownloadCorrections?.addEventListener("click", downloadCorrections);

els.play.addEventListener("click", () => {
  state.playing = !state.playing;
  state.physics?.sendCommand({ type: "play", playing: state.playing });
  els.play.textContent = state.playing ? "\u23f8 pause" : "\u25b6 play";
});
els.restart.addEventListener("click", restart);
els.fullscreenRestart?.addEventListener("click", restart);
{
  const speed = els.fullscreenSpeed;
  if (speed !== null) {
    speed.innerHTML = els.speed.innerHTML;
    speed.value = els.speed.value;
    speed.addEventListener("change", () => {
      els.speed.value = speed.value;
      state.physics?.sendCommand({ type: "speed", value: Number(speed.value) });
    });
    els.speed.addEventListener("change", () => {
      speed.value = els.speed.value;
      state.physics?.sendCommand({ type: "speed", value: Number(speed.value) });
    });
  }
  const fps = els.fullscreenFps;
  if (fps !== null && els.fpsCap !== null) {
    fps.innerHTML = els.fpsCap.innerHTML;
    fps.value = els.fpsCap.value;
    fps.addEventListener("change", () => applyFpsCap(fps.value));
  }
  els.fpsCap?.addEventListener("change", () => {
    applyFpsCap(els.fpsCap!.value);
  });
  applyFpsCap(els.fpsCap !== null ? els.fpsCap.value : "0");
}
els.next.addEventListener("click", () => {
  if (state.scenario !== WAVES_SCENARIO
      && !isFreeFlightScenario(state.scenario)
      && state.school !== null) {
    state.school.skipToNextManeuver();
    refreshScenarioDropdown();
  }
});

/** Mirror the school's auto-advanced lesson into the Scenario dropdown
 *  and state (never fires a change event or calls setScenario). */
function refreshScenarioDropdown(): void {
  if (state.scenario === WAVES_SCENARIO
      || isFreeFlightScenario(state.scenario)) {
    return;
  }
  const school = state.school;
  if (school === null) {
    return;
  }
  const changed = syncLessonScenario(state, els,
    school.currentScenario(), false);
  if (changed) {
    state.reportKey = "";
    els.next.disabled = false;
    applyScenarioDefaults(school.currentScenario());
  }
}
els.scenario.addEventListener("change", () => {
  void setScenario(els.scenario.value);
});
els.fullscreenScenario?.addEventListener("change", () => {
  void setScenario(els.fullscreenScenario!.value);
});
els.aircraft.addEventListener("change", () => {
  // The panel follows the chosen aircraft from here on (pin).
  const world = scene();
  if (world !== null) {
    world.selectLabel(els.aircraft.value);
    state.physics?.sendCommand({ type: "select", label: els.aircraft.value });
    state.pinned = true;
  }
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    const seating = state.waves.selectedSeating;
    if (seating !== null) {
      els.pic.value = seating.pic;
      els.secondSeat.value = seating.secondSeat;
    }
  }
});

// --- the PIC / Student dropdowns ----------------------------------------------------

/** Apply the two independent selections: PIC selects the pilot in
 *  command (Player/Instructor/AI/Student i), Student selects the
 *  student brain beside (None/AI/Student i). */
function applySeatingDefaults(pic: string, secondSeat: string): void {
  if (els.pic.value === pic && els.secondSeat.value === secondSeat
      && state.school?.picValue === pic
      && state.school?.secondSeatValue === secondSeat) {
    return;
  }
  playerInput.clear();
  state.physics?.clearInput();
  els.pic.value = pic;
  els.secondSeat.value = secondSeat;
  state.school?.setSeating(pic, secondSeat);
}

function applySeatingSelection(): void {
  playerInput.clear();
  state.physics?.clearInput();
  const pic = els.pic.value;
  const secondSeat = els.secondSeat.value;
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    state.waves.setSeating(pic, secondSeat);
    return;
  }
  state.school?.setSeating(pic, secondSeat);
}
els.pic.addEventListener("change", () => {
  picUserChosen = true;
  applySeatingSelection();
});
els.secondSeat.addEventListener("change", () => {
  secondSeatUserChosen = true;
  applySeatingSelection();
});

/** Keep the two dropdowns honest: the flight school reports its own
 *  sticky selection; a selected Drone Attack drone maps its mode back. */
function refreshSeatingDropdowns(): void {
  if (state.scenario === WAVES_SCENARIO && state.waves !== null) {
    const seating = state.waves.selectedSeating;
    if (seating !== null) {
      if (els.pic.value !== seating.pic) {
        els.pic.value = seating.pic;
      }
      if (els.secondSeat.value !== seating.secondSeat) {
        els.secondSeat.value = seating.secondSeat;
      }
    }
    return;
  }
  const school = state.school;
  if (school === null) {
    return;
  }
  if (els.pic.value !== school.picValue) {
    els.pic.value = school.picValue;
  }
  if (els.secondSeat.value !== school.secondSeatValue) {
    els.secondSeat.value = school.secondSeatValue;
  }
}
els.sky.addEventListener("click", (event) => {
  // Clicking an aircraft on the sky selects it: it becomes the current
  // aircraft (the panel follows it) and the dropdown follows.
  const world = scene();
  if (world === null) {
    return;
  }
  const rect = els.sky.getBoundingClientRect();
  const px = event.clientX - rect.left;
  const py = event.clientY - rect.top;
  const focus = followTarget() ?? world.current;
  if (focus === null) {
    return;
  }
  const W = els.sky.clientWidth;
  const H = els.sky.clientHeight;
  const scale = W / state.span;
  // hit-test against the drawn view (the camera, wherever it now looks)
  const cx = state.camera.x;
  const cy = state.camera.y;  let best: SceneAircraft | null = null;
  let bestDist = 16;                       // pick radius, px
  for (const entry of world.aircraft) {
    const p = entry.aircraft.body.position;
    const sxp = W / 2 - (p.y - cy) * scale;
    const syp = H / 2 - (p.x - cx) * scale;
    const d = Math.hypot(sxp - px, syp - py);
    if (d < bestDist) {
      bestDist = d;
      best = entry;
    }
  }
  if (best !== null) {
    world.select(best);
    state.pinned = true;
    els.aircraft.value = best.label;
  }
});
els.sky.addEventListener("wheel", (event) => {
  // Two-finger trackpad drag = 2D wheel: pan the view and TURN OFF the
  // automatic tracking right there. The view stays where you leave it
  // until "reset view". Pinch (ctrl+wheel) is not a pan; it is swallowed
  // so the page never zooms out from under the canvas.
  event.preventDefault();
  if (event.ctrlKey) {
    return;
  }
  const scale = els.sky.clientWidth / state.span;    // px per metre
  state.camera.tracking = false;
  state.camera.x -= event.deltaY / scale;
  state.camera.y -= event.deltaX / scale;
}, { passive: false });
els.zoomIn.addEventListener("click", () => {
  state.span = Math.max(60.0, state.span / 1.3);
});
els.zoomOut.addEventListener("click", () => {
  state.span = Math.min(4000.0, state.span * 1.3);
});
if (els.mapMode !== null) {
  els.mapMode.value = mapMode;
  els.mapMode.addEventListener("change", () => {
    const value = els.mapMode!.value;
    mapMode = isMapMode(value) ? value : "grid";
  });
}
// Zen/Fullscreen MFD bezel buttons: zoom out/in on the left, map mode
// selection (Grid/Topographic/Hypsometric) on the right.
els.controlsCanvas.addEventListener("click", (event) => {
  if (cockpitZenLayout === null) {
    return;
  }
  const W = els.controlsCanvas.clientWidth;
  const H = els.controlsCanvas.clientHeight;
  if (W <= 0 || H <= 0) {
    return;
  }
  const rect = els.controlsCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) {
    return;
  }
  const x = (event.clientX - rect.left) * W / rect.width;
  const y = (event.clientY - rect.top) * H / rect.height;
  const hit = zenMfdButtonHits(W, H, cockpitZenLayout).find((button) =>
    Math.hypot(x - button.cx, y - button.cy) <= button.radius + 4);
  if (hit === undefined) {
    return;
  }
  switch (hit.action) {
    case "zoom-out":
      state.span = Math.min(4000.0, state.span * 1.3);
      break;
    case "zoom-in":
      state.span = Math.max(60.0, state.span / 1.3);
      break;
    case "map-grid":
      mapMode = "grid";
      if (els.mapMode !== null) els.mapMode.value = "grid";
      break;
    case "map-topographic":
      mapMode = "topographic";
      if (els.mapMode !== null) els.mapMode.value = "topographic";
      break;
    case "map-hypsometric":
      mapMode = "hypsometric";
      if (els.mapMode !== null) els.mapMode.value = "hypsometric";
      break;
    default:
      break;
  }
});
const peaksToggle = document.getElementById("cbPeaks") as HTMLInputElement | null;
if (peaksToggle !== null) {
  mapPeaksEnabled = peaksToggle.checked;
  peaksToggle.addEventListener("change", () => {
    mapPeaksEnabled = peaksToggle.checked;
    mapTerrainCache = null;
  });
}

// --- the resize grips --------------------------------------------------------
// The bottom panel's height and the sidebar's width are the user's, by
// drag. The LAWS (fractions of the stage height / the window width):
//   BOTTOM: visible while >= 10%; drag it lower and it HIDES; from
//     hidden, a pull upwards of more than 10% opens it (it then tracks
//     the pointer, so it opens exactly as tall as you pulled).
//   SIDEBAR: visible while >= 10%; drag it narrower and it HIDES; from
//     hidden, a pull leftwards of more than 10% opens it back at its
//     LAST width (then it tracks the pointer from there).
//   MAP: the mirror law on the other side of the same grip — drag the
//     handle leftwards and the sidebar grows over the map; when the
//     map's width falls under 10% of the screen it HIDES (the sidebar
//     takes the whole width); from hidden, a pull rightwards of more
//     than 10% reopens it, tracking the pointer from its own floor.
const BOTTOM_HIDE = 0.10;
const BOTTOM_MAX = 0.85;
const REOPEN = 0.10;
const GRIP_PX = 7.0;          // the grip's own track, px

let bottomFrac = 0.30;       // the bottom panel's height, of the stage
let bottomHidden = false;

/** The stage's height: the app below the toolbar (the grips' tracks
 *  themselves are excluded — they sit between the regions). */
function stageHeight(): number {
  return els.app.clientHeight - els.bar.offsetHeight - 7.0;
}

/** Apply the bottom panel's height law to the DOM (guarded: writing
 *  the same height twice is free). */
let bottomPx = -1;
function layoutBottom(): void {
  const avail = stageHeight();
  const px = bottomHidden ? 0 : Math.round(bottomFrac * avail);
  if (px !== bottomPx) {
    bottomPx = px;
    els.results.style.height = `${px}px`;
  }
}

/** Apply the two outer panel widths + drag-collapse classes to the grid. */
function applyPanelWidths(): void {
  if (mapHidden) {
    els.app.style.setProperty("--map-w", "0px");
  } else if (mapWidth !== null) {
    els.app.style.setProperty("--map-w", `${Math.round(mapWidth)}px`);
  } else {
    els.app.style.removeProperty("--map-w");
  }
  if (plotsHidden) {
    els.app.style.setProperty("--plots-w", "0px");
  } else if (leftWidth !== null) {
    els.app.style.setProperty("--plots-w", `${Math.round(leftWidth)}px`);
  } else {
    els.app.style.removeProperty("--plots-w");
  }
  els.app.classList.toggle("map-hidden", mapHidden);
  els.app.classList.toggle("plots-hidden", plotsHidden);
  syncPlotsVisibility();
  layoutSidebar();
}

/** One visibility owner for the plots panel: data-driven hide (no
 *  trace) and drag-collapse stay independent. */
function syncPlotsVisibility(): void {
  const visible = plotsDataVisible && !plotsHidden;
  els.leftPanel.hidden = !visible;
  els.leftGrip.hidden = !plotsDataVisible;
  els.aiControlPanel.hidden = !plotsDataVisible;
}

/** Wire one grip: pointer-captured drags call back with (delta, start),
 *  where delta is the drag distance in the grip's GROW direction
 *  (up for the bottom panel). */
function gripDrag<T>(grip: HTMLElement, axis: "x" | "y",
                     startState: () => T,
                     onMove: (delta: number, start: T) => void): void {
  grip.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    grip.setPointerCapture(event.pointerId);
    grip.classList.add("dragging");
    const startPt = axis === "y" ? event.clientY : event.clientX;
    const start = startState();
    const move = (ev: PointerEvent): void => {
      const delta = axis === "y" ? startPt - ev.clientY : startPt - ev.clientX;
      onMove(delta, start);
    };
    const up = (): void => {
      grip.classList.remove("dragging");
      grip.removeEventListener("pointermove", move);
      grip.removeEventListener("pointerup", up);
      grip.removeEventListener("pointercancel", up);
    };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", up);
    grip.addEventListener("pointercancel", up);
  });
}

gripDrag(els.bottomGrip, "y",
  () => ({ px: bottomHidden ? 0.0 : bottomFrac * stageHeight() }),
  (dy, start): void => {
    const avail = stageHeight();
    const cand = Math.max(0.0, Math.min(avail * BOTTOM_MAX, start.px + dy));
    bottomFrac = cand / avail;
    bottomHidden = cand < avail * BOTTOM_HIDE;   // under 10%: it hides
    layoutBottom();
  });

// gripDrag's x delta is positive for a LEFTWARD drag.
// The map panel lives on the LEFT of its grip: dragging right (dx < 0)
// grows it.
gripDrag(els.sideGrip, "x",
  () => ({ w: mapHidden ? 0 : (mapWidth ?? els.stage.offsetWidth),
    hidden: mapHidden }),
  (dx, start): void => {
    const sw = window.innerWidth;
    const plotsW = plotsHidden ? 0 : (leftWidth ?? els.leftPanel.offsetWidth);
    const maxW = Math.max(PANEL_HIDE_PX,
      sw - plotsW - 2 * GRIP_PX - 180);
    const result = dragPanelWidth(start.w, -dx, maxW, start.hidden);
    mapWidth = result.width;
    mapHidden = result.hidden;
    applyPanelWidths();
  });

// The plots panel lives on the RIGHT of its grip: dragging left (dx > 0)
// grows it.
gripDrag(els.leftGrip, "x",
  () => ({ w: plotsHidden ? 0 : (leftWidth ?? els.leftPanel.offsetWidth),
    hidden: plotsHidden }),
  (dx, start): void => {
    const sw = window.innerWidth;
    const mapW = mapHidden ? 0 : (mapWidth ?? els.stage.offsetWidth);
    const maxW = Math.max(PANEL_HIDE_PX,
      sw - mapW - 2 * GRIP_PX - 180);
    const result = dragPanelWidth(start.w, dx, maxW, start.hidden);
    leftWidth = result.width;
    plotsHidden = result.hidden;
    applyPanelWidths();
  });

/** Toggle the full screen presentation: the 3D view fills the screen and
 *  the plots layer over its right 20%. Uses the browser's full screen API
 *  when available, with a CSS-only fallback; Esc always exits. */
type FullscreenDocument = Document & {
  webkitFullscreenElement?: Element | null;
  webkitCurrentFullScreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
  webkitCancelFullScreen?: () => Promise<void> | void;
  mozFullScreenElement?: Element | null;
  mozCancelFullScreen?: () => Promise<void> | void;
};
type FullscreenElement = HTMLElement & {
  webkitRequestFullscreen?: () => Promise<void> | void;
  mozRequestFullScreen?: () => Promise<void> | void;
};
let nativeFullscreenActive = false;

function nativeFullscreenElement(): Element | null {
  const doc = document as FullscreenDocument;
  return doc.fullscreenElement ?? doc.webkitFullscreenElement
    ?? doc.webkitCurrentFullScreenElement
    ?? doc.mozFullScreenElement ?? null;
}

function requestNativeFullscreen(): void {
  const root = document.documentElement as FullscreenElement;
  try {
    // Prefer the WebKit-prefixed method when present (Safari's reliable
    // path); Firefox uses standard requestFullscreen or mozRequestFullScreen.
    const request = root.webkitRequestFullscreen
      ?? root.requestFullscreen
      ?? root.mozRequestFullScreen;
    if (request !== undefined) {
      const result = request.call(root);
      if (result !== undefined && typeof result.catch === "function") {
        void result.catch(() => {});
      }
    }
  } catch {
    // Native full screen denied/unavailable: the CSS fallback stays active.
  }
}

function exitNativeFullscreen(): void {
  const doc = document as FullscreenDocument;
  try {
    const exit = doc.webkitExitFullscreen
      ?? doc.webkitCancelFullScreen
      ?? doc.exitFullscreen
      ?? doc.mozCancelFullScreen;
    if (exit !== undefined) {
      const result = exit.call(doc);
      if (result !== undefined && typeof result.catch === "function") {
        void result.catch(() => {});
      }
    }
  } catch {
    // Ignore native exit failures; the CSS presentation is already cleared.
  }
}

/** Relayout now and again after the browser has applied the new
 *  fullscreen/zen box dimensions. */
function scheduleSidebarLayout(): void {
  layoutSidebar();
  requestAnimationFrame(() => {
    layoutSidebar();
    requestAnimationFrame(() => layoutSidebar());
  });
}

function setFullscreenMode(on: boolean): void {
  fullscreenMode = on;
  els.app.classList.toggle("fullscreen", on);
  scheduleSidebarLayout();
}

function setZenMode(on: boolean): void {
  zenMode = on;
  els.app.classList.toggle("zen", on);
  els.zen?.setAttribute("aria-pressed", on ? "true" : "false");
  scheduleSidebarLayout();
}

els.zen?.addEventListener("click", () => {
  setZenMode(!zenMode);
});

function enterFullscreen(): void {
  els.app.classList.remove("plots-closed");
  nativeFullscreenActive = false;
  // Ask for native full screen BEFORE the CSS mode hides the clicked
  // button; Firefox rejects requests whose triggering element has just
  // been hidden from the layout.
  requestNativeFullscreen();
  setFullscreenMode(true);
}

function exitFullscreen(): void {
  setFullscreenMode(false);
  nativeFullscreenActive = false;
  exitNativeFullscreen();
}

function syncNativeFullscreen(): void {
  if (nativeFullscreenElement() !== null) {
    nativeFullscreenActive = true;
    if (!fullscreenMode) {
      fullscreenMode = true;
      els.app.classList.add("fullscreen");
    }
    scheduleSidebarLayout();
    return;
  }
  // Only a real native-fullscreen exit clears the CSS presentation; a
  // rejected request / null event must leave the CSS fallback on.
  if (nativeFullscreenActive) {
    nativeFullscreenActive = false;
    if (fullscreenMode) {
      setFullscreenMode(false);
    }
  }
}

els.fullscreen?.addEventListener("click", () => {
  if (fullscreenMode) {
    exitFullscreen();
  } else {
    enterFullscreen();
  }
});
/** The plots section menu: triangle button + per-section checkboxes. */
function setPlotsMenuOpen(open: boolean): void {
  if (els.plotsMenu === null || els.plotsMenuButton === null) {
    return;
  }
  els.plotsMenu.hidden = !open;
  els.plotsMenuButton.setAttribute("aria-expanded", String(open));
}

function initPlotsMenu(): void {
  if (els.plotsMenu === null) {
    return;
  }
  const selectAll = els.plotsMenu.querySelector<HTMLInputElement>(
    "#plotsSelectAll");
  const inputs = [...els.plotsMenu.querySelectorAll<HTMLInputElement>(
    'input[type="checkbox"][data-plot-section]')];
  const syncSelectAll = (): void => {
    if (selectAll === null) {
      return;
    }
    const state = plotSelectionState(plotVisibility);
    selectAll.checked = state.checked;
    selectAll.indeterminate = state.indeterminate;
  };
  for (const input of inputs) {
    const id = input.dataset.plotSection ?? "";
    input.checked = isPlotSectionVisible(plotVisibility, id);
    input.addEventListener("change", () => {
      plotVisibility = { ...plotVisibility, [id]: input.checked };
      syncSelectAll();
    });
  }
  selectAll?.addEventListener("change", () => {
    const visible = selectAll.checked;
    selectAll.indeterminate = false;
    plotVisibility = setAllPlotSections(visible);
    for (const input of inputs) {
      input.checked = visible;
    }
    syncSelectAll();
  });
  syncSelectAll();
  els.plotsMenuButton?.addEventListener("click", (event) => {
    event.stopPropagation();
    setPlotsMenuOpen(els.plotsMenu?.hidden ?? false);
  });
  document.addEventListener("pointerdown", (event) => {
    if (els.plotsMenu === null || els.plotsMenu.hidden) {
      return;
    }
    const target = event.target;
    if (target instanceof Node
        && (els.plotsMenu.contains(target)
          || els.plotsMenuButton?.contains(target))) {
      return;
    }
    setPlotsMenuOpen(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      setPlotsMenuOpen(false);
    }
  });
}
initPlotsMenu();

document.getElementById("plotsClose")?.addEventListener("click", () => {
  els.app.classList.add("plots-closed");
});
document.addEventListener("fullscreenchange", syncNativeFullscreen);
document.addEventListener("webkitfullscreenchange", syncNativeFullscreen);
document.addEventListener("mozfullscreenchange", syncNativeFullscreen);

layoutBottom();   // the initial 30%
els.zoomReset.addEventListener("click", () => {
  state.span = 520.0;
  state.camera.tracking = true;   // the view returns to the action
});
window.addEventListener("resize", () => {
  // the window changed: the panels re-fit, the grips' fractions re-apply;
  // drag-collapsed panels stay hidden.
  const sw = window.innerWidth;
  if (leftWidth !== null && !plotsHidden) {
    const mapW = mapHidden ? 0 : (mapWidth ?? els.stage.offsetWidth);
    const maxW = Math.max(PANEL_HIDE_PX, sw - mapW - 2 * GRIP_PX - 180);
    leftWidth = Math.max(PANEL_HIDE_PX, Math.min(maxW, leftWidth));
  }
  if (mapWidth !== null && !mapHidden) {
    const plotsW = plotsHidden ? 0 : (leftWidth ?? els.leftPanel.offsetWidth);
    const maxW = Math.max(PANEL_HIDE_PX, sw - plotsW - 2 * GRIP_PX - 180);
    mapWidth = Math.max(PANEL_HIDE_PX, Math.min(maxW, mapWidth));
  }
  applyPanelWidths();
  layoutBottom();
  requestAnimationFrame(() => layoutSidebar());
});
if (typeof ResizeObserver !== "undefined") {
  const sidebarObserver = new ResizeObserver(() => {
    layoutSidebar();
    layoutBottom();
  });
  sidebarObserver.observe(els.app);
  sidebarObserver.observe(els.cockpit);
}
window.addEventListener("keydown", (event) => {
  if (!isEditableTarget(event.target) && event.code === "KeyH") {
    if (!event.repeat) {
      const target = scene()?.current ?? state.school?.flyingEntry ?? null;
      target?.aircraft.toggleHeadlights();
    }
    event.preventDefault();
    return;
  }
  if (!isEditableTarget(event.target)
      && PLAYER_CONTROL_CODES.includes(event.code)) {
    playerInput.setKey(event.code, true);
    state.physics?.sendInput(event.code, true);
    event.preventDefault();
    return;
  }
  if (event.key === "Escape" && fullscreenMode) {
    event.preventDefault();
    exitFullscreen();
  } else if (event.key === "Escape" && zenMode) {
    event.preventDefault();
    setZenMode(false);
  } else if (event.code === "Space") {
    event.preventDefault();
    els.play.click();
  } else if (event.key === "r" || event.key === "R") {
    els.restart.click();
  } else if (event.key === "n" || event.key === "N") {
    els.next.click();
  }
});
window.addEventListener("keyup", (event) => {
  if (PLAYER_CONTROL_CODES.includes(event.code)) {
    playerInput.setKey(event.code, false);
    state.physics?.sendInput(event.code, false);
    if (!isEditableTarget(event.target)) {
      event.preventDefault();
    }
  }
});
// A dropdown change returns keyboard ownership to the aircraft.
document.addEventListener("change", (event) => {
  if (event.target instanceof HTMLSelectElement) {
    event.target.blur();
  }
});
window.addEventListener("blur", () => {
  playerInput.clear();
  state.physics?.clearInput();
  resetFrameClock();
});
document.addEventListener("visibilitychange", () => {
  resetFrameClock();
});

// --- boot ------------------------------------------------------------------------------

async function fetchJson(url: string): Promise<any> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${url}: ${response.status}`);
  }
  return response.json();
}

function renderBootTable(rows: readonly BootPretrainRow[]): void {  let printedGroup = -1;
  const body = rows.map((row) => {
    const separator = row.group === printedGroup ? ""
      : `<tr class="group-head"><td colspan="4">` +
        `<span>${String(row.group + 1).padStart(2, "0")} · ` +
        `${row.groupLabel} · TRAINING</span></td></tr>`;
    printedGroup = row.group;
    const accuracy = row.accuracy === null ? "\u2013"
      : `${(row.accuracy * 100.0).toFixed(1)}%`;
    const output = row.kind === "tensor" ? "perception tensor"
      : "control + perception";
    const samples = row.samples === null || row.samples <= 0
      ? "\u2013" : String(row.samples);
    const sample = row.sample === null ? "\u2013" : String(row.sample);
    const detail = row.detail === undefined || row.detail === ""
      ? "" : `<div class="dom">${row.detail}</div>`;
    return separator + `<tr class="${row.status} ${row.kind}">` +
      `<td>${row.label}${detail}</td>` +
      `<td>${row.iteration}</td>` +
      `<td title="current training sample / total samples">` +
      `${sample} / ${samples}</td>` +
      `<td title="accuracy at the ${output} output">${accuracy}</td>` +
      `</tr>`;
  }).join("");
  els.bootLog.innerHTML =
    `<table class="boot-table">` +
    `<colgroup>` +
    `<col class="boot-col-label"><col class="boot-col-iterations">` +
    `<col class="boot-col-samples"><col class="boot-col-accuracy">` +
    `</colgroup>` +
    `<thead><tr><th>tensor · lesson</th><th>backprop iterations</th>` +
    `<th>samples</th><th>accuracy @ output</th></tr></thead>` +
    `<tbody>${body}</tbody>` +
    `</table>`;
  // shrunk mode: keep the LAST row in view — the classroom is there
  if (!els.bootExpand.closest(".boot-page")?.classList.contains("expanded")) {
    els.bootLog.scrollTop = els.bootLog.scrollHeight;
  }
}

/** The boot dialog's details button: the log drawer opens over the
 *  cubes' panel; pressing it again brings them back. */
els.bootExpand.addEventListener("click", () => {
  const page = els.bootExpand.closest(".boot-page")!;
  const expanded = page.classList.toggle("expanded");
  els.bootExpand.textContent = expanded ? "HIDE DETAILS" : "SHOW DETAILS";
});

/**
 * THE OFFLINE PRE-LEARNING — ENDLESS STAGE A BACKPROPAGATION (plan §5.1):
 * the original Flight School screen trains the grouped curriculum —
 * deterministic tensors, basic lessons, takeoff, steep turns, stall and
 * spin recovery, comprehensive flight. One lesson iteration costs 100
 * tensor backprop iterations; trusted tensor outputs feed each lesson
 * policy. The primary error is instructor-vs-AI on Steering X/Y, Rudder
 * and Throttle; a secondary ASI/VSI/ALT/HEAD/PITCH/BANK/RPM constraint
 * flows through a learned control-to-perception dynamics model. Both
 * lesson regressors use backprop plus gradient-modulated Hebbian updates.
 * Every group runs in its OWN Web Worker against the SAME shared tensor
 * weights; the threads race with no locks or Atomics. DONE (the only
 * exit) freezes the checkpoints. `?pretrain_iterations=N` is the
 * test-only escape hatch: after N chunks it presses DONE automatically.
 */
async function bootTraining(): Promise<void> {
  const background = document.getElementById("bootBackground");
  if (background !== null) {
    background.innerHTML = deltaWingBackgroundSvg();
  }
  els.bootLog.textContent =
    `skynerd genesis \u2014 post-training: ${PRETRAIN_STUDENTS} students, `
    + `${PRETRAIN_WORKERS} workers, whole lessons per student; `
    + "the GA breeds between generations\n";
  els.bootFill.style.width = "0%";
  const baseline = getAiBaselineSnapshot();
  if (baseline === null) {
    throw new Error("unified network weights not loaded");
  }
  const trainer = new PretrainOrchestrator({ baseline });
  await trainer.start();
  const iterationsParam =
    new URLSearchParams(location.search).get("pretrain_iterations");
  const parsedIterations = iterationsParam === null
    ? null : Number(iterationsParam);
  const maxIterations = parsedIterations !== null
    && Number.isFinite(parsedIterations) && parsedIterations >= 0
    ? Math.floor(parsedIterations) : null;
  // THE DONE BUTTON: freeze the pool, rank it, and fly the top-5 —
  // the only way out of the genetic classroom.
  let requestedDone = false;
  let done = false;
  els.bootDone.disabled = false;
  els.bootDone.onclick = () => {
    if (done) {
      return;
    }
    requestedDone = true;
    done = true;
    els.bootDone.disabled = true;
  };
  const t0 = performance.now();
  const bootActivity: Record<string, number> = {};
  for (let guard = 0;
       guard < MAX_BOOT_TRAINING_ITERATIONS && !done; guard++) {
    // The WORKERS fly the class in the background; the main thread
    // keeps painting the dialog between ticks — the cubes rotate and
    // the synapses pulse while the four cores fill the table.
    const progress = await trainer.advanceChunk(14.0);
    els.bootFill.style.width = `${(progress.fraction * 100.0).toFixed(1)}%`;
    const accuracyLabel = `GENERATION ${progress.currentClass} · `
      + `${progress.iterations} lessons done · `
      + `${progress.gpu.map((g) => g.backend).join(", ") || "starting"}`;
    els.bootFill.parentElement!.setAttribute("title", accuracyLabel);
    els.bootFill.parentElement!.setAttribute("aria-label", accuracyLabel);
    // The unified tensor cubes fill from the live training progress;
    // the tensor table rows read the same diagram activity map.
    const unifiedActivity = pretrainDiagramActivity(progress);
    for (const spot of ASTRA_CUBE_SPOTS) {
      const previous = bootActivity[spot.id] ?? 0.0;
      bootActivity[spot.id] = previous
        + 0.05 * ((unifiedActivity[spot.id] ?? progress.fraction) - previous);
    }
    renderBootTable(pretrainBootRows(progress, bootActivity));
    drawBrainView(els.bootBrain, (performance.now() - t0) / 1000.0,
                  bootActivity);
    if (maxIterations !== null
        && progress.currentClass - 1 >= maxIterations) {
      requestedDone = true;
      done = true;
    }
  }
  // ALL N STUDENTS: Done freezes every student's individual brain in
  // stable id order (Student 1..N); the AI slot stays the trained-
  // weights baseline from file so AI is distinct from Student i.
  const reveal = beginDelayedFlightLoading();
  await nextPaint();
  const survivors = await trainer.finish();
  trainer.dispose();
  state.brain = baseline;
  state.students = survivors;
  state.golden = [];
  state.physics?.terminate();
  const client = await PhysicsClient.create({
    seed: state.seed,
    brain: baseline,
    students: survivors,
    aiEnabled: true,
    instructorData: getInstructorData(),
  });
  state.physics = client;
  state.school = client.school as unknown as FlightSchoolShow;
  state.waves = client.waves as unknown as WavesShow;
  populateScenarioDropdown(client.lessonNames);
  populateSeatingDropdowns(survivors.length);
  els.boot.classList.add("hidden");
  ensureFrameLoop();
  settleDelayedFlightLoading(reveal);
  await setScenario(els.scenario.value || DEFAULT_SCENARIO);
}

let trainingRunning = false;

/** Open the pre-training screen on demand (the Train button); on DONE the
 *  trained students replace the live flight school. */
async function openTrainingScreen(): Promise<void> {
  if (trainingRunning) {
    return;
  }
  trainingRunning = true;
  if (flightLoadingVisible) {
    hideFlightLoading();
  }
  els.boot.classList.remove("hidden");
  try {
    await bootTraining();
  } catch (error) {
    els.status.textContent = `training failed: ${error}`;
  } finally {
    trainingRunning = false;
  }
}

els.train?.addEventListener("click", () => {
  void openTrainingScreen();
});
els.fullscreenTrain?.addEventListener("click", () => {
  void openTrainingScreen();
});

/** The ?no_ai=1 UI: only the human pilot, and no tensor panels. */
function configureNoAiUi(): void {
  els.pic.value = "player";
  els.secondSeat.value = "none";
  els.pic.disabled = true;
  els.secondSeat.disabled = true;
  const aiTab = document.querySelector<HTMLButtonElement>(`.tab[data-tab="ai"]`);
  if (aiTab !== null) {
    aiTab.hidden = true;
  }
  tabs.active = "wiki";
  els.tabWiki.hidden = false;
  els.tabAi.hidden = true;
  for (const button of tabButtons) {
    button.classList.toggle("active", button.dataset.tab === "wiki");
  }
}

function assertSharedMemoryAvailable(): void {
  if (typeof SharedArrayBuffer !== "function"
      || !(globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated) {
    throw new Error(
      "Physics Thread requires SharedArrayBuffer and cross-origin isolation (COOP/COEP headers)");
  }
}

async function boot(): Promise<void> {
  assertSharedMemoryAvailable();
  if (NO_AI) {
    await preloadUnifiedNetwork();
    configureNoAiUi();
  } else {
    // The splash stays up until both required preloads succeed; a failure
    // is surfaced explicitly instead of silently entering synchronous
    // lesson dry-runs.
    await Promise.all([
      preloadUnifiedNetwork(),
      preloadInstructorData(),
    ]);
    const rngRef = await fetchJson("/reference/rng-ref.json");
    // The waves' master dice: the reference seed stream (seed 42).
    const seed42 = rngRef.seeds.find((s: { seed: number }) => s.seed === 42);
    state.seed = seed42 ?? rngRef.seeds[0];
  }
  // Straight to the in-flight screen: pre-training is on demand via Train.
  // Release the splash only now that preloads succeeded.
  allowSplashDismiss();
  await splashDismissed;
  await startUntrainedWorld();
}

boot().catch((error) => {
  showBootFailure(error);
});
