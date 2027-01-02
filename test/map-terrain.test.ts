/**
 * T38 — topographic + hypsometric map modes, terrain sampling, contour
 * lines, high-peak markers, caching key and map top-bar DOM wiring.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  CONTOUR_INTERVAL_M, MAP_MODE_OPTIONS, MAX_PEAK_MARKERS,
  PEAK_MIN_PROMINENCE_FT, PEAK_MIN_PROMINENCE_M, PEAK_THRESHOLD_M,
  clusterPeaksKMeans, contourCrossing, contourLevel, findHighPeaks,
  hypsometricColor, isMapMode, mapWorldBounds, peakClusterRadius,
  peakScanStep, renderTerrainMap, terrainMapKey, topographicColor,
  type MapPeak, type MapView,
} from "../src/app/map-terrain.js";
import { LandUse, TERRAIN_MAX } from "../src/app/land.js";

section("T38 map modes, colours and contours");
{
  check("map modes are exactly Grid, Topographic and Hypsometric",
    MAP_MODE_OPTIONS.length === 3
    && MAP_MODE_OPTIONS[0]!.value === "grid"
    && MAP_MODE_OPTIONS[0]!.label === "Grid"
    && MAP_MODE_OPTIONS[1]!.value === "topographic"
    && MAP_MODE_OPTIONS[1]!.label === "Topographic"
    && MAP_MODE_OPTIONS[2]!.value === "hypsometric"
    && MAP_MODE_OPTIONS[2]!.label === "Hypsometric"
    && isMapMode("grid") && isMapMode("topographic")
    && isMapMode("hypsometric") && !isMapMode("satellite"));

  const water = hypsometricColor(0);
  const green = hypsometricColor(TERRAIN_MAX * 0.25);
  const brown = hypsometricColor(TERRAIN_MAX * 0.58);
  const peak = hypsometricColor(TERRAIN_MAX);
  check("hypsometric ramp goes water -> green -> brown -> pale peaks",
    water[2]! > water[1]! && water[1]! > water[0]!
    && green[1]! > green[0]! && green[1]! > green[2]!
    && brown[0]! > green[0]! && brown[1]! > brown[2]!
    && peak[0]! >= 200 && peak[1]! >= 200 && peak[2]! >= 190
    && peak[0]! > brown[0]!);
  const lowTopo = topographicColor(20, 1.0);
  const highTopo = topographicColor(280, 1.0);
  const darkTopo = topographicColor(280, 0.6);
  const brightTopo = topographicColor(280, 1.2);
  check("topographic shading varies with elevation and hill shade",
    highTopo[0]! > lowTopo[0]! && highTopo[1]! > lowTopo[1]!
    && darkTopo[0]! < highTopo[0]!
    && brightTopo[0]! > highTopo[0]!);

  check("contour crossing detects interval boundaries and index levels",
    CONTOUR_INTERVAL_M === 25
    && contourCrossing(24, 26, 24, 26)
    && contourCrossing(10, 10, 10, 30)
    && !contourCrossing(10, 12, 11, 13)
    && contourLevel(99, 101, 100, 102) === 4
    && contourLevel(10, 12, 11, 13) === 0);
}

section("T38 map view projection, sampling, peaks and caching");
{
  const land = new LandUse();
  const view: MapView = {
    width: 400, height: 300, cameraX: 0, cameraY: 0, span: 800,
  };
  const bounds = mapWorldBounds(view);
  check("map bounds follow FLU top-down span and canvas aspect",
    Math.abs(bounds.scale - 0.5) < 1e-9
    && bounds.xMin === -300 && bounds.xMax === 300
    && bounds.yMin === -400 && bounds.yMax === 400);

  const keyA = terrainMapKey("topographic", view);
  const keyB = terrainMapKey("hypsometric", view);
  const keyC = terrainMapKey("topographic", { ...view, cameraX: 1 });
  const keyD = terrainMapKey("topographic", { ...view, span: 900 });
  const keyE = terrainMapKey("topographic",
    { ...view, pixelWidth: 100, pixelHeight: 75 });
  check("terrain cache key changes with mode, camera, span and raster size",
    keyA !== keyB && keyA !== keyC && keyA !== keyD && keyA !== keyE
    && keyA === terrainMapKey("topographic", { ...view }));

  const small: MapView = {
    width: 96, height: 72, pixelWidth: 48, pixelHeight: 36,
    cameraX: 0, cameraY: 0, span: 800,
  };
  const topo = renderTerrainMap("topographic", land, small);
  const hypso = renderTerrainMap("hypsometric", land, small);
  const topoAgain = renderTerrainMap("topographic", land, small);
  let alphaOk = true;
  let different = false;
  for (let i = 0; i < topo.pixels.length; i += 4) {
    if (topo.pixels[i + 3] !== 255 || hypso.pixels[i + 3] !== 255) {
      alphaOk = false;
    }
    if (topo.pixels[i] !== hypso.pixels[i]
        || topo.pixels[i + 1] !== hypso.pixels[i + 1]
        || topo.pixels[i + 2] !== hypso.pixels[i + 2]) {
      different = true;
    }
  }
  check("terrain raster is deterministic, opaque and mode-distinct",
    topo.width === 48 && topo.height === 36
    && topo.pixels.length === 48 * 36 * 4
    && alphaOk && different
    && topo.pixels.every((value, index) =>
      value === topoAgain.pixels[index]));

  // Mountain region around the terrain's tallest peak (-3072, -2528).
  const mountain: MapView = {
    width: 400, height: 300, cameraX: -3072, cameraY: -2528, span: 1200,
  };
  const peaks = findHighPeaks(land, mountain);
  const peaksAgain = findHighPeaks(land, mountain);
  const boundsM = mapWorldBounds(mountain);
  check("high peaks are local maxima above threshold, sorted and deterministic",
    PEAK_THRESHOLD_M > TERRAIN_MAX * 0.5
    && peakScanStep(land, 1200) >= land.texel
    && peaks.length > 0 && peaks.length <= MAX_PEAK_MARKERS
    && peaks.every((peak) =>
      peak.height >= PEAK_THRESHOLD_M
      && peak.x >= boundsM.xMin && peak.x <= boundsM.xMax
      && peak.y >= boundsM.yMin && peak.y <= boundsM.yMax
      && Math.abs(peak.height - land.heightAt(peak.x, peak.y)) < 1e-3)
    && peaks.every((peak, index) =>
      index === 0 || peaks[index - 1]!.height >= peak.height)
    && JSON.stringify(peaks) === JSON.stringify(peaksAgain));
  check("marked peaks require at least 200 ft topographic prominence",
    Math.abs(PEAK_MIN_PROMINENCE_FT - 200) < 1e-9
    && Math.abs(PEAK_MIN_PROMINENCE_M - 200 / 3.28084) < 1e-9
    && peaks.every((peak) =>
      peak.prominence >= PEAK_MIN_PROMINENCE_M - 1e-6));
  const synthetic: MapPeak[] = [
    { x: 0, y: 0, height: 300, prominence: 100 },
    { x: 80, y: 20, height: 280, prominence: 90 },
    { x: 20, y: 60, height: 270, prominence: 80 },
    { x: 2000, y: 0, height: 260, prominence: 70 },
    { x: 2060, y: 10, height: 290, prominence: 75 },
  ];
  const clustered = clusterPeaksKMeans(synthetic, 250);
  check("k-means clusters nearby peaks and keeps only each cluster's highest",
    peakClusterRadius(mountain) >= 250
    && clustered.length === 2
    && clustered[0]!.height === 300 && clustered[0]!.x === 0
    && clustered[1]!.height === 290 && clustered[1]!.x === 2060);
  const airfield: MapView = {
    width: 400, height: 300, cameraX: 0, cameraY: 0, span: 520,
  };
  check("low airfield view has no high-peak markers",
    findHighPeaks(land, airfield).length === 0);
  const mountainFrame = renderTerrainMap("hypsometric", land, {
    ...mountain, pixelWidth: 96, pixelHeight: 72,
  });
  check("terrain frame carries the same high peaks for marker drawing",
    mountainFrame.peaks.length > 0
    && mountainFrame.peaks.every((peak) =>
      peak.height >= PEAK_THRESHOLD_M));
  const noPeaksFrame = renderTerrainMap("hypsometric", land, {
    ...mountain, pixelWidth: 96, pixelHeight: 72,
  }, { peaks: false });
  check("peak computation can be skipped when Peaks toggle is off",
    noPeaksFrame.peaks.length === 0
    && noPeaksFrame.pixels.length === mountainFrame.pixels.length);
}

section("T38 map top bar DOM and main wiring");
{
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const stageStart = html.indexOf('<div id="stage">');
  const stageEnd = html.indexOf('<aside id="cockpit">');
  const stage = html.slice(stageStart, stageEnd);
  const barStart = html.indexOf('<div id="bar">');
  const barEnd = html.indexOf('<aside id="leftPanel"');
  const toolbar = html.slice(barStart, barEnd);
  check("map controls moved from toolbar into map panel top bar",
    !toolbar.includes('id="zoomIn"')
    && !toolbar.includes('id="zoomOut"')
    && !toolbar.includes('id="zoomReset"')
    && stage.includes('id="mapBar"')
    && stage.indexOf('id="mapBar"') < stage.indexOf('id="sky"')
    && stage.includes('id="zoomIn"')
    && stage.includes('id="zoomOut"')
    && stage.includes('id="zoomReset"')
    && html.split('id="zoomIn"').length === 2
    && stage.includes('id="mapMode"')
    && stage.includes('<option value="grid" selected>Grid</option>')
    && stage.includes('<option value="topographic">Topographic</option>')
    && stage.includes('<option value="hypsometric">Hypsometric</option>'));
  check("map bar is styled inside the stage and hides with the map",
    css.includes("#mapBar {")
    && css.includes("#app.map-hidden #stage { display: none; }")
    && css.includes("#app.zen #stage")
    && css.includes("#app.fullscreen #stage"));
  check("main wires map modes, terrain cache, peaks and keeps map interactions",
    html.includes('id="cbPeaks" checked>peaks')
    && main.includes('document.getElementById("cbPeaks")')
    && main.includes("mapPeaksEnabled = peaksToggle.checked")
    && main.includes("{ peaks: mapPeaksEnabled }")
    && main.includes('document.getElementById("mapMode")')
    && main.includes("isMapMode(value)")
    && main.includes("drawMapBackground(ctx, W, H, cx, cy, span, sx, sy)")
    && main.includes("renderTerrainMap(mapMode, mapLand, view,")
    && main.includes("terrainMapKey(mapMode, view)")
    && main.includes("mapTerrainCache")
    && main.includes("drawPeakTriangles(ctx, mapTerrainCache.frame.peaks")
    && main.includes("els.zoomIn.addEventListener")
    && main.includes("els.zoomOut.addEventListener")
    && main.includes("els.zoomReset.addEventListener")
    && main.includes('els.sky.addEventListener("click"')
    && main.includes('els.sky.addEventListener("wheel"'));
}

finish("map-terrain.test");
