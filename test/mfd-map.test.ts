/**
 * T42 — MFD map in Zen + Fullscreen modes: sizing law, cockpit DOM/CSS
 * visibility, shared map renderer and layout/draw wiring.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  MFD_ASPECT_RATIO, MFD_BOTTOM_PX, MFD_CONTROLS_GAP_PX,
  MFD_HEIGHT_FRACTION, MFD_MAX_HEIGHT_PX, MFD_MIN_HEIGHT_PX,
  MFD_MIN_VIEW_PX, MFD_SIDE_MARGIN_PX, mfdDisplaySize, mfdStripHeight,
} from "../src/app/panel-layout.js";

section("T42 MFD display sizing law");
{
  check("MFD constants define ~24% height, aspect ratio and dashboard offsets",
    MFD_HEIGHT_FRACTION === 0.24
    && MFD_MIN_HEIGHT_PX === 110
    && MFD_MAX_HEIGHT_PX === 220
    && MFD_MIN_VIEW_PX === 60
    && MFD_ASPECT_RATIO === 1.4
    && MFD_BOTTOM_PX === 12
    && MFD_CONTROLS_GAP_PX === 8
    && MFD_SIDE_MARGIN_PX === 24
    && MFD_MAX_HEIGHT_PX > MFD_MIN_HEIGHT_PX);
  check("mfdStripHeight follows fraction, clamps min/max and preserves view",
    mfdStripHeight(0) === 0
    && mfdStripHeight(-10) === 0
    && mfdStripHeight(Number.NaN) === 0
    && mfdStripHeight(800) === 192
    && mfdStripHeight(1000) === MFD_MAX_HEIGHT_PX
    && mfdStripHeight(300) === MFD_MIN_HEIGHT_PX
    && mfdStripHeight(160) === 100
    && mfdStripHeight(100) === 40
    && mfdStripHeight(1000) + MFD_MIN_VIEW_PX <= 1000);
  const size = mfdDisplaySize(800, 1000);
  const narrow = mfdDisplaySize(800, 200);
  check("MFD bezel is a centered aspect-ratio display clamped to cockpit width",
    size.height === 192
    && size.width === Math.round(192 * MFD_ASPECT_RATIO)
    && narrow.width === 200 - MFD_SIDE_MARGIN_PX
    && narrow.height === 192
    && mfdDisplaySize(0, 1000).width === 0
    && mfdDisplaySize(800, 0).width === 0);
}

section("T42 MFD DOM and CSS visibility");
{
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  const cockpitStart = html.indexOf('<aside id="cockpit">');
  const cockpitEnd = html.indexOf('<div id="fullscreenControls">');
  const cockpit = html.slice(cockpitStart, cockpitEnd);
  const viewStart = cockpit.indexOf('id="cockpit-view"');
  const viewEnd = cockpit.indexOf("</div>", viewStart);
  const mfdIndex = cockpit.indexOf('<div id="mfd" hidden>');
  const footIndex = cockpit.indexOf('<div id="cockpit-foot">');
  check("MFD is a cockpit child below cockpit-view, not inside it",
    cockpitStart >= 0 && cockpitEnd > cockpitStart
    && viewStart >= 0 && viewEnd > viewStart
    && mfdIndex > viewEnd
    && mfdIndex < footIndex
    && cockpit.includes('<canvas id="mfdCanvas"></canvas>')
    && cockpit.indexOf('<canvas id="mfdCanvas"></canvas>') > mfdIndex);
  const mfdRule = /#mfd \{([^}]*)\}/s.exec(css)?.[1] ?? "";
  const zenMfd = /#app\.zen #mfd,\s*#app\.fullscreen #mfd \{([^}]*)\}/s
    .exec(css)?.[1] ?? "";
  check("MFD is hidden normally and shown as a centered bezel only in Zen / Fullscreen",
    /display:\s*none/.test(mfdRule)
    && /position:\s*absolute/.test(mfdRule)
    && /left:\s*50%/.test(mfdRule)
    && /bottom:\s*12px/.test(mfdRule)
    && /transform:\s*translateX\(-50%\)/.test(mfdRule)
    && /padding:\s*7px/.test(mfdRule)
    && /border:\s*2px solid/.test(mfdRule)
    && /background:\s*linear-gradient/.test(mfdRule)
    && /box-shadow:/.test(mfdRule)
    && !css.includes('content: "MFD"')
    && /display:\s*block/.test(zenMfd)
    && css.includes("#app.zen #mfd[hidden]")
    && css.includes("#app.fullscreen #mfd[hidden]")
    && /#mfdCanvas \{[^}]*width:\s*100%;/s.test(css)
    && /#mfdCanvas \{[^}]*height:\s*100%;/s.test(css)
    && /#mfdCanvas \{[^}]*border:/.test(css));
  check("cockpit-view CSS does not shrink side viewports for the MFD",
    /#app\.zen #cockpit-view \{[^}]*flex:\s*0 0 auto;/s.test(css)
    && /#app\.fullscreen #cockpit-view \{[^}]*flex:\s*0 0 auto;/s.test(css));
}

section("T42 MFD layout, shared renderer and live draw wiring");
{
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const cockpit = readFileSync(
    new URL("../../src/app/cockpit.ts", import.meta.url).pathname, "utf8");
  const css = readFileSync(
    new URL("../../web/style.css", import.meta.url).pathname, "utf8");
  check("main holds MFD DOM refs and sizes the centered bezel without touching viewH",
    main.includes('document.getElementById("mfd")')
    && main.includes('document.getElementById("mfdCanvas")')
    && main.includes("mfdDisplaySize")
    && main.includes("MFD_BOTTOM_PX")
    && main.includes("MFD_CONTROLS_GAP_PX")
    && main.includes("const mfdVisible = fullscreenMode || zenMode")
    && main.includes("els.mfd.hidden = !mfdVisible")
    && main.includes("child !== els.mfd")
    && main.includes("mfdDisplaySize(viewH, stripW)")
    && !main.includes("mfdStripHeight")
    && !main.includes("const reserved")
    && main.includes("els.mfdCanvas.style.width")
    && main.includes("els.mfdCanvas.style.height")
    && main.includes("window.devicePixelRatio || 1")
    && main.includes("els.mfdCanvas.width")
    && main.includes("els.mfdCanvas.height")
    && main.includes("els.controlsCanvas.style.bottom"));
  check("side viewport canvases keep the full cockpit viewH unchanged",
    main.includes("viewH = Math.max(2.0, avail - used - gaps);")
    && main.includes("placeCanvas(els.worldCanvasL, 0, wL, viewH)")
    && main.includes("placeCanvas(els.worldCanvasR, centerX + centreW, wR, viewH)")
    && main.includes("placeCanvas(els.objectsCanvasL, 0, wL, viewH)")
    && main.includes("placeCanvas(els.glareCanvasR, centerX + centreW, wR, viewH)")
    && main.includes("els.cockpitView.style.height = `${Math.round(viewH)}px`"));
  check("middle viewport stays reduced and side viewports keep full height",
    main.includes("const centerH = hasMfd")
    && main.includes("? Math.max(2.0, viewH - panelH - MFD_CONTROLS_GAP_PX)")
    && main.includes("placeCanvas(els.worldCanvas, centerX, centreW, centerH)")
    && main.includes("placeCanvas(els.cockpitCanvas, centerX, centreW, centerH)")
    && main.includes("placeCanvas(els.worldCanvas, 0, viewW, centerH)")
    && main.includes("placeCanvas(els.cockpitCanvas, 0, viewW, centerH)"));
  check("whole cockpit overlay keeps original width and rounded dashboard shape",
    main.includes("const stripW = Math.min(viewW, Math.round(centreW * 1.5))")
    && main.includes("const stripLeft = Math.round((viewW - stripW) / 2)")
    && main.includes("const panelH = hasMfd")
    && main.includes("? stripH + MFD_CONTROLS_GAP_PX + mfdSize.height + MFD_BOTTOM_PX")
    && main.includes("els.controlsCanvas.style.left = `${stripLeft}px`")
    && main.includes("els.controlsCanvas.style.height = `${Math.round(panelH)}px`")
    && main.includes('els.controlsCanvas.style.bottom = "0px"')
    && main.includes("cockpitControlsHeight = stripH")
    && main.includes("els.mfd.style.left = `${Math.round(stripLeft + (stripW - mfdPxW) / 2)}px`")
    && main.includes('els.mfd.style.transform = "none"')
    && main.includes("cockpitControlsHeight > 0 ? cockpitControlsHeight : undefined"));
  check("cockpit overlay renders controls and MFD on top with rounded shoulders",
    main.includes("const mfdVisible = els.mfd !== null && !els.mfd.hidden")
    && main.includes("const centerY = mfdVisible ? viewH * 0.5")
    && main.includes("drawControlsView(els.controlsCanvas")
    && cockpit.includes("controlsHeight?: number")
    && cockpit.includes("const CH = controlsHeight !== undefined")
    && cockpit.includes("dashboardPath(ctx, W, H)")
    && cockpit.includes("quadraticCurveTo(W, 0.0, W, r)")
    && css.includes("#controlsCanvas")
    && css.includes("z-index: 5")
    && css.includes("#mfd")
    && css.includes("z-index: 6"));
  check("main and MFD share one map renderer with map mode and overlays",
    main.includes("function drawMapCanvas(canvas: HTMLCanvasElement): void")
    && main.includes("function drawSky(): void {\n  drawMapCanvas(els.sky);\n}")
    && main.includes("function drawMfd(): void")
    && main.includes("drawMapCanvas(els.mfdCanvas)")
    && main.includes("drawMapBackground(ctx, W, H, cx, cy, span, sx, sy)")
    && main.includes("drawAirportOnMap(ctx, sx, sy, scale)")
    && main.includes("drawWavesSky(ctx, sx, sy, state.waves)")
    && main.includes("drawSchoolSky(ctx, sx, sy)")
    && main.includes("drawMapIndicators(ctx, {")
    && main.includes("els.mfd === null || els.mfdCanvas === null || els.mfd.hidden"));
  check("renderFrame draws the live MFD and modes trigger relayout",
    main.includes("drawSky();\n  drawMfd();\n  drawPanel();")
    && /function setZenMode[\s\S]*?scheduleSidebarLayout\(\)/.test(main)
    && /function setFullscreenMode[\s\S]*?scheduleSidebarLayout\(\)/.test(main)
    && /function syncNativeFullscreen[\s\S]*?scheduleSidebarLayout\(\)/.test(main)
    && main.includes('window.addEventListener("resize"')
    && main.includes("ResizeObserver"));
}

finish("mfd-map.test");
