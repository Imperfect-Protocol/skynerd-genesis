# Paused GPU rendering

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-23
- **Status:** In progress

## Goal

Pausing the simulation should stop the continuous GPU work of repainting identical frames, while still allowing camera pans, zoom, resize, tab switches, render toggles, and instant resume.

## Current behaviour

`frame()` in `src/app/main.ts` runs the RAF loop unconditionally. Pausing sets `state.playing = false`, which only skips `state.school?.step()`. Every RAF still draws the sky, the cockpit panel (three `GpuWorldRenderer.renderFrame()` calls — centre plus two side panes, each running a terrain-generation compute pass plus HDR and tonemap render passes), and the 4120 px control-chart canvas, even though the simulation state is frozen. Main-thread CPU profile while paused shows ~54% idle with the remaining time spent redrawing the same frame; the GPU stays at 100%.

## Expected result

When paused and no view/UI input changed since the last paint, skip the render calls (keep the RAF loop alive for immediate resume). Any change to camera, zoom, canvas size, render features, tabs, controls mode, or GPU readiness triggers one fresh frame. No physics changes, no hacks.
