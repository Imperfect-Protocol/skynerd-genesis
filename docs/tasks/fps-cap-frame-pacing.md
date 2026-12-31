# fps-cap-frame-pacing

## Goal

Add a toolbar **FPS** cap control with exactly the options Off, 10, 15, 20,
25, 30, 40, 50, 60, 100, 120 (default Off), synced to the fullscreen controls,
and pace the main frame loop so capped rendering/GPU work runs no more often
than `1000 / cap` ms while fixed-step physics stays real-time at low FPS.

## Current behaviour

`frame(ts)` runs every `requestAnimationFrame` with
`wall = Math.min(0.05, (ts - lastTs) / 1000)`. There is no FPS control, and
the 50 ms wall clamp slows simulation below 20 FPS (10 FPS would advance only
0.05 s per 0.1 s frame).

## Required behaviour

- FPS control lists exactly Off/10/15/20/25/30/40/50/60/100/120; Off is value 0.
- Fullscreen mirror stays synced; selection persists across scenarios/fullscreen.
- Pure pacing helper: interval/next-frame-due gate, real elapsed wall time with
  a safe catch-up cap, and fixed-step accumulator advance.
- Off preserves uncapped rAF; capped frames skip full physics/render/UI work
  until due.
- Timing resets on visibility/tab switch, blur, and cap change.
- Accessibility: labelled control with aria-label/title.

## Files

- `src/app/frame-pacing.ts` (new pure helper)
- Fixed physics step remains the existing 100 Hz (`SCHOOL_DT = 0.01` / `DT = 0.01`): 10 FPS runs 10 fixed steps per frame to stay real-time.
- `src/app/render-state.ts` (`FPS_OPTIONS`, `fpsCap`)
- `src/app/main.ts` (frame loop, UI wiring, timing reset)
- `index.html`, `web/style.css`
- `test/frame-pacing.test.ts`, `test/run.ts`, `test/nexus-medium.test.ts`

## Acceptance

- Pacing helper tests pass for Off, 10/30/60 intervals, due logic, and low-FPS
  real-time step counts.
- DOM asserts the exact option list, default Off, fullscreen sync, and aria.
- Builds, docs-check and full test suite pass.
