# Tune C172 drag and prop curve for realistic feel

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Summary:** Tuned `aero.ts` drag and fixed-pitch prop falloff so C172 flies like a real 2-adult airframe (`Vy = 80-85 mph @ 531 fpm`, top level `~121 mph`, heavy drag wall toward 140 mph). Regenerated `c172-physics-frozen.json` and `instructor-phase-ticks.json`.

## Goal

Match real-world Cessna 172 flight experience with two adults on board (92 kg + ~80 kg + fuel/airframe, "kind of a cow"):
- Normal flight: **70–100 mph** (typically **80–90 mph**)
- Landing: **65–70 mph**
- Max speed: **≤ ~142 mph** (never rockets past 150–160 mph in level flight)
- Best climb $V_y$ around **80–85 mph** (~70–74 kt) with realistic ~550–650 fpm climb rate
- Dive nose-down stays heavy (**80–110 mph** for gentle dives)

## Current Behaviour

With `cd0 = 0.030`, `cdAlpha = 0.10`, `thrustMax = 2450 N`, `propFalloffSpeed = 110 m/s`:
- Full-throttle level top speed reaches **150 mph** (`130 kt`).
- Peak climb rate (`762 fpm`) occurs at **100 mph** instead of `80–85 mph`.
- Drag is too low at high speeds, so dives accelerate too fast.

## Changes (`src/physics/aero.ts`)

- `cd0`: `0.030` → **`0.045`** (whole-airframe parasitic drag: struts, fixed gear, rivets, cowling)
- `cdAlpha`: `0.10` → **`0.12`**
- `thrustMax`: `2450.0` → **`2600.0` N**
- `propFalloffSpeed`: `110.0` → **`88.0` m/s** (~197 mph fixed-pitch prop curve)
- `propFloor`: `0.30` → **`0.25`**
- Regenerate `reference/c172-physics-frozen.json` and `weights/instructor-phase-ticks.json`.
