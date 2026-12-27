# Flight physics of Skynerd

> **Abstract:** Deterministic simulated aircraft model, frames of reference, world and runway geometry, mission bounds and physics code map.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users.
>
> **Related:** [Documentation index](README.md) · [Aerodynamics](03-aerodynamics.md) · [ADR-012](../adr/ADR-012-force-input-impulse-servo.md)

## Purpose and scope

This chapter defines the simulated aircraft, coordinate frames, clock, world geometry and mission bounds used by every brain and scenario. All physical constants come from `src/brain/config/profile.ts` and `src/physics/`.

## Simulation clock and determinism

The simulator advances at `100 Hz` (`dt = 0.01 s`). Randomness uses `NumpyPcg64` (`src/core/rng.ts`) with explicit seeds; lessons, gusts, exploration and pre-training streams are deterministic. Same seed and inputs produce the same outputs. The frozen physics reference lives under `reference/` and is regenerated only through project tools.

## Physics, render and tensor timing

The fixed simulation clock and the rendered frame rate are independent:

| System | Rate | Source / cadence |
| --- | --- | --- |
| Physics and flight simulation | **100 Hz** (`0.01 s`) | `SCHOOL_DT` in `src/learning/school.ts`; `DT` in `src/app/main.ts` |
| Rendered frames | Display refresh, or capped by the FPS control (`Off`, `10`–`120`; default `30`) | `src/app/frame-pacing.ts`; capped frames skip full physics/render/UI work until `1000 / cap` ms has elapsed |
| Servo tensor network / `AiPilot` decisions | **5 Hz** (`0.2 s`) | `DECISION_EVERY = 20` physics ticks |
| Sensor pulse / demonstration stamps | **2.5 Hz** (`0.4 s`) | `PULSE_EVERY = 2` decisions |
| Whole-model `UnifiedManoeuvreBrain` prediction | **100 Hz** | Called every physics tick for the active pattern/student brain |
| Whole-model `learnFromInstructor` updates | **5 Hz** | Runs on decision ticks (`DECISION_EVERY`) |
| `AstraMonitor` UI snapshot | **5 Hz** | Updates at least `20` physics ticks apart |
| `AstraMonitor.sampleSeries` chart sampling | **100 Hz** | Sampled every physics tick when AI monitoring is enabled |
| `ControlTrace`, `PlayRecorder`, `CorrectionRecorder` | **100 Hz** | Sample every physics tick |
| GPU tensor engine | Asynchronous queue | Jobs are submitted by callers and completed through read-back; no fixed wall-clock rate |

When the FPS cap is active, the main loop still accumulates real elapsed wall time and runs the required number of fixed `0.01 s` physics steps per rendered frame (for example, `10 FPS` runs `10` physics steps per frame) with catch-up caps and timing resets on visibility changes, blur and cap changes. The FPS control therefore reduces render/GPU work without changing the 100 Hz physics clock or the tensor cadences above.

## Frames of reference

- **World frame:** right-handed axes with `x` along the runway direction, `y` lateral and `z` up; gravity is `(0, 0, -9.81)` m/s² in `src/physics/aero.ts`.
- **Body frame:** right-handed FLU (X forward, Y left, Z up), documented in `src/physics/aero.ts` and `docs/tasks/right-handed-flu-frame.md`.
- **Angles:** heading is measured in the world `x`-`y` plane; pitch and bank are body attitude angles; angular rates `p, q, r` are body roll, pitch and yaw rates.

## Aircraft model

The default synthetic battle-C172 model is defined in `src/brain/config/profile.ts` (`DEFAULT_PROFILE`, version `battle-c172-synthetic-v1`). It specifies fuzzy class centres, thresholds, envelope limits, temporal windows and recovery profiles. The profile is overridable per experiment, and generic tensor code reads thresholds from the profile rather than hard-coding them. It is a simulator model, never real-aircraft POH data.

## World, runway and terrain

`src/core/world.ts` defines:

- `AIRFIELD`: flat plateau at 95 ft elevation with an ellipse around `x = 600 m`.
- `RUNWAY`: 1.7 km lane from `x = -250 m` to `1450 m`, half-width `15 m`; `isOnRunway` checks lane membership.
- `World`: gravity, reference sea-level density, optional Gaussian hills and bounds. `World.isInsideBounds` checks `|x|`, `|y|` and `z >= -10 m` against `halfExtent`. Flight aerodynamics uses ISA density from geometric altitude (`src/physics/atmosphere.ts`) and an altitude-profiled logarithmic wind/turbulence field (`src/physics/gusts.ts`).
- Terrain rendering (`src/app/land.ts`, `src/app/ground.ts`, `imperfect-graphics/src/core/wgsl.ts`) uses a signed continuous terrain height field where rivers are subtracted from the terrain and water exists wherever the resulting height is below sea level (terrain mesh clamped at the sea plane), blends land biomes across multiple 16 m texels for smooth curved transitions, and treats wet bog and mud as real terrain biome textures: below 2 m the shore is high-probability bog or mud, inland bog patches also occur, and water uses the depth opacity law over a procedural mud/bog terrain-texture bottom (opaque where the bed is > 5 m below the surface, gradually transparent as it approaches the surface). Bog is soft terrain: wheels and hull lose ground support there, dense mud drag/buoyancy swallow a landing airframe, and sinking in bog reports SUNK.
- Lesson flights default to `halfExtent = 800 m`; Free Flight and Drone Attack use a dedicated `9000 m` mission area (`MISSION_AREA_M = 9000.0` in `src/learning/mission.ts`, `src/app/school-show.ts`).

## Free Flight mission state machine

`src/learning/school.ts` implements `FreeFlightState`:

`runway-roll → rotate → climb-to-1000 → air-time → land-on-runway → stopped`, plus `failed` with reasons `time-cap`, `out-of-bounds` or `crashed`.

- Ground contact uses the physics gear/hull contact state (`body.onGround`), not a height threshold.
- Landing completion requires the 1000 ft checkpoint, touchdown and full stop below `0.5 m/s` for `50` ticks; the stopped state latches on actual ground contact without zeroing momentum.
- The mission is capped at `30 minutes` (`1800 s`); out-of-bounds ends the mission without marking the aircraft dead.

## Implementation mapping

- `src/physics/aero.ts` — lifting-surface aerodynamic model and local airflow.
- `src/physics/aircraft.ts` — aircraft assembly, forces and integration.
- `src/physics/rigid-body.ts`, `src/physics/physics-model.ts` — momentum and distributed-points models.
- `src/physics/surfaces.ts`, `src/physics/auxiliary-controls.ts`, `src/physics/flaps.ts`, `src/physics/wheel-brakes.ts`, `src/physics/gear.ts`, `src/physics/gusts.ts`.
- `src/core/world.ts`, `src/learning/mission.ts`, `src/learning/school.ts`.

## Limitations and risks

- Synthetic model parameters are not certified aircraft data.
- The wing-wake model is a compact first-order approximation, not CFD.
- Determinism depends on fixed seeds and the frozen reference contract; changing physics requires regenerating reference fixtures through project tools.

## References

- [ADR-004 configuration](../adr/ADR-004-configuration.md)
- [ADR-012 force-input impulse servo](../adr/ADR-012-force-input-impulse-servo.md)
- [Pluggable physics models task](../tasks/pluggable-physics-models.md)
- [Right-handed FLU frame task](../tasks/right-handed-flu-frame.md)

## Related pages

- [Aerodynamics](03-aerodynamics.md)
- [Brain architecture](06-skynerd-brain-architecture.md)
