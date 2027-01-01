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
| Rendered frames | Display refresh, or capped by the FPS control (`Off`, `10`–`120`; default `100`) | `src/app/frame-pacing.ts`; capped frames skip full physics/render/UI work until `1000 / cap` ms has elapsed |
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
- `TAXIWAYS` / `APRONS` (shared in `src/core/world.ts`): two 24 m taxiways connect the runway edges to paved parking pads — threshold/north (`x -40..-16`, `y 15..95`, apron `x -120..80`, `y 95..185`) and midfield/south (`x 768..792`, `y -100..-15`, apron `x 700..860`, `y -185..-100`). `isOnTaxiway`/`isOnApron`/`isOnPaved` cover them; `isOnRunway` remains runway-only for landing rules. CPU/GPU ground paint tarmac, yellow centrelines/edges, hold-short bars and apron stand markings; airport lights (`src/app/airport-lights.ts`) add blue taxiway edge lights, green taxiway centrelines, runway edge/threshold/end lights and apron floodlight poles/pools at night/dusk/dawn (off at noon). `H` toggles the aircraft landing/taxi spot lights (state on the aircraft; per C172S POH Section 7, the dual landing inboard/taxi outboard lights are mounted in the left wing leading edge at WS 100–118, each adding real dynamic spot-light illumination to terrain texels in the GPU fragment shader (and matching CPU ground path), visible at night/dusk/dawn and subtly at noon).
- `World`: gravity, reference sea-level density, optional Gaussian hills and bounds. `World.isInsideBounds` checks `|x|`, `|y|` and `z >= -10 m` against `halfExtent`. Flight aerodynamics uses ISA density from geometric altitude (`src/physics/atmosphere.ts`) and an altitude-profiled logarithmic wind/turbulence field (`src/physics/gusts.ts`).
- Terrain rendering (`src/app/land.ts`, `src/app/ground.ts`, `imperfect-graphics/src/core/wgsl.ts`) uses a signed continuous terrain height field where rivers are subtracted from the terrain and water exists wherever the resulting height is below sea level (terrain mesh clamped at the sea plane), blends land biomes across multiple 16 m texels for smooth curved transitions, and treats wet bog and mud as real terrain biome textures: below 2 m the shore is high-probability bog or mud, inland bog patches also occur, and water uses the depth opacity law over a procedural mud/bog terrain-texture bottom (opaque where the bed is > 5 m below the surface, gradually transparent as it approaches the surface). Bog is soft terrain: wheels and hull lose ground support there, dense mud drag/buoyancy swallow a landing airframe, and sinking in bog reports SUNK.
- Lesson flights default to `halfExtent = 800 m`; Free Flight and Drone Attack use a dedicated `9000 m` mission area (`MISSION_AREA_M = 9000.0` in `src/learning/mission.ts`, `src/app/school-show.ts`).

## Free Flight mission state machine

`src/learning/school.ts` implements `FreeFlightState`:

`runway-roll → rotate → climb-to-1000 → air-time → land-on-runway → stopped`, plus `failed` with reasons `time-cap`, `out-of-bounds` or `crashed`.

- Ground contact uses the physics gear/hull contact state (`body.onGround`), not a height threshold.
- Landing completion requires the 1000 ft checkpoint, touchdown and full stop below `0.5 m/s` for `50` ticks; the stopped state latches on actual ground contact without zeroing momentum.
- The mission is capped at `30 minutes` (`1800 s`); out-of-bounds ends the mission without marking the aircraft dead.

## Hexagonal near-field terrain

Terrain sampling uses three orientations of the same continuous land-use field (0°, 60°, 120°) within the near field (full blend out to `960 m`, smooth crossfade to the canonical 0° map by `1280 m`). Rotated copies of `SMOOTH`, `BOG`, `WATER_DEPTH` and `HEIGHT` are generated once at startup from the continuous field at rotated texel centres; the shader blends the three samples with normalised biome weights and keeps the far field on the single 0° texture.

- **Cost/memory:** rotated maps add about 3 MB of texture data and up to 3× near-field smooth/bog/depth/height samples; far-field sampling remains single-sample. Generation is deterministic and happens once at world creation, never per frame.
- **CPU parity:** `LandUse` exposes near-weight sampling on smooth weights, bog, water depth, height and normals; `Ground` passes camera-distance near weight through the CPU ground path.

## Loop bounds and safety limits

Every variable-length, retry, drain or collision-grid loop in the physics, AI, collision, world and pretraining paths carries an explicit upper bound directly in its loop header. The shared ceilings live in `src/core/loop-limits.ts`; the table below documents each constant, its value, the loop(s) that use it, and why that value was chosen.

| Constant | Value | Used by | Why this value |
| --- | ---: | --- | --- |
| `MAX_TENSOR_PUMP_STEPS` | `64` | `TensorNetwork.pump()` in `src/learning/servo-tensor.ts` | Normal cascade horizon is 2.5 decision units with a minimum stun of 0.1, so a normal sweep fires about 25 times; 64 is more than twice the normal maximum and stops a self-perpetuating cascade. |
| `MAX_PLAN_EXECUTOR_STEPS` | `64` | `PlanExecutor.step()` in `src/brain/learning/plan-executor.ts` | Normal execution breaks after one leg decision; 64 is a safety margin against malformed plan/leg state. |
| `MAX_ANGLE_WRAP_STEPS` | `4` | Angle-wrap loops in `src/learning/guardian.ts`, `src/app/hud-delta.ts` and `src/app/cockpit.ts` | Inputs are `atan2` angles in `[-π, π]`; normal differences need at most 1–2 wraps, and 4 guards oversized or non-finite angles. |
| `MAX_FLAP_NOTCH_STEPS` | `4` | `FlapActuator.command()` in `src/physics/flaps.ts` | There are four flap detents (`0–3`); the loop can never need more than three decrements, so 4 is a one-step safety margin. |
| `MAX_HEADLESS_FLIGHT_TICKS` | `1_000_000` | `while (exam.step())` in `FlightSchool.studentQuality()` (`src/learning/school.ts`) | At 100 Hz this is 10,000 simulated seconds, far beyond the 30-minute free-flight cap and all lessons; it prevents an endless headless exam if a flight never terminates. |
| `MAX_SESSION_FLIGHTS` | `10_000` | `SchoolSession.runToCompletion()` (`src/learning/school.ts`) | Caps endless lesson/retry loops far above normal curriculum attempt counts. |
| `MAX_SESSION_FLIGHT_TICKS` | `1_000_000` | `SchoolSession.runToCompletion()` per-flight loop (`src/learning/school.ts`) | Same 10,000-second headless ceiling per flight as the exam bound. |
| `MAX_GENETIC_CHUNK_STEPS` | `100_000` | `GeneticClassroom.advanceChunk()` (`src/learning/genetic-classroom.ts`) | The wall-clock budget is 14 ms; 100,000 iterations is far above normal work but stops a spin if clock or stop state misbehaves. |
| `MAX_GENETIC_PARENT_RETRIES` | `64` | `GeneticClassroom.breed()` distinct-parent retry (`src/learning/genetic-classroom.ts`) | Random parent selection normally succeeds in 1–2 draws; 64 attempts then falls back to the next parent in a deterministic order. |
| `MAX_RNG_REJECTION_ATTEMPTS` | `1024` | Rejection loops in `NumpyPcg64.integers()` and `lemire()` (`src/core/rng.ts`) | Rejection-sampling probability is tiny; 1024 attempts is a generous safety ceiling and then throws a clear error instead of spinning. |
| `MAX_RNG_PERMUTATION_RETRIES` | `64` | Masked draw in `NumpyPcg64.permutation()` (`src/core/rng.ts`) | Masked draws succeed in a few tries; 64 is a safety margin and then falls back to `j = i`. |
| `MAX_RNG_LINEAR_PROBE_STEPS` | `4096` | Linear-probe loops in `NumpyPcg64.choice()` (`src/core/rng.ts`) | The hash table is sized around 1.2k entries; probing is bounded by table length, and 4096 stops any full-table spin. |
| `MAX_GPU_DRAIN_WAIT_STEPS` | `100_000` | Asynchronous wait loops in `GpuTensorEngine.drain()` (`src/brain/gpu/engine.ts`) | Normal drains complete in a few awaits; 100,000 prevents an infinite spin on unresolved promises if a job never completes. |
| `MAX_GPU_PUMP_ITERATIONS` | `100_000` | Queue loop in `GpuTensorEngine.pump()` (`src/brain/gpu/engine.ts`) | Bounded by queued jobs; 100,000 protects against malformed queue state. |
| `MAX_GPU_BUDGET_ITERATIONS` | `100_000` | Batch budget allocation in `GpuTensorEngine` (`src/brain/gpu/engine.ts`) | Budget is finite and decreases per allocation; 100,000 protects against non-decrementing allocation. |
| `MAX_GPU_TAKE_ITERATIONS` | `100_000` | `GpuTensorEngine.takeFromClient()` (`src/brain/gpu/engine.ts`) | Remaining work decreases per take; 100,000 protects against malformed zero-length jobs. |
| `MAX_FLORA_GRID_ROWS` | `64` | Near queries in `treesNear`, `bouldersNear`, `housesNear`, `cloudsNear` (`src/app/flora.ts`) | Normal collision queries are about ±25 m (a few cells); 64 rows/cells is a large finite ceiling, and non-finite bounds are rejected. |
| `MAX_FLORA_GRID_CELLS` | `4096` | Same Flora grid loops (`src/app/flora.ts`) | Normal queries touch fewer than 16 cells; 4096 prevents huge or invalid queries from iterating millions of cells. |
| `MAX_GROUND_RAY_MARCH_STEPS` | `100_000` | Terrain ray march in `Ground.intersectRay()` (`src/app/ground.ts`) | March grows geometrically to `K`; 100,000 is far above normal probes but stops non-finite or non-progressing rays. |
| `MAX_GROUND_VISIBILITY_RAY_STEPS` | `256` | Shadow visibility ray in `src/app/ground.ts` | 8 m to 2000 m at 16 m steps is 125 iterations; 256 is about twice the normal maximum. |
| `MAX_LENS_FLARE_RAY_STEPS` | `1024` | `terrainRayBlocked()` in `src/app/lens-flare.ts` | Geometric march to 50 km normally takes about 150 steps; 1024 is a safety margin against non-progressing rays. |
| `MAX_PRETRAIN_CHUNK_STEPS` | `100_000` | Worker drive loop in `src/app/pretrain-worker.ts` | The chunk budget is 4 ms; 100,000 is far above normal work and adds an explicit ceiling alongside the wall-clock deadline. |
| `MAX_PRETRAIN_PARENT_RETRIES` | `64` | Parent retry in `src/app/pretrain-orchestrator.ts` | Same retry guard as genetic breeding; 64 attempts then falls back to the next parent in a deterministic order. |
| `MAX_BOOT_TRAINING_ITERATIONS` | `100_000` | Boot training loop in `src/app/main.ts` | Training is driven by trainer chunks; 100,000 iterations prevents an endless boot loop while remaining far above normal progress updates. |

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


## Summary

- Generated 60°/120° rotated copies of `SMOOTH`, `BOG`, `WATER_DEPTH` and `HEIGHT` from the same continuous land-use field at startup.
- Added near-field weight (full ≤ 960 m, fade to 0 by 1280 m) and mirrored three-orientation blending in CPU `LandUse`/`Ground` and GPU `WGSL_COMMON`/`GpuWorldRenderer` bindings 8–15.
- Normalised blended biome weights and kept far terrain single-sample 0°; documented memory/sample trade-off and added `test/hex-terrain.test.ts`.


## Alignment fix

- Rotated maps are generated as 768×768 centred on the global origin (0, 0), canonicalising each rotated world point modulo the 8192 m period before evaluating the continuous field and base-lattice jag indices.
- Sampling wraps world coordinates into the fundamental period first, rotates around the global origin and reads centred rotated maps without square-torus wrapping; GPU uploads use 768×768 with correct row strides.
- Tests now verify near-field rotated sampling aligns with the base field across the world, corners and period boundaries, and verify periodic consistency.


## Feature toggle

- Added toolbar `hex` checkbox (`#cbHexTerrain`) between shadows and peaks, checked by default.
- `RenderFeatures.hexTerrain` / `groundRender.hexTerrain` default true; `main.ts` syncs both.
- Frame uniform carries `hexTerrain : vec4f` (FrameRecord 480 bytes, setter) and WGSL `hexNearWeight` returns 0 when disabled, falling back to the single 0° base texture; CPU `Ground.nearWeightAt` does the same.
