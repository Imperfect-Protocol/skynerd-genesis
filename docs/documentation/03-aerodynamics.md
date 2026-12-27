# Aerodynamics

> **Abstract:** Lifting-surface aerodynamics, control-surface actuators, angle of attack, stall and spin behaviour, limits and coupling to the brain.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users.
>
> **Related:** [Documentation index](README.md) · [Flight physics](02-flight-physics-of-skynerd.md)

## Purpose and scope

This chapter summarises how forces and moments are produced in the simulator and how control demands from the brain reach the airframe. The authoritative implementation is `src/physics/aero.ts` and `src/physics/aircraft.ts`.

## Lifting-surface model

Each aerodynamic surface is evaluated from its local air-relative velocity, orientation and polar. Rather than substituting bank-angle thresholds, every surface computes local angle of attack and dynamic pressure:

```text
q = 1/2 * rho * V_local^2
L = q * S * C_L(alpha, ...)
D = q * S * C_D(alpha, ...)
M = r * F
```

where `q` is dynamic pressure in Pa, `rho` is air density in kg/m³, `V_local` is local airspeed in m/s, `S` is surface area in m², `C_L` and `C_D` are dimensionless coefficients, `r` is the lever arm in m and `F` is force in N. Forces and moments are summed in body axes and integrated by `RigidBody`/`DistributedPoints` models.

The wing model includes a first-order finite-span wake with a ground-image pair near the runway (`wingWakeVelocity`). This is a compact lifting-line approximation, not a CFD solver.

### Atmosphere and altitude

`src/physics/atmosphere.ts` implements the 1976 ISA standard atmosphere from geometric altitude (world Z): troposphere lapse rate `6.5 K/km` to 11 km, isothermal lower stratosphere to 20 km. `Aircraft.step()` passes local `densityAt(body.position.z)` into `RigidBody.step()`/`evaluateAero()`, so lift and drag scale with density and propeller thrust lapses by `rho / rho_sea`. At 3000 ft the standard density is ~1.121 kg/m³ (about 8.5% below sea level) and at 5000 ft ~1.056 kg/m³.

`src/physics/gusts.ts` applies a neutral logarithmic surface-layer profile over open grass (`z0 = 0.03 m`, reference height 10 m): mean wind scales as `ln(z/z0) / ln(z_ref/z0)` and gust/AoA turbulence intensity scales as `ln(z_ref/z0) / ln(z/z0)`, using each surface's height above ground. Density and turbulence are independent: density comes from ISA altitude, while wind/turbulence comes from the local surface-layer profile.

## Surfaces and actuators

`src/physics/surfaces.ts` defines four command channels and mechanical limits:

- **Aileron:** up `20°`, down `15°`, differential.
- **Elevator:** up `28°`, down `23°` relative to stabilizer; modelled as a hinged flap on the tail section.
- **Rudder:** `±17°44'`.
- **Throttle:** knob `[0, 1]` maps to engine throttle `[0.1, 1.0]`.
- **Slew:** surfaces rate-limit at `6.0 rad/s`; actuator positions never teleport.

Auxiliary controls add wing flaps (four detents, Vfe limits), independent left/right wheel brakes, and elevator trim (`src/physics/flaps.ts`, `wheel-brakes.ts`, `auxiliary-controls.ts`). Control-surface diagnostics report local airflow AoA relative to the deflected chord while force/stall physics uses parent-section incidence plus hinge circulation increments.

## Angle of attack, stall and spin

- AoA is the angle between local airflow and the surface chord; stall emerges from the lifting-surface polar rather than a hard-coded threshold.
- Departure/spin behaviour depends on yaw/roll asymmetry, sideslip and control inputs; deterministic procedural gusts (`src/physics/gusts.ts`) provide repeatable disturbance.
- The simulator exposes AoA truth internally only for diagnostics; live tensor inputs use measured instrument channels unless a synthetic sensor channel is explicitly enabled. Missing AoA is treated as unknown rather than fabricated (ADR-005).

## Coupling to control

`ImpulseServo` (`src/brain/learning/impulse-servo.ts`) treats brain output as a force demand `f_t` integrated at bounded rates:

```text
u_t = clip(u_{t-1} + clip(f_t, -1, 1) * rate * dt, L, H)
```

A zero demand holds the current lever. `gentle-guard.ts` applies fixed safety limits: pitch guard around 18°, maximum pitch 20°, per-channel gentle rates and reference margins. These guards are deterministic safety invariants and cannot be trained away. See ADR-012.

## Failure modes and limits

- Aerodynamic tables and coefficients are synthetic approximations; they are not certified aircraft data.
- Ground contact, stall/spin and structural limits are model behaviours, not real-aircraft envelopes.
- Fixed gentle-guard and servo limits can mask aggressive learned outputs by design.
- Changing physics or reference fixtures requires regeneration through project tools to preserve golden behaviour.

## References

- [ADR-005 energy tensor boundary](../adr/ADR-005-energy-tensor-boundary.md)
- [ADR-012 force-input impulse servo](../adr/ADR-012-force-input-impulse-servo.md)
- [Accurate flight physics task](../tasks/accurate-flight-physics.md)
- [Flaps and wheel brakes task](../tasks/player-flaps-wheel-brakes.md)

## Related pages

- [Flight physics](02-flight-physics-of-skynerd.md)
- [ExecutiveTensor](07-tensors-and-fuzzy-components/executive-tensor.md)
- [Machine learning: ExecutiveTensor](08-machine-learning/executive-tensor.md)
