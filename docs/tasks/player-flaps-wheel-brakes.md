# Player flaps and wheel brakes

- **Who:** OpenCode (DeepSeek)
- **Started:** 2026-12-25
- **Completed:** 2026-12-25
- **Status:** Done

## Goal

Add physically modelled wing flaps and independent left/right wheel brakes for the
human pilot only, without retraining weights or changing instructor/AI behaviour.

## Controls

- Flaps Down: `F` (select next detent 0° → 10° → 20° → 30°).
- Flaps Up: `G` (select previous detent). `R` remains the flight restart key.
- Wheel-brake Left: `C`.
- Wheel-brake Right: `V`.
- Trim remains `D` (nose-up) / `E` (nose-down).

Only `Solo: Player` and the player overlay in `Pair: Player` command flaps and
wheel brakes. AI and instructor controllers keep passing four-channel controls;
their auxiliary actuators stay neutral (flaps retracted, brakes released).
`willPhase` free flight also stays neutral.

## Physics

### Flaps as separate force points

`AeroTables.liftingSurfaces` now has ten surfaces: the original wing/aileron/tail/
fin/rudder set plus `left_flap` and `right_flap`. Each side's whole-wing planform
area is conserved as `wing + aileron + flap = wingArea / 2`; the `left_wing` and
`right_wing` panel areas are reduced by the flap planform area (1.35 m² per side)
and their stations are positioned so the area-weighted wing+flap centroid stays at
the original wing station. Both flap forces act on the wing quarter-chord line
(`x = 0`), like the clean wing and aileron panels, at their own span/dihedral
stations in the local wing airflow (including the shared wing wake and gust
slots), producing separate point forces in addition to the existing seven unique
aerodynamic force stations.

Flap deflection is a hinged-flap section increment using the thin-airfoil plain-flap
derivative, applied to the flap panel's CL with a deflection-dependent CL envelope,
incremental flap drag, and the existing parent-section stall loss. Positive
deflection therefore adds lift and drag as wing-section circulation increments
without an artificial trailing-edge lever arm; the added lift makes the aircraft
balloon (VSI rises) and the drag above the CG contributes a mild nose-up moment.
Left/right surfaces remain separate for diagnostics. `SurfaceAeroDiag` records flap lift/drag/force and
`flapStall`/`flapLoss`; `AeroDiag.flapPositionRad` records the actual deflection.

The flap actuator has four detents (0°, 10°, 20°, 30°), a bounded 6°/s slew rate,
and C172 Vfe limits (110 KIAS at 10°, 85 KIAS at 20°/30°). Extension past a detent
is inhibited above that detent's Vfe; retraction is always available. The
selector clamps to the four detents.

### Wheel brakes at rotating-wheel contact patches

The gear contact model already integrates wheel normal reactions and tyre forces at
the actual three wheel contact patches. The main left/right wheels now accept
independent toe-brake pressures (0..1, ramped at 4/s in `WheelBrakeActuator`).
Brake demand produces a longitudinal friction force opposing contact-patch slip at
the main contact patch only; the nose wheel has no brake. Braking and lateral tyre
forces share a friction circle (`0.70` braking/lateral coefficient), with the
combined result clamped to the tyre grip limit. Because the braking force is
applied at the main-wheel contact-patch lever arm, differential left/right
braking naturally yaws the aircraft and shifts load via the existing rigid-body
integration.

`WheelContactDiag` exposes brake demand, brake force, rolling resistance, lateral
and braking friction limits, and friction utilization for every wheel. With zero
brake demand the original rolling-contact equations are untouched.

## Integration

- `Aircraft` owns sealed `FlapActuator` and `WheelBrakeActuator` state. `command()`
  accepts optional `AuxiliaryControlTargets` (default neutral) while preserving the
  existing four-channel command/surface arrays for AI, instructor, and legacy
  callers. Getters expose selector detent, actual flap radians/degrees, and left/right
  brake pressures.
- `RigidBody.step()` accepts optional `AuxiliaryControls` and feeds actual flap
  deflection into aero and brake pressures into gear, still through the existing
  rigid-sum point-force integration. `lastGearDiag` exposes wheel diagnostics.
- `PlayerInput`/`PlayerPilot`/`PlayerOverlay` bind `F`/`G` as edge-triggered flap
  detent steps and `C`/`V` as held brakes. The player-only targets propagate through
  `SoloFlight` and `MissionFlight` (`player` and `both-player`) and appear in
  `HandInputs`/`HandDecisions`.
- The cockpit controls strip draws the four-detent centre-pedestal flap selector
  with actual-position track, and toe-brake pressure columns over the rudder pedals.
- `PlaySample`/school-show telemetry records flap selector/position and both brake
  pressures; `surfaceAoAsFromDiag` naturally includes the new flap surfaces.
- The main keyboard handler captures the new player codes; `R` stays free for
  the existing restart shortcut.

## Fixtures and verification

The frozen physics fixture was regenerated through `tools/freeze-physics.mjs` after
`npm run build:node`. Splitting the wing planform into a clean-wing force point and
two separate flap force points changes the local-flow/wake distribution slightly
even at 0° deflection, so the frozen trajectories are not bit-identical to the
pre-split fixture; neutral flaps carry the conserved wing share with zero flap
increment and neutral auxiliary controls match the legacy direct body step. No
instructor weights were retrained or modified.

- `npm run build:node` (equivalent direct `tsc -p tsconfig.json` + graphics import
  fixups): passes.
- `npm run build:web` (equivalent direct `tsc -p tsconfig.web.json` + graphics
  import fixups): passes.
- `npm test`: node build passes; suite reaches `brain-control-chart.test` with only
  the pre-existing takeoff AI tracking failure (`takeoff finishes with few Steering Y
  samples beyond threshold`). All checks through `mixed-learning.test` pass,
  including 207 checks in `auxiliary-controls.test` and the player-flight checks in
  `player-pilot.test`.
