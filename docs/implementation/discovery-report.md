# M0 — Repository and simulator discovery report

**Milestone:** M0 (reconnaissance only — no source changes)  
**Date:** 19 December 2026  
**Plan:** `docs/HEBBIAN_FLIGHT_CONTROL_AGENT_PLAN.md` v0.1 + Appendices A/B v1.2  
**Repository state at inspection:** branch `skynerd_new_brain`, HEAD `62c5725`
("Merge branch into tensors_astra"), working tree clean in this
repository (one untracked directory outside it: `../verify-gallery/`).
No user changes were overwritten or discarded.

---

## 1. Repository tree (source depth)

```
skynerd_genesis/
├── docs/                      # the Astra plan + appendices (this report's contracts)
├── reference/                 # frozen golden fixtures (JSON) the tests validate against
│   ├── golden-baseline.json   # frozen Python swarm behaviour (schema skynerd-golden/1)
│   ├── vector-ref.json, rng-ref.json, flight-ref.json
│   ├── c172-frozen.json, c172-physics-frozen.json, c172-episodes-frozen.json
├── src/
│   ├── core/       config.ts  world.ts  vec.ts  quaternion.ts  rng.ts
│   ├── net/        events.ts (EventQueue, StunTimer)  signal.ts
│   ├── physics/    aero.ts  aircraft.ts  rigid-body.ts  surfaces.ts  gear.ts
│   ├── learning/   instruments.ts  neurons.ts  servo-tensor.ts  error-neuron.ts
│   │               flight.ts  school.ts  mission.ts  pilot.ts
│   │               aircraft-controller.ts  guardian.ts  flock.ts  singularity.ts
│   ├── mission/    carpet.ts
│   ├── pipeline/   # WebGPU rendering (scene graph, kernels, renderer) — graphics only
│   ├── app/        # browser UI (main.ts, cockpit.ts, school-show.ts, …)
│   └── index.ts    # public library exports
├── test/           # 9 suites, custom harness, run headless on Node
├── tools/          # debug probes (nan-hunt, freeze-c172, tensor-debug, …)
├── server/, web/   # standalone SSR deploy targets (Wasmer)
└── package.json, tsconfig{,.web,.refactor}.json, vite.config.js, wasmer.toml
```

## 2. Language, runtime, build and test commands

- **Language:** TypeScript (strict), ES2022, ESM. Zero runtime npm dependencies;
  `tsc` is the system compiler. Rendering is WebGPU (WGSL) + Canvas2D in the
  browser app only.
- **Test command:** `tsc -p tsconfig.json && node build/test/run.js`
  (the `npm test` script; npm itself was not invoked — the compiler and Node
  runner were run directly, per project rules).
- **Web build:** `npm run build:web` (`tsc -p tsconfig.web.json`), dev via
  `dev-server.mjs`; deploy target Wasmer (`wasmer.toml`).
- **Test framework:** bespoke minimal harness (`test/harness.ts`:
  `check/section/finish`), imported by `test/run.ts`. No jest/vitest.
- **RNG:** `NumpyPcg64` (`src/core/rng.ts`) — exact emulation of NumPy's
  PCG64 Generator, frozen against `reference/rng-ref.json`.

**Commands run during M0 (all safe, no hardware/network):**

| Command | Result |
|---|---|
| `tsc -p tsconfig.json` | exit 0, no diagnostics |
| `node build/test/run.js` | **236 checks passed, 0 failed** (vec 81, events 104, config 153, rng 174, physics 180, episode 202, units 209, school 210, pipeline 236 — cumulative counts) |

## 3. Simulator and aircraft model

- **Simulator:** the repository's own in-process deterministic flight
  simulator. There is **no external flight simulator** (no FlightGear/X-Plane
  bridge). Physics: `src/physics/` — 6-DOF rigid body (`RigidBody`), quaternion
  attitude, body-frame rates (p, q, r), implicit rotational damping,
  coefficient-table aerodynamics (`AeroTables`), rate-limited actuators
  (`SurfacesState`), tricycle gear contact laws (`GearContact`), flat-plateau
  terrain + Gaussian hills (`World`).
- **Aircraft:** a synthetic **1111 kg "battle-C172"** — C172-inspired geometry
  (16.17 m² wing, 11 m span) with deliberately tuned coefficients (clMax 2.2,
  alphaStall 0.35 rad ≈ 20°, 3000 N static thrust, ground-effect "glue").
  Per the README and the frozen-reference notes, this is a *research toy
  model*, qualitatively right, not a validated C172: the project's own README
  states the flight dynamics are known to be off (especially spin recovery).
  **None of its thresholds are POH values.** Any "aircraft limits" used by the
  Astra prototype must be labelled as synthetic-model constants.
- **Determinism:** fixed dt = 1/50 s physics; identical state + inputs + seed
  ⇒ identical trajectories (proven bit-exact against frozen references,
  including full learned-policy episodes).

### Clocks (frozen contract, `core/config.ts` `CLOCKS`)

| Clock | Value |
|---|---|
| Physics | 50 Hz, dt = 0.02 s, fixed |
| Decision window | 0.2 s (every 10 physics ticks, 5 Hz) |
| Motion (swarm) | 10 Hz |
| Vision (swarm) | 2 Hz |
| Episode horizon | 20.0 s (free flight; missions unbounded) |
| Classroom epoch | one per demonstration (monotonic counter) |

## 4. Available sensor fields, units, frames, rates

The "instruments" (`src/learning/instruments.ts`, `physics/aircraft.ts`) read
the simulator's body state directly. There is **no sensor-error model**: no
noise, latency, dropout, quantisation beyond gauge binning, or validity
flags. In plan terms these are noiseless reads of privileged simulator state.

| Field | Source | Unit / frame | Rate |
|---|---|---|---|
| position | `body.position` | m, world +Z up | 50 Hz |
| altitude | `body.position.z` | m above origin (terrain plateau 95 ft) | 50 Hz |
| velocity | `body.velocity` | m/s, world frame | 50 Hz |
| airspeed (ASI) | `velocity.length()` | m/s → mph on panel | 50 Hz |
| vertical speed (VSI) | `velocity.z` | m/s → fpm on panel | 50 Hz |
| heading | atan2 of body-forward | rad from +X (north), right-positive | 50 Hz |
| pitch (deck) | `body.deckPitch` | rad, nose-up + | 50 Hz |
| bank | `body.bank` | rad, right-wing-down + | 50 Hz |
| body rates p/q/r | `body.rateP/Q/R` | rad/s (roll/pitch/yaw, body axes) | 50 Hz |
| turn coordinator | derived from q, r, φ, θ | normalised to ±3× standard rate | 50 Hz |
| throttle position | actuator position ch. 3 | 0..1 | 50 Hz |
| engine RPM | **synthesised** `700 + 2000·throttle` | RPM (fake gauge) | 50 Hz |
| HSI bearing-to-target | `headingErr` vs optional `targetBearing` | normalised signed angle | 50 Hz |

The panel quantises these via `GaugeBins` (hard threshold edges) into
sub-panels: `location [alt, hsi]`, `energy [alt, asi, vsi, pitch, rpm]`,
`flight [vsi, asi, pitch, bank, turn]`, `controls [ail, elev, rud, thr]`.

## 5. Available ground-truth fields (labels/evaluation only)

- `RigidBody.step` returns `AeroDiag`: **alpha (AoA), beta (sideslip),
  qDyn, lift coefficient, lift, drag, thrust, ground-effect factor** —
  physics-internal truth, *not* exposed through any instrument channel.
- `classifyOutcome` (crashed / stalled / out_of_bounds / alive) — episode-level
  truth label; its "stall" is a **speed heuristic** (`speed < 4 m/s for 1.5 s`),
  not an AoA-based stall model.
- Deterministic teacher classifiers (`classifyLocation/Energy/Flight/Controls`)
  label any binned panel — used as the supervision signal the sensor tensors
  stamp. These are code, not data.
- No spin/departure truth labels, no load-factor truth, no wind/turbulence
  model at all (`World` holds only gravity and constant rho).

## 6. Control commands and actuator response

- **Single input path (sealed):** `Aircraft.command(targets, dt)` — commanded
  targets per channel `[aileron, elevator, rudder, throttle]`; the machine's
  inputs and actuators are private.
- **Command vocabulary:** the AI commands *lever stops* (9/11/9/7 stops per
  channel) or `ACTION_HOLD`; the hand drives at most one lever per decision
  window at `ACTION_DELTA = 0.05` rad/window, clamped to hardware limits
  (`SURFACE_LIMITS`, ±0.35 rad surfaces, 0..1 throttle).
- **Actuator response (measured, separate from command):**
  `Aircraft.surfacePositions` — rate-limited slew at 6.0 (rad/s or range/s),
  clamped at mechanical limits. `Aircraft.handCommands` returns the commanded
  values. **Command vs measured separation already exists** at the machine
  boundary — a good foundation for the plan's ActuatorFeedbackTensor.
- **Baseline conventional controller:** exists and is deterministic —
  `InstructorPilot`/`stabilizeTargets` (altitude/pitch/bank cascade),
  `guardian.isDangerous` takeover, plus the servo's built-in reflex table
  (`SERVO_REFLEXES`, e.g. stall→push+full power, yaw→opposite rudder).
  Thresholds (55 mph danger speed, 145 mph overspeed, 50° bank, −15° pitch,
  −12 m/s sink) are **synthetic-model constants, not aircraft limits**.

## 7. Force feedback

**Absent.** Nothing in the repository measures or simulates control-column
forces: no force sensor model, no artificial feel, no vibration cue. The
existing `ControlsTensor` reads **measured lever/surface positions at their
stops** — yoke *position*, not force. The plan's force-based ControlsTensor
cannot be fed from real data in this repository; a clearly-labelled synthetic
force-signal generator (test fixture only) would be required, or an ADR
reinterpreting ControlsTensor for this stack (see §12).

## 8. Current architecture (the "brain" as it exists)

Eight sparse tensors in `src/learning/servo-tensor.ts`, one `AiPilot` per
drone, driven by `TensorNetwork`:

- **Sensor tensors** (Location/Energy/Flight/Controls): key = binned panel ×
  own previous class × goal element × skill-patch bin → named class axis.
  Classification = deterministic teacher fallback + fuzzy neighborhood recall
  over an EMA time-decay stack (`PulseNeuron`, `neurons.ts`; 4 layers + static
  tail store, per-tensor EMA 0.90–0.98, float32 storage, weights clamped
  [0, 5], baseline 0.1, may depress below baseline = the existing
  "anti-Hebbian arm").
- **Goal tensor:** fuzzy state machine (goal × element × situation-bus →
  new goal × element).
- **Two skills patch panels** (left=perception, right=execution): one wire per
  signal pair + a bridge wire; the only tensors with stochastic exploration
  noise (in consolidation passes).
- **Servo tensor:** the skills' forwarded payload (goal, element, energy
  class, flight class, two coherence bins) → one lever stop or hold-all;
  epsilon-greedy over recalled cells; reflex fallback below the fire bar.
- **Error neurons** (`error-neuron.ts`): one per tensor; observe tensor error,
  pump a signed proportional delta into that tensor's own cells; sign flips
  when a pump grew the error. Local, no backprop.
- **Learning today:** (a) demonstration *stamping* (`imprint`/`impose`) —
  immediate, reward-free; (b) dense per-tick reward (EMA-baselined error-norm
  improvement, `DenseReward`) credited at decision boundaries through
  `reinforce()`: an eligibility list of the **last 10 decisions with 0.7
  per-decision decay** — decision-indexed, not simulation-time-exponential;
  (c) episode-end `settle` (−2 crash / +0.5 survive).
- **Dispatcher/scheduler:** each tensor is a node with a stun timer
  (`TensorNode.receive` → stun; `TensorNetwork.pump` sweeps: earliest
  relaxation first, node-id order, settle horizon 2.5 decision units, "no
  news" gossip law). **The stun timeout is ISRLU-based**
  (`stunTimeout(reward)`: `0.1 + 0.5·(1 − reach)`, reach folded through
  ISRLU of `reward − 1.5`), in *decision units* (0.1–0.6), on the network's
  own float clock — see §11.
- **Deterministic, non-trainable safety today:** guardian takeover +
  reflex table + instructor stabilizer. No typed proposals, no reason codes,
  no formal envelope guard — but the *separation* the plan demands
  (deterministic safety outside plastic weights) is already the house style.

## 9. Reusable modules (mapping to the plan)

| Plan module | Existing reuse |
|---|---|
| sim_time, deterministic clocks | `core/config.ts` `CLOCKS`, fixed-dt stepping in flights |
| SensorFrame / recording / replay | **Missing** (golden fixtures exist but no episode recorder) |
| axis_spec / soft encoding | Partial: `GaugeBins` hard edges; 24-bin signed circle for pitch/bank/HSI (cyclic, wrap at ±180°) |
| LocationTensor | Exists (position/heading flavour, class = packed panel) |
| FlightTensor | Exists (attitude/motion classes) |
| EnergyTensor | Exists but **ASI/VSI/pitch-based; no AoA/sideslip/load input**; stall class from ASI alone (frozen Python parity — plan explicitly forbids this for the new tensor) |
| ControlsTensor | Exists but reads positions, not forces |
| ManeuverTensor | **Missing** (temporal recurrence exists via prev-class in keys, but no multi-window sequence tensor) |
| MissionTensor | Partial: `mission.ts` chain + tokens (hard-coded curriculum, not a schema-validated MissionRequest proposal) |
| IntuitionTensor | **Missing** |
| ActionArbiter | Partial analog: guardian + reflexes (deterministic, non-plastic); no typed proposals/reason codes |
| ServoTensor + baseline | Exists (supervisory policy over lever stops; baseline controller exists) |
| ActuatorFeedbackTensor | **Missing** (but command/measured separation exists at `Aircraft`) |
| ErrorTensor / OutcomeEvaluator | Partial: `ErrorNeuron`, `DenseReward`, `classifyOutcome`; no OutcomeVector, no attribution windows |
| PlasticityGate | **Missing** (learning is always on in the swarm/school paths) |
| Eligibility traces (sim-time) | Partial: decision-indexed decay list in `reinforce()`; not `exp(−dt/τ)` in sim time |
| Reward-modulated Hebbian | Partial: dense reward × decayed recent decisions (three-factor-*shaped*, no pre/post timing) |
| Anti-Hebbian competition groups | **Missing** (only below-baseline depression exists) |
| STDP (pair rule, event encoding) | **Missing entirely** |
| Config/aircraft profiles | **Missing** — all thresholds are hard-coded TS constants (frozen for parity) |
| Experiment runner, paired seeds | **Missing** (seeds/RNG infrastructure exists) |
| WebGPU tensor compute | **Missing** — `pipeline/` is rendering-only; `GpuTensorService` is reserved in `WEBGPU-PLAN.md` §8 but not built |

## 10. M0 report additions required by the appendices

### 10.1 Value classification (measured / simulator-only / classified / proposal / command)

- **Measured observations** (noiseless simulator reads): position, altitude,
  velocity, airspeed, vertical speed, heading, deck pitch, bank, body rates,
  turn-coordinator reading, throttle position, surface positions (actuator
  *response*), commanded lever targets.
- **Simulator-only labels / privileged truth:** `AeroDiag` (alpha, beta, qDyn,
  CL, lift, drag, thrust, ground effect), outcome labels, teacher classes,
  the synthesised RPM gauge, all guardian/reflex thresholds.
- **Classified features:** the four situation codes (location/energy/flight/
  controls classes), coherence bins, goal/element ids, situation bus state.
- **Proposals:** in plan terms, *none today* — the goal tensor's element
  transition and the instructor's teaching actions are the closest analogues,
  but there is no typed MissionProposal/IntuitionProposal.
- **Actuator commands:** `NetworkDecision.actions` (lever stops),
  `ServoPolicy.commandFrom` targets, `Aircraft.handCommands`; applied via
  `Aircraft.command()` only.

### 10.2 Event/spike-based or continuous-valued?

**Continuous-valued.** Activations are float32 weight masses in sparse keyed
memories; recall is graded (EMA-mixed, fuzzy-neighbourhood) and the servo
picks argmax over option cells. There are **no discrete neural events/spikes
in the plan's sense**: an activation never becomes an event. The words
"fire"/"pulse"/"stun" in this codebase mean (a) a memory *write* into the EMA
stack (`PulseNeuron.fire`), (b) a tensor-node dispatcher transition, or
(c) the decision-window cadence — all tensor-level or memory-level, never
per-neuron spike emission. Per-neuron temporal state (last-event tick,
refractory-until, pre/post traces) does not exist. Pair-based STDP is
therefore **not implementable on the current representation without adding
an explicit event-encoding layer** (threshold+hysteresis detector or the
differential-Hebbian continuous alternative, per Appendix B.4).

### 10.3 Which clock does the scheduler use?

TypeScript-owned deterministic time only: physics 50 Hz fixed dt; decisions
every 10 ticks; the tensor dispatcher runs on its own float clock in
*decision units* advanced by ISRLU stun delays (0.1–0.6) up to a 2.5-unit
settle horizon per decision window; the classroom epoch is one per
demonstration. Wall-clock/GPU time never enters neural or physics time
(browser pacing is presentation-only). This satisfies the appendix's
TypeScript-owns-time principle, but the dispatcher clock is **not** derived
from integer ticks — it is a float accumulation of stun delays.

## 11. Appendix A / B mapping — implemented, missing, not inferable

**Already implemented (baseline to preserve):**
deterministic replay (bit-exact goldens), fixed-dt sim clock owned by TS,
tensor-as-population vocabulary (class axes, not single neurons), sparse
associative memories with weight bounds and float32 storage, an
eligibility-shaped reward-modulated update (co-activity list + signed reward),
below-baseline depression, deterministic non-plastic safety authority
(guardian/reflexes/stabilizer), an EMA memory-decay mechanism (different
purpose from Appendix A's EMA *readout*, but same family), and the tensor-wide
scheduler whose delay is load/reward-scaled.

**Missing (per plan + appendices):** everything in §9's "Missing" rows —
typed axis/tensor/frame contracts with validity/confidence/units, recorder
and replay reader, soft scalar membership + cyclic sector encoding +
multi-label hazard axes + explicit unknown policy, AoA-aware EnergyTensor,
force-based ControlsTensor (or redefinition), ManeuverTensor with sim-time
windows and hysteresis, schema-validated MissionRequest → proposal,
IntuitionTensor → proposal, deterministic ActionArbiter with reason codes
(A1–A10), ActuatorFeedbackTensor, ErrorTensor/OutcomeVector with
action-attribution windows, PlasticityGate with block reasons, sim-time
exponential eligibility traces, pair-based STDP with event encoding,
`unsupervised_stdp` / `reward_modulated_stdp` / `unpaired_timeout_ltd` /
`anti_hebbian_competition` / `learnable_delay` as independent flags,
`off`/`shadow`/`sim_experiment` learning modes, config/profile loading,
experiment runner with paired seeds, WebGPU tensor compute, sensor/actuator
fault models.

**Cannot be inferred from the current code (needs user decision, see ADRs):**
the plan and appendices repeatedly instruct Astra to inspect "the current
tensor-wide **log-sigmoid** scheduler" and its "log-sigmoid delay calculation".
**No log-sigmoid delay function exists in this TypeScript repository.** The
actual tensor scheduler delay is the ISRLU-based `stunTimeout(reward)` in
`servo-tensor.ts`; `Config.stunK`/`stunMidpoint` ("sigmoid steepness in stun
delay", "signals in cluster at the sigmoid midpoint") are ported Python-era
swarm knobs that are **not referenced by any current code path**; `net/events.ts`
`StunTimer` is a plain delay timer. The description in Appendix A.3 Option A
("delay grows with the accumulated number of inputs in an epoch") matches the
original Python dispatcher, not the current TS law. The working interpretation
for M1+ — to be confirmed by ADR-001 — is that `legacy_tensor_scheduler`
means the current ISRLU stun-sweep dispatcher, preserved unmodified as the
experimental baseline.

## 12. Deviations requiring an ADR

- **ADR-001 (proposed): scheduler identity.** Treat `TensorNetwork`'s ISRLU
  stun-timeout dispatcher sweep as the plan's "legacy tensor scheduler"
  baseline; record that no log-sigmoid function exists in this repo.
- **ADR-002 (proposed): module home.** Plan §7 suggests `src/brain/**`. The
  existing `src/learning/**` is golden-frozen Python-parity code that must not
  be perturbed. Proposal: new `src/brain/**` tree for the Astra prototype
  (contracts, tensors, arbitration, learning, evaluation, adapters, logging),
  reusing `src/physics`, `src/core` unchanged.
- **ADR-003 (proposed): ControlsTensor semantics.** The plan requires
  measured control *forces*; the simulator has none and the existing
  ControlsTensor reads lever *positions*. Options: (a) synthetic
  clearly-labelled force generator for tests only, ControlsTensor stays
  position-fed; (b) add a synthetic feel-force model to the aircraft.
  Recommendation: (a) for v0.1.
- **ADR-004 (proposed): configuration.** All class centres, gauge edges,
  envelope thresholds are hard-coded constants (frozen for parity). The plan
  requires profile-loaded thresholds. Proposal: profile objects in
  `src/brain/config/` that *read* the frozen constants by default and can be
  overridden per experiment, without editing the frozen modules.
- **ADR-005 (proposed): EnergyTensor boundary.** The frozen
  `classifyEnergy` labels stall from ASI alone, which the plan forbids for
  the new tensor. The new brain EnergyTensor must use AoA (available as
  physics truth via `AeroDiag`, usable as a labelled synthetic sensor channel)
  and output `unknown` when evidence is missing. The frozen classifier stays
  untouched; both coexist.
- **ADR-006 (proposed): eligibility semantics.** The existing
  `reinforce()` decay is decision-indexed (0.7 per decision, last 10). The
  plan/appendix requires `exp(−dt/τ_e)` in simulation time with separate
  short/long taus. The new trace module implements the sim-time law; the
  existing path remains the B0/B1-adjacent baseline inside the frozen stack.

## 13. Blockers, assumptions, and proposed next step

- **No blockers for M1.** The repository is green (236/236 checks) and its
  conventions, clocks, RNG, and physics are fully understood.
- **Standing assumptions:** (1) "measured" means noiseless simulator reads —
  no sensor-error model exists and none will be invented silently; (2) all
  current flight thresholds are synthetic-model constants, never aircraft
  limits; (3) the Astra prototype builds beside the frozen stack, which keeps
  its bit-exact goldens.
- **Proposed next step (M1):** implement the core tensor contracts
  (`AxisSpec`, `AxisActivation`, `TensorSpec`, `TensorFrame`, `SimTime`,
  typed ids, validation, serialization round-trip) in `src/brain/core/` with
  the plan's M1 test list, plus ADRs 001–004 as decisions are confirmed.

**M0 exit gate: PASS** — report complete; every claim above is grounded in
the inspected code and the recorded test run; no unverified assumption is
stated as fact; no source code was changed in this milestone.
