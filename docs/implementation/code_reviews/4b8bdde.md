Audited current HEAD `4b8bdde` (working tree clean). Good news: the earlier attitude-teleport/gear-hack/ad-hoc aero hacks are gone and T15–T18 are committed. Remaining flags:

## 1. Fake physics / fake overrides

- **High — Free Flight stop directly zeroes velocity:** `src/learning/school.ts:2906` sets `body.velocity = new Vec3(0, 0, 0)` when stopped. This is a direct state override; better let brakes/friction/contact settle or latch `stopped` without teleporting momentum.
- **Medium/High — scripted ground threshold:** `src/learning/school.ts:2845` uses `onGround = body.onGround || body.position.z <= terrain + 2.0`. The 2 m fallback can classify low flight as ground; use contact/gear/hull state only.
- **High — inconsistent crash criteria:** `school.ts:2902` fails Free Flight when `body.damage >= 0.5 || up.z < 0.5 || lastGearDiag.length === 0`, while `DamageModel` crashes at `1.0` (`src/physics/damage.ts:10`). A lightly damaged but safe landing can be declared crashed by a second scripted threshold; unify around the physics damage model and actual gear/contact state.
- **Medium — scripted sinking timer:** `src/physics/rigid-body.ts:247-249` sets `sunk = true` when `waterContact && (position.z < 0 || waterSeconds >= 0.35)`. That’s a timer/height override, not actual hull submergence; derive from immersion/depth/buoyancy equilibrium.
- **Low — direct state perturbation:** `src/brain/adapters/simulator-adapter.ts:66-73` overwrites `body.velocity`/`attitude` when `scenario.perturb` is true. Fine as deterministic initial conditions/test setup, but document it as initial-state only and never runtime.
- **Verified clean:** `stepMachine()` has no attitude/position teleport; `gear.ts` has no artificial `0.45 * totalNormal` force; `aero.ts` has no `spinRateScale`/`gustAlphaScale`/`addRollYawMoment`/`highAlphaLiftBoost`/`thrustMax=3000`.

## 2. Fake aircraft parameters

- **High/Medium — `src/physics/aero.ts`:** `clMax = 3.30` for wing/aileron/flap planform, with `wingLiftCurvature` derived to hit a 40–45 mph stall; `stallLossRangeRad = 0.08`; `aileronWingAlphaCoupling = 0.50`; `separatedDampingScale = 1 - 0.65 * maxWingStallFraction`. A clean C172 wing CLmax near 3.3 is far above real ~1.4–1.6; this looks like parameter tuning to force the stall target. Needs physical justification (flaps/weight/airfoil data) or recalibration against real polar data.
- **Medium — `src/physics/contact.ts`:** `HULL_STIFFNESS=600000`, `HULL_DAMPING=35000`, `OBSTACLE_STIFFNESS=800000`, `OBSTACLE_DAMPING=40000`, friction `0.50/0.45`; hull point positions/radii/damage weights; damage formulas like `((impact-2.5)/16)^2 + penetration*0.6`, tree minimum `0.35`, wheel impact `>4.0`, overload `compression/0.035 - 3`. These are hand-tuned heuristics, not validated airframe parameters.
- **Bug in contact code:** `const staticCompression = wheel.name === "gear_nose" ? 0.035 : 0.035;` — dead ternary, same value both branches (`contact.ts` near line 282).
- **Medium — `src/physics/water.ts`:** `BUOYANCY_FRACTION = 0.45`, `DRAG_CD = 1.25`, `DRAG_AREA = 0.55`, hardcoded surface `z = 0`, equal buoyancy share by mass rather than displaced volume. Also `waterDepthAt()` exists on `CollisionWorld` but `WaterContact` never uses it — shallow water behaves like deep water.
- **Medium — `src/physics/gear.ts`:** `NOSE_WHEEL_STEER_MAX_RAD = 20°` mapped directly from full rudder; verify against C172 nosewheel steering limits/linkage.
- **Low — `src/physics/damage.ts`:** crash threshold `1.0`, cap `2.0` arbitrary; needs calibration rationale.

## 3. Bad rendering math

- **High/Medium — flare geometry still scales with visibility:** `src/app/lens-flare.ts` `flareVisibilityScale()` returns `2.5×` when the sun center is visible, `1–2.125×` for edge hits; `eyePolarFlare()` divides `theta` by `sizeScale`, and the GPU shader does the same. Tests explicitly assert `5 -> 2.5x` and “visibility scale grows geometry” (`test/nexus-medium.test.ts:1450,1501`). This conflicts with the fixed-size / “should not get bigger” requirement; decide whether visibility should fade intensity only or actually grow geometry.
- **Medium — flare orientation tied to eye/viewport right axis:** `lens-flare.ts` reference tangent is `[0, 1, 0]` (eye right), and `gpu-world-renderer.ts` uses `referenceAxis = vec3f(0,1,0)` in eye frame. If “not viewport orientation / never rotate” means independent of camera roll, this still follows viewport/eye roll; tests only check same-ray seam continuity, not roll invariance.
- **Medium — vertical centre mismatch:** `src/app/windshield-projection.ts:151-186` `projectEyeDirectionToPane()` uses `height * 0.5` instead of `centerY`, while `frontRay()`/`curvedSideRay()` accept `centerY`. Since the pilot eye line was moved off centre, the inverse projection helper can be vertically offset; pass `centerY` consistently. `screenGhosts()`/`lensFlareGeometry()` also assume `height * 0.5`.
- **Low — duplicated flare math:** TS `lens-flare.ts` and WGSL `gpu-world-renderer.ts` manually duplicate all angular constants/coeffs; risk drift.
- **Low — stale comment:** `src/app/main.ts:290` says GPU polar flare is disabled and flares are 2D ink, while GPU eye-polar shader is now active via `setEyeFlare`.

## 4. Secrets

- **No secrets found** in tracked source/config. Scanned for API keys, tokens, private keys, passwords, `.env`; only external URLs are Google Fonts and GitHub docs. `docs/tasks/player-trim-keys.md` is a false positive (keybindings doc). `weights/` (~7.3 MB) and `reference/` (~1.3 MB) are model/reference data, not credentials. Still check deployment/Wasmer environment variables outside the repo.

## 5. UX issues

- **Stale tooltip:** `index.html:132` side grip says “under 10% of the screen it hides”, but `panel-layout.ts` uses a 64 px collapse threshold. Update copy.
- **Stale Free Flight naming:** `src/learning/school.ts` state is still `land-on-runway` / `freeFlightState` comments say runway landing, while T17 now allows grass landing; rename/clarify comments/UI.
- **Unbounded correction storage:** `CorrectionRecorder` keeps every run forever with 60,000 rows/run and no total cap or Clear button; long sessions can grow memory/JSON download massively. Add explicit Clear/status/limit indicator (without auto-erasing).
- **Non-cryptographic hash:** `correction-recorder.ts` `stableHash` is FNV-like; if `referenceHash` is meant as integrity check, use SHA-256 or label it checksum.
- **Keyboard focus edge case:** `main.ts` `isEditableTarget` excludes inputs/selects/textareas but not buttons/links; pressing Space/keys while a button is focused can both activate UI and control the aircraft.
- **Accessibility:** canvas-heavy cockpit/plots/architecture diagram lack screen-reader equivalents; many controls rely on `title` rather than `aria-label`. Consider labels for plot canvases, sliders, and diagram info.
- **Stale docs:** `docs/documentation/11-summary.md` still reports a pre-existing `brain-control-chart.test` failure while recent task notes report full suite green; update the summary.

## 6. Missing pieces

- **No CI workflow:** `.github` is absent; `build:node`, `build:web`, `npm test`, `docs:check` are not enforced automatically.
- **Placeholder test:** `test/school.test.ts:10` is literally `check("placeholder", true);` — remove or replace with a real assertion.
- **Tree collision cap:** `src/app/landscape-collision.ts:61` stops adding tree colliders after 256 per query (`if (index > 256) break;`); dense forest areas can have visible trees with no collision.
- **Water depth unused in physics:** `WaterContact` ignores `waterDepthAt`; shallow shoreline water gets full buoyancy/drag.
- **No damage/collision visual feedback:** physics damage/crash/sunk flags and red/blue text exist, but there is no visible debris/smoke/damage deformation or impact effect in `cockpit.ts`/`scene.ts` for the “spectacular collision” request — only text/color/status.
- **Spin recovery vs run-5:** T18 updated entry/anti-spin/pullout, but `DiveElement` still ends at 70–80 mph while run-5 pulled out around 160 mph; verify the instructor matches the corrected profile you intended (or document why 70–80 is the instructor target).
- **`projectEyeDirectionToPane`/`projectWorldToPane`** are only covered by tests, not wired into runtime inverse projection; if overlays ever use them with off-centre eye line, fix centerY first.

Overall: physics architecture is much cleaner now; the biggest remaining risks are the scripted Free Flight stop/outcome thresholds, the unphysical `clMax=3.30`/heuristic contact-water parameters, and the flare visibility scaling conflicting with fixed-size/eye-polar intent.