# mixed-backprop-hebbian-learning

## Goal

Replace today's narrow learning surface (only the servo tensor's `reinforce()`
plus Pair-mode error waves) with a mixed backpropagation + Hebbian learning
scheme that trains **all 8 tensors** during flight:

- **Hebbian learning** promotes good behaviours: cells that fired on the path to
  a good outcome get strengthened.
- **Anti-Hebbian learning** cancels noise: cells that fired on the path to a bad
  outcome get weakened (the same rule with a negative reward).
- **Backpropagation / gradient-style error propagation**: the instructor's
  negated difference (`expected − actual`, applied as a depression of the
  student's wrong cell and a promotion of the teacher's cell) keeps flowing
  upstream through the tensor cascade, but each hop is attenuated by the
  incoming weight and local error magnitude (weighted negated difference),
  rather than a fixed pump.

## Current behaviour (before)

- `reinforce()` in `src/learning/servo-tensor.ts` fires **only the servo
  tensor** and is called only from `mission.ts`.
- The error wave (`teach()` → `servoErrorLaw`/`panelErrorLaw`/`goalErrorLaw`/
  `sensorErrorLaw`) is the negated-difference backprop, but only runs in Pair
  modes (`learnFromInstructor` is called only by `PairController`); solo `ai`
  mode has **no learning at all**.
- `imprint()` stamps all 8 tensors, but only during headless demos.

## Expected behaviour (after)

1. Fired observations (sensor keys, goal key, panel wire keys) are recorded at
   decide/forward time so any tensor can be reinforced for the actions it
   actually took.
2. `reinforce()` fires **all 8 tensors** with a signed, decaying reward:
   positive reward strengthens the fired cells (Hebbian promote), negative
   reward weakens them (anti-Hebbian noise cancellation). Hops away from the
   servo decay.
3. Solo `ai` mode teaches: the twin instructor watches beside the student and
   the negated-difference wave runs there too, not only in Pair modes.
4. Error-wave hop weights scale with incoming weight × local error instead of a
   fixed pump.

## Constraints

- Deterministic (same seed → same learning trajectory).
- **Offline weights training is NOT touched**: the offline pipeline keeps
  classic backpropagation and the weights stay as they are now (user
  instruction, 2026-12-25). The hybrid algorithm applies to pre-training
  and the in-flight students only.
- Pre-training must be accurate.
- Execution: a fixed pool of 4 Web Workers (the M2's 4 performance cores);
  tensor operations queued into a single GPU schedule (the
  `src/brain/gpu` queued engine), executed on GPU with the exact CPU
  fallback.
- The GA runs "mix and match": a class (= iteration = all N students) ends
  after a randomly drawn sample budget; then elites are kept and the rest
  rebred from them.
- Boot table rows: tensors and flight lessons; columns: total samples per
  lesson, samples completed in the current lesson, iterations (classes)
  done.
- Done → the k-best students land in-flight and keep learning (already
  built in `genetic-student-pretraining`).

## Result (2026-12-25)

All four changes landed:

1. **Fired trace** — `NetworkDecision.trace` (a `FiredTrace`) is materialized
   at decide time in `TensorNetwork.firedTrace()`: the four sensors'
   classified cells, the goal's self-loop key, both panels' wire companies
   with their bridge cell, and the servo's fired command. `AiPilot` keeps the
   last 10 traces (holds included) as the eligibility window.
2. **Generalized reinforcement** — `ServoPolicy.reinforce(traces, reward,
   epoch)` fires all eight tensors with the signed, per-decision decayed
   amount: +reward promotes every co-active cell (Hebbian), −reward weakens
   them (anti-Hebbian noise cancellation).
3. **Solo teaching** — `AiPilot.step` runs the twin's error wave every
   window (`teach()` now returns its 0..1 error size) and converts the same
   delta into Hebbian credit: `0.5 * (1 - 2*error)` per window — matching
   the instructor promotes, deviating cancels. `PairController` still teaches
   through `learnFromInstructor` (no double teach).
4. **Weighted negated difference** — the error wave's hops attenuate
   multiplicatively (`staged.weight × local error`) instead of the old
   additive growth; a panel with no local error passes the wave through
   unchanged (the chain rule).

Verification: `npm run build:node`, `npm run build:web` clean; new
`test/mixed-learning.test.ts` (8 checks) green; full suite green except the
documented pre-existing brain-control-chart takeoff-cap failure (attempt cap
at 3580 ticks vs the `frames > 5000` check — unchanged from HEAD).

## Files likely involved

- `src/learning/servo-tensor.ts` (reinforce, error laws, forward pass
  recording)
- `src/learning/ai-pilot.ts` (decide-time recording, credit assignment)
- `src/learning/aircraft-controller.ts` (solo teaching wiring)
- `test/servo-tensor*.test.ts`, `test/ai-pilot*.test.ts`
