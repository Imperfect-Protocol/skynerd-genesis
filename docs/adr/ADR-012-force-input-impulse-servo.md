# ADR-012: Force-input (impulse) servo semantics

## Status

Accepted for the new tensor/servo path.

## Context

The UX chart's AI line showed the yoke being pulled then returning to
neutral. The legacy `AiPilot`/`ServoPolicy` path outputs absolute lever
stops and springs sticks toward neutral; the new pattern policy also
predicted absolute lever values. The brain is supposed to act on
differences, so a zero difference must mean "hold", not "go to neutral".

## Decision

- Add `ImpulseServo` (`src/brain/learning/impulse-servo.ts`):
  - input: four-channel force demand $f_t \in [-1,1]^4$;
  - integration: $u_t = \mathrm{clip}(u_{t-1} + \mathrm{clip}(f_t,-1,1)
    \odot r \odot \Delta t, L, H)$;
  - zero force holds the current lever exactly;
  - `disturb(delta)` models external wind/tactile movement of the lever.
- Add `actuator` configuration to the tensor map JSON:
  `outputSemantics: "force"`, `integration: "rate_limited"`,
  `holdOnZero: true`, `maxSurfaceRateRadS`, `maxThrottleRatePerS`,
  `tactileFeedback: "delta"`.
- Keep the frozen legacy `src/learning/**` stack untouched (golden
  tests); the new force semantics applies to the redesigned tensor path.

## Consequences

- A zero force is a hold; pull/push impulses integrate and persist.
- Tactile temporal deltas immediately create a difference the brain can
  correct with an opposite/stronger force.
- Design trials show raw-demand prediction + rate-limited force servo is
  the best current design; direct linear impulse training is unstable
  because the teacher impulse is piecewise-clipped.
