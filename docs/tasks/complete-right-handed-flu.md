# Complete the right-handed FLU coordinate frame across the codebase

- **Who:** Nexus Auto (opencode)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24

## Goal

Keep **right-handed coordinate frames everywhere** (`+X` forward, `+Y` left,
`+Z` up; `X × Y = +Z`), with right-handed rates `p > 0` = roll right,
`q > 0` = pitch down, `r > 0` = yaw left, and learner-friendly controls
(positive aileron = roll right, elevator = nose up, rudder = nose right).
Every dependent sign — aerodynamic forces, camera, HUD, control laws,
instruments, tests and fixtures — must agree so that initial controls work
correctly and remain coherent in steep banks, without violent spin divergence.

## Current behaviour

`7ad8f9d` began the FLU migration by swapping the left/right surface Y
positions, `RigidBody.bank`, `drawSky`'s `sx(y)`, and quaternion/header docs,
but left several dependent signs on the old `+Y = right` convention:

- `aero.ts` vertical stabiliser applies `-lift` along `+Y` (left), so positive
  rudder pushes the tail RIGHT and yaws the nose LEFT; directional stability
  (weathercock) is divergent.
- `cockpit.ts` `cameraOf` builds its screen-right axis along `+Y` (left),
  mirroring the 3D cockpit/GPU view relative to the right-handed world and
  the corrected top-down view.
- `school.ts` heading-hold bank law, anti-spin rudder, and yaw damping assume
  `+heading` / `+rateR` = right turn; in FLU they are left turns.
- `instruments.ts` and `simulator-adapter.ts` turn-coordinator readings treat
  `+rateR` as right spin rather than left spin.
- `main.ts` drone triangle rotation and sky hit-test still use the old Y sign.
- `aero.ts`, `rigid-body.ts`, `simulator-adapter.ts`, `gusts.ts`, `school.ts`
  still name the second body axis `right` when it is `+Y` left.

## Expected result

- Pull yoke → nose up; right yoke → bank right; right rudder → turn right;
  still air and all gust seeds behave consistently.
- Vertical fin/rudder force and weathercock stability are right-handed.
- 3D cockpit/GPU view and 2D top-down view agree on left/right.
- Flight-school turn, heading-hold, and spin-recovery laws agree with the frame.
- Rebuild, regenerate frozen physics and instructor data, and verify diagnostics
  plus the project test suite.
