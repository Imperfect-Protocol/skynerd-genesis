# Spin recovery instructor procedure

- **Who:** Antigravity (Gemini Helium)
- **Started:** 2026-12-24
- **Status:** Done
- **Completed:** 2026-12-24
- **Summary:** Updated spin recovery instructor elements in `src/learning/school.ts`, rebuilt `build:node` / `build:web`, regenerated `weights/instructor-phase-ticks.json`, and verified both `spin_recovery_left` and `spin_recovery_right` phase traces without retraining weights.

## Goal

Update the instructor's spin recovery lessons (`spin_recovery_left`, `spin_recovery_right`, and the comprehensive flight's spin legs) in `src/learning/school.ts` to follow the requested procedure — **no weight training** in this task.

## Requested Sequence

- Throttle idle (`0%`).
- Pull yoke straight (aileron strictly `0.0` regardless of gusts; no left/right movement).
- Pitch target 15°–30° (C172 stall training: ~15°–20°+ nose-up; using `18°`).
- Near stall, max opposite yoke (max right for left spin, max left for right spin) with **no rudder** (`rudder: 0.0`).
- Wait until spin develops and aircraft rotates **180°** (`Math.abs(r.turned) >= Math.PI`).
- Apply opposite rudder until rotation stops with yoke **strictly neutral** (`aileronOverride: 0.0`, `elevatorOverride: 0.0`).
- Once rotation stops (nose diving), wait for speed to build to **70–80 mph** (C172 $V_y$ = 80 mph older / 74 KIAS newer; $V_x$ = 75 mph / 62 KIAS).
- Pull up gently to `10°` nose-up (C172 $V_y$ climb attitude: 7°–10°), climb back to 3000 ft, and level off.

## Constraints

- Do not retrain `weights/unified-tensor-network.csv`.
- Do not change `stall_recovery` (uses `PushElement`).
- Keep `build:node`, `build:web`, and `school.test` green.
- Regenerate `weights/instructor-phase-ticks.json` after editing the instructor sequence.

## Note on Official C172 POH

- **Recovery:** Matches the official C172 POH (**PARE**: Power idle, Ailerons neutral, full opposite Rudder, Elevator forward/neutral to break stall, neutralize rudder when rotation stops, smooth dive recovery).
- **Entry:** In the real C172 POH, intentional spin entry uses **rudder** into the spin with neutral ailerons. Per the user's explicit request for this simulator, `DropWingElement` and `SpinElement` use opposite **aileron** with `rudder: 0.0` instead.
