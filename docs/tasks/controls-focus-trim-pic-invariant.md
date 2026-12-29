# Controls focus, trim preservation, and PIC/Second-Seat invariant (T23 issue 3)

- **Who:** Nexus Auto
- **Started:** 2026-12-29
- **Status:** Done
- **Completed:** 2026-12-29

## Goal

Fix the "controls feel stuck" cluster and make the PIC/Second-Seat invariant
hold in both Free Flight and Drone Attack:

1. **Keyboard focus trap** — dropdowns (PIC, Second Seat, Scenario, fullscreen
   selects) must not swallow flight keys after a change. Only true text-entry
   targets block player keys; selects blur on change; keyup/window blur clear
   held keys.
2. **Player trim lost on airborne takeover** — `PlayerPilot.reseat()` must
   recover the trim state from the current lever commands using the inverse
   trim-tab/elevator-bias mapping (`trimNormalizedFromElevatorBias`) so Free
   Flight: 1500ft with PIC Player holds the trimmed cruise elevator/throttle
   with no keys. The cockpit trim readout uses the physical trim-tab
   deflection (radians), matching the commands.
3. **Drone Attack Second Seat Player** — `WavesShow` and `MissionFlight`
   carry per-drone sticky `(PIC, Second Seat)` seating; Second Seat Player
   overlays keyboard corrections only when PIC mode is not `player` (no double
   apply), updates hand/auxiliary inputs, and selected-drone dropdown refresh
   preserves the second-seat selection. PIC alone still controls when Second
   Seat is not Player.
4. **PIC/student brain reset and legacy cleanup** — `SoloFlight` resets the
   PIC and Second-Seat student brains from base PIC controls (before any
   Second Seat Player overlay), never from overlay-contaminated commands.
   Remove active `both-*` overlay branches from `SoloFlight`/`MissionFlight`
   while keeping the legacy seating/control-mode compatibility facades.

## Verification

- `npm run build:node`, `npm run build:web`, `npm test`, `npm run docs:check`,
  `npm run build`, `npm run build:wasmer` (unsandboxed; report pre-existing
  failures honestly).
- New tests: pure keyboard focus target helper; source checks that selects
  blur and player keys are not blocked by SELECT; `PlayerPilot.reseat` trim
  preservation; Free Flight 1500ft PIC Player no-key trimmed cruise; Drone
  Attack PIC × Second Seat matrix and overlay/no-double-apply; Free Flight
  PIC × Second Seat invariant; brain reset uses base PIC controls.
