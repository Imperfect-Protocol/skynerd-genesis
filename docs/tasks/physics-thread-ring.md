# physics-thread-ring

## Goal

T35: move live physics + AI to a dedicated Physics Thread (Web Worker) at
fixed 100 Hz, with a lock-free SharedArrayBuffer ring buffer, lag window,
newest-eligible snapshot consumption, and a separate SAB control-trace ring.

## Scope

- `shared-ring.ts`: wait-free SAB snapshot ring with sequence/torn-read guard,
  overwrite/full-ring behavior, lag cutoff and newest-eligible selection.
- `physics-snapshot.ts`: fixed typed-array snapshot layout for scene aircraft,
  selected DroneView, school moment/waves summary; no objects/strings per frame.
- `shared-control-trace.ts`: separate SAB ring for the 600-frame control trace.
- `physics-worker.ts`: worker owning FlightSchoolShow/WavesShow, fixed 100 Hz
  accumulator, 100-step cap, commands from main, snapshot + control trace
  publication.
- `physics-client.ts` + main integration: render thread consumes newest
  eligible snapshot, sends input/scenario/seating commands, never calls
  physics/AI step directly.
- Tests for ring protocol, torn reads, lag cutoff, wrap/overwrite, control
  trace SAB, worker message ordering, and main-loop wiring.


## Outcome

- `shared-ring.ts`, `physics-snapshot.ts`, `shared-control-trace.ts`: wait-free
  SAB snapshot ring (128 slots, 16 ms default lag), fixed typed snapshot layout
  (including twin HUD readout), and separate 600-frame control-trace ring with
  control/AoA/tensor output samples and reset on new attempts.
- `physics-worker.ts`: owns `FlightSchoolShow`/`WavesShow`, fixed 100 Hz
  accumulator with 100-step cap, publishes snapshots/status/control trace and
  worker-side Astra monitor/state-view messages; handles scenario, seating,
  selection, restart, next, play/pause, speed, input, headlights, corrections.
- `physics-client.ts` + `main.ts`: render thread consumes newest eligible
  snapshot, forwards commands/input, never steps physics/AI, and exposes
  snapshot-backed scene/moment/wiki/HUD delta/monitor/model/trace facades.
- Tests: `test/physics-thread.test.ts` (14 checks) plus updated pacing/chart/
  readiness/medium tests; verified in embedded browser at 10/30/60/Off FPS.
