# restart-clear-rings

## Goal

Clear every SharedArrayBuffer ring on restart (and scenario/next resets):
snapshot ring, control-trace ring, and derived trail state.

## Implementation

- Added `resetRings()` in the Physics Thread worker that clears every slot
  value, zeroes slot sequence metadata, resets `SharedSnapshotRing` to
  writeSeq=0/readSeq=1 and `SharedControlTraceRing` to writeSeq=0, and resets
  the Astra monitor state.
- Called `resetRings()` on RESTART only. Scenario switching and next-maneuver
  use `resetTraceState()` for trace/trail reset without clearing the snapshot
  ring.
- Added a snapshot-ring reset regression check in `physics-thread.test.ts`.

## Verification

- Ring reset clears write/read sequence state and drops stale snapshots.
- Embedded browser: restart clears map trail and keeps plots laid out; live
  tensor values return with the fresh flight.
