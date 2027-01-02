# nonblocking-worker-rings

## Goal

Ensure main-thread consumption of worker data never blocks. When the render
thread catches up with a producer, consumers reuse the last available data.

## Changes

- `WaterClient` caches the last consumed water map and exposes `fresh`; when
  the ring is caught up `consume()` returns the last map without blocking.
- `FlareClient` caches the last component set and exposes `fresh`; caught-up
  reads reuse the last components.
- `LSystemsClient` retains the last generated detail buffers (`detail`) for
  reuse until a newer worker result arrives.
- Physics already retains `lastSnapshot` and leaves its output buffer intact
  when no eligible snapshot exists; verified explicitly.
- Main renderer uploads only when `fresh` is true (GPU keeps the last data
  otherwise), and no client/ring/worker uses `Atomics.wait` or `waitAsync`.
- Ring buffers have generous headroom and producers overwrite the oldest slot
  when full instead of waiting for the render thread: physics snapshots 256
  slots (~2.56 s at 100 Hz), water maps 8 slots (~160 ms at 50 Hz), flare
  component sets 16 slots (~320 ms at 50 Hz). Torn/busy slots are skipped and
  the last successfully consumed data is used for that frame.

## Verification

Targeted physics, water, flare and flora tests pass, including source checks
that all four main-thread consumers are non-blocking and retain last data.
