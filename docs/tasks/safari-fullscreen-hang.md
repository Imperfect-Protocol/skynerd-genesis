# safari-fullscreen-hang

## Goal

Stop the game hanging in Safari fullscreen after flying for a while.

## Diagnosis

Safari's WebGPU implementation can accumulate queued GPU work when frames
are submitted every rAF without waiting for completion; fullscreen raises
the per-frame GPU cost (three panes, larger framebuffers), and after a
while the device can be lost or the page/compositor stalls. On device loss
the app fell back to the CPU per-pixel terrain ray march at fullscreen
resolution, which blocks the main thread and makes even exiting fullscreen
impossible.

## Changes

- `GpuDevice` now owns a shared frame gate: `beginFrame()`, `claimFrame()`
  and `endFrame()`. `endFrame()` waits for `queue.onSubmittedWorkDone()`
  before allowing the next frame's submissions.
- `GpuWorldRenderer.renderFrame()` claims a frame and skips submission while
  the previous frame is still on the GPU, bounding queue depth to one frame
  across all three panes sharing the device.
- `drawPanel()` wraps the centre and side pane draws in the gate.
- CPU fallback `drawWorld()` caps its ray-march resolution at 400 px on the
  longest side (scaled up to the canvas), so fullscreen or lost-device
  fallback cannot freeze the page.

## Outcome

Completed 2026-12-27. Safari fullscreen GPU submissions are backpressured
and the CPU fallback can no longer block the main thread at fullscreen
resolution.
