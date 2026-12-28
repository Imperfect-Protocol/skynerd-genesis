# fix-taxiway-wgsl-reserved-keyword

## Problem

After T22 the WebGPU world rendered black while 2D HUD, clouds and airport
lights remained visible. The terrain fragment shader used `let patch = ...`;
`patch` is a reserved WGSL keyword, so shader/pipeline validation failed and
invalidated the world render command buffer.

## Fix

Renamed `patch` to `paving` in the taxiway/apron WGSL shading functions
(CPU code unchanged). Rebuilt and re-ran the full suite.
