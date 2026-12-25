/**
 * GPU tensor inference surface: queued, pipelined WebGPU compute with a
 * deterministic CPU fallback.
 */
export {
  GpuTensorEngine, mlpModelFromSnapshot,
  type GpuDeltaRule, type GpuDeltaRuleBank, type GpuFairnessPolicy,
  type GpuJobOptions, type GpuMlpModel,
  type GpuTensorEngineOptions, type GpuTensorStats, type MlpSnapshotLike,
  MAX_MEMORY_GATHER,
} from "./engine.js";
export {
  sparseCsrFromCoo, sparseCsrFromDense, sparseMatVecCpu,
  sparseCsrBytes, denseBytes,
  type SparseCooEntry, type SparseCsr,
} from "./sparse.js";
export {
  GPU_WORKGROUP_SIZE, MAX_SHARED_WEIGHT_FLOATS,
  mlpWgsl, sparseWgsl, deltaRuleWgsl, memoryWgsl,
} from "./wgsl.js";
export {
  BUF, MAP_READ, STAGE_COMPUTE,
  type WgpuBindGroupEntryLike, type WgpuBindGroupLayoutEntryLike,
  type WgpuBindGroupLayoutLike, type WgpuBindGroupLike,
  type WgpuBufferLike, type WgpuCommandBufferLike,
  type WgpuCommandEncoderLike, type WgpuComputePassLike,
  type WgpuComputePipelineLike, type WgpuDeviceLike,
  type WgpuPipelineLayoutLike, type WgpuQueueLike,
  type WgpuShaderModuleLike,
} from "./types.js";
