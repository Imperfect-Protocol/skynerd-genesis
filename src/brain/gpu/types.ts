/**
 * Minimal structural WebGPU types for the brain's tensor inference
 * engine. Declared locally (like imperfect-graphics/types.ts) so the
 * Node build compiles without DOM/WebGPU globals and the web build does
 * not collide with the DOM lib.
 */

export const BUF = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

export const MAP_READ = 0x1;
export const STAGE_COMPUTE = 0x4;

export interface WgpuBufferLike {
  readonly size: number;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface WgpuQueueLike {
  writeBuffer(buffer: WgpuBufferLike, bufferOffset: number,
              data: ArrayBufferView): void;
  submit(commandBuffers: readonly WgpuCommandBufferLike[]): void;
  onSubmittedWorkDone?(): Promise<void>;
}

export interface WgpuBindGroupLayoutLike { /* opaque */ }
export interface WgpuPipelineLayoutLike { /* opaque */ }
export interface WgpuComputePipelineLike { /* opaque */ }
export interface WgpuBindGroupLike { /* opaque */ }
export interface WgpuShaderModuleLike { /* opaque */ }
export interface WgpuCommandBufferLike { /* opaque */ }

export interface WgpuBindGroupLayoutEntryLike {
  readonly binding: number;
  readonly visibility: number;
  readonly buffer?: {
    readonly type: "uniform" | "read-only-storage" | "storage";
  };
}

export interface WgpuBindGroupEntryLike {
  readonly binding: number;
  readonly resource: { readonly buffer: WgpuBufferLike };
}

export interface WgpuComputePassLike {
  setPipeline(pipeline: WgpuComputePipelineLike): void;
  setBindGroup(index: number, group: WgpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface WgpuCommandEncoderLike {
  beginComputePass(): WgpuComputePassLike;
  copyBufferToBuffer(source: WgpuBufferLike, sourceOffset: number,
                     destination: WgpuBufferLike, destinationOffset: number,
                     size: number): void;
  finish(): WgpuCommandBufferLike;
}

export interface WgpuDeviceLike {
  readonly queue: WgpuQueueLike;
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number;
    readonly maxBufferSize?: number;
    readonly minStorageBufferAlignment?: number;
  };
  readonly lost?: Promise<unknown>;
  createShaderModule(descriptor: { code: string }): WgpuShaderModuleLike;
  createBuffer(descriptor: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): WgpuBufferLike;
  createBindGroupLayout(descriptor: {
    entries: readonly WgpuBindGroupLayoutEntryLike[];
  }): WgpuBindGroupLayoutLike;
  createPipelineLayout(descriptor: {
    bindGroupLayouts: readonly WgpuBindGroupLayoutLike[];
  }): WgpuPipelineLayoutLike;
  createComputePipeline(descriptor: {
    layout: WgpuPipelineLayoutLike;
    compute: { module: WgpuShaderModuleLike; entryPoint: string };
  }): WgpuComputePipelineLike;
  createBindGroup(descriptor: {
    layout: WgpuBindGroupLayoutLike;
    entries: readonly WgpuBindGroupEntryLike[];
  }): WgpuBindGroupLike;
  createCommandEncoder(): WgpuCommandEncoderLike;
  destroy?(): void;
}
