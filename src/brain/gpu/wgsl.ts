/**
 * WGSL kernels for queued GPU tensor inference.
 *
 * Tiling policy: workgroup size 64 (2 x 32-thread warps, a multiple of
 * both NVIDIA's 32 and Apple's 64 SIMD width). The MLP kernel tiles up
 * to 64 samples per workgroup and caches small weight matrices in
 * workgroup shared memory when they fit within 8 KiB.
 */
export const GPU_WORKGROUP_SIZE = 64;
export const MAX_SHARED_WEIGHT_FLOATS = 2048;

function u(value: number): string {
  return `${Math.max(0, Math.trunc(value))}u`;
}

export function mlpWgsl(inputSize: number, hiddenSize: number,
                        outputSize: number,
                        sharedWeights: boolean = true): string {
  const I = Math.max(1, Math.trunc(inputSize));
  const H = Math.max(1, Math.trunc(hiddenSize));
  const O = Math.max(1, Math.trunc(outputSize));
  const w1Count = H * I;
  const w2Count = O * H;
  const b1Count = H;
  const b2Count = O;
  const sharedDecl = sharedWeights ? `
var<workgroup> shW1: array<f32, ${w1Count}>;
var<workgroup> shB1: array<f32, ${b1Count}>;
var<workgroup> shW2: array<f32, ${w2Count}>;
var<workgroup> shB2: array<f32, ${b2Count}>;
` : "";
  const sharedLoad = sharedWeights ? `
  let lid = localId;
  for (var k: u32 = lid; k < ${u(w1Count)}; k = k + ${u(GPU_WORKGROUP_SIZE)}) {
    shW1[k] = w1[k];
  }
  for (var k: u32 = lid; k < ${u(b1Count)}; k = k + ${u(GPU_WORKGROUP_SIZE)}) {
    shB1[k] = b1[k];
  }
  for (var k: u32 = lid; k < ${u(w2Count)}; k = k + ${u(GPU_WORKGROUP_SIZE)}) {
    shW2[k] = w2[k];
  }
  for (var k: u32 = lid; k < ${u(b2Count)}; k = k + ${u(GPU_WORKGROUP_SIZE)}) {
    shB2[k] = b2[k];
  }
  workgroupBarrier();
` : "";
  const w1Read = (index: string): string =>
    sharedWeights ? `shW1[${index}]` : `w1[${index}]`;
  const b1Read = (index: string): string =>
    sharedWeights ? `shB1[${index}]` : `b1[${index}]`;
  const w2Read = (index: string): string =>
    sharedWeights ? `shW2[${index}]` : `w2[${index}]`;
  const b2Read = (index: string): string =>
    sharedWeights ? `shB2[${index}]` : `b2[${index}]`;
  return `
struct Params {
  batch: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> w1: array<f32>;
@group(0) @binding(3) var<storage, read> b1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;
@group(0) @binding(5) var<storage, read> b2: array<f32>;
@group(0) @binding(6) var<storage, read_write> outputs: array<f32>;
${sharedDecl}
@compute @workgroup_size(${GPU_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) localId: u32) {
  let s = gid.x;
${sharedLoad}
  if (s >= params.batch) { return; }
  var hidden: array<f32, ${H}>;
  for (var h: u32 = 0u; h < ${u(H)}; h = h + 1u) {
    var sum = ${b1Read("h")};
    for (var i: u32 = 0u; i < ${u(I)}; i = i + 1u) {
      sum = sum + ${w1Read(`h * ${u(I)} + i`)} * inputs[i * params.batch + s];
    }
    hidden[h] = tanh(sum);
  }
  var logits: array<f32, ${O}>;
  var maxLogit = -1.0e30;
  for (var o: u32 = 0u; o < ${u(O)}; o = o + 1u) {
    var sum = ${b2Read("o")};
    for (var h: u32 = 0u; h < ${u(H)}; h = h + 1u) {
      sum = sum + ${w2Read(`o * ${u(H)} + h`)} * hidden[h];
    }
    logits[o] = sum;
    maxLogit = max(maxLogit, sum);
  }
  var total = 0.0;
  for (var o: u32 = 0u; o < ${u(O)}; o = o + 1u) {
    logits[o] = exp(logits[o] - maxLogit);
    total = total + logits[o];
  }
  for (var o: u32 = 0u; o < ${u(O)}; o = o + 1u) {
    outputs[s * ${u(O)} + o] = logits[o] / total;
  }
}
`;
}

export function sparseWgsl(): string {
  return `
struct Params {
  rows: u32,
  cols: u32,
  nnz: u32,
  batch: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> rowPtrs: array<u32>;
@group(0) @binding(2) var<storage, read> colIndices: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(${GPU_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let s = gid.y;
  if (row >= params.rows || s >= params.batch) { return; }
  var sum = 0.0;
  let start = rowPtrs[row];
  let end = rowPtrs[row + 1u];
  for (var k: u32 = start; k < end; k = k + 1u) {
    sum = sum + values[k] * x[colIndices[k] * params.batch + s];
  }
  y[row * params.batch + s] = sum;
}
`;
}

export function memoryWgsl(gatherCap: number): string {
  const cap = Math.max(1, Math.trunc(gatherCap));
  return `
struct Params {
  batch: u32,
  gatherCap: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputs: array<f32>;

@compute @workgroup_size(${GPU_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let s = gid.x;
  if (s >= params.batch) { return; }
  var sum = 0.0;
  let base = s * params.gatherCap;
  for (var k: u32 = 0u; k < params.gatherCap; k = k + 1u) {
    sum = sum + weights[u32(indices[base + k])];
  }
  outputs[s] = sum;
}
`;
}

export function deltaRuleWgsl(): string {
  return `
struct Params {
  terms: u32,
  rules: u32,
  batch: u32,
  pad: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
@group(0) @binding(2) var<storage, read> known: array<f32>;
@group(0) @binding(3) var<storage, read> ruleTerm: array<u32>;
@group(0) @binding(4) var<storage, read> thresholds: array<f32>;
@group(0) @binding(5) var<storage, read> softness: array<f32>;
@group(0) @binding(6) var<storage, read_write> activations: array<f32>;

@compute @workgroup_size(${GPU_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = params.batch * params.rules;
  if (idx >= total) { return; }
  let s = idx / params.rules;
  let r = idx % params.rules;
  let j = ruleTerm[r];
  let inputIndex = s * params.terms + j;
  if (known[inputIndex] < 0.5) {
    activations[idx] = 0.0;
    return;
  }
  let z = (deltas[inputIndex] - thresholds[r]) / softness[r];
  activations[idx] = 1.0 / (1.0 + exp(-z));
}
`;
}
