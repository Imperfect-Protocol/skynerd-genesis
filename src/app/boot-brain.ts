// @ts-nocheck
/**
 * The boot dialog's BRAIN VIEW: nine rotating 3D cubes laid out
 * proportionally in a true 3D viewport drawn with WebGPU at a fixed
 * 1 radian field of view (the imperfect-graphics helpers).
 *
 * The nine unified tensors, in four rows:
 *   row 1 — inputs: InertialTensor, NavigationTensor, InteroceptiveTensor,
 *     ControlsTensor
 *   row 2 — TemporalTensor (fan-in from the inputs)
 *   row 3 — ManoeuvreTensor, IntuitionTensor, SkillsTensor
 *   row 4 — ExecutiveTensor
 */
import { BoxGeometry, Camera, GpuDevice } from "imperfect-graphics";
import {
  UNIFIED_TENSOR_SPECS, UNIFIED_TENSOR_SYNAPSES,
} from "./unified-tensor-view.js";

/** Every cube's fill (0..1): the tensor's live activity EMA. */
export type AstraBrainActivity = Readonly<Record<string, number>>;

export interface CubeSpot {
  readonly id: string;
  readonly name: string;
  readonly role: string;
  readonly rank: number;
  readonly dims: string;
  readonly inputs: string;
  readonly outputs: string;
  readonly rgb: readonly [number, number, number];
  readonly fx: number;
  readonly fy: number;
}

const PALETTE: ReadonlyArray<readonly [number, number, number]> = [
  [87, 217, 163], [60, 130, 255], [255, 184, 74], [140, 226, 255],
  [122, 162, 247], [180, 140, 255], [255, 128, 197], [255, 106, 122],
  [255, 214, 102],
];

/** 3x3 face subdivision grid coordinates for a unit cube. */
const CUBE_GRID = [-0.5, -1 / 6, 1 / 6, 0.5] as const;

interface CubeFaceWire {
  readonly normal: readonly [number, number, number];
  readonly segments: ReadonlyArray<
    readonly [number, number, number, number, number, number]
  >;
}

/** Six faces of a 3x3-subdivided unit cube, each with its outward normal. */
const CUBE_FACE_WIRES: ReadonlyArray<CubeFaceWire> = (() => {
  const makeFace = (
    normal: readonly [number, number, number],
    along: (g: number, side: number) => [
      readonly [number, number, number, number, number, number],
      readonly [number, number, number, number, number, number],
    ],
  ): CubeFaceWire => {
    const segments: Array<readonly [number, number, number, number, number, number]> = [];
    for (const g of CUBE_GRID) segments.push(...along(g, 0));
    return { normal, segments };
  };
  return [
    makeFace([1, 0, 0], (g, side) => [
      [0.5, -0.5, g, 0.5, 0.5, g],
      [0.5, g, -0.5, 0.5, g, 0.5],
    ]),
    makeFace([-1, 0, 0], (g, side) => [
      [-0.5, -0.5, g, -0.5, 0.5, g],
      [-0.5, g, -0.5, -0.5, g, 0.5],
    ]),
    makeFace([0, 1, 0], (g, side) => [
      [-0.5, 0.5, g, 0.5, 0.5, g],
      [g, 0.5, -0.5, g, 0.5, 0.5],
    ]),
    makeFace([0, -1, 0], (g, side) => [
      [-0.5, -0.5, g, 0.5, -0.5, g],
      [g, -0.5, -0.5, g, -0.5, 0.5],
    ]),
    makeFace([0, 0, 1], (g, side) => [
      [-0.5, g, 0.5, 0.5, g, 0.5],
      [g, -0.5, 0.5, g, 0.5, 0.5],
    ]),
    makeFace([0, 0, -1], (g, side) => [
      [-0.5, g, -0.5, 0.5, g, -0.5],
      [g, -0.5, -0.5, g, 0.5, -0.5],
    ]),
  ];
})();

const ROW_OF_TENSOR: Readonly<Record<string, number>> = {
  InertialTensor: 0, NavigationTensor: 0, InteroceptiveTensor: 0, ControlsTensor: 0,
  TemporalTensor: 1,
  ManoeuvreTensor: 2, IntuitionTensor: 2, SkillsTensor: 2,
  ExecutiveTensor: 3,
};
const ROW_FY = [0.10, 0.34, 0.58, 0.82] as const;
const COLUMN_FX = {
  InertialTensor: 0.10,
  NavigationTensor: 0.3667,
  InteroceptiveTensor: 0.6333,
  ControlsTensor: 0.90,
  TemporalTensor: 0.6333,       // vertically under InteroceptiveTensor
  ManoeuvreTensor: 0.10,
  IntuitionTensor: 0.3667,   // vertically under NavigationTensor
  SkillsTensor: 0.6333,
  ExecutiveTensor: 0.90,
} as const;

/** Build the unified cube layout. */
export function unifiedCubeSpots(): readonly CubeSpot[] {
  const tiers: Array<typeof UNIFIED_TENSOR_SPECS[number][]> = [[], [], [], []];
  for (const spec of UNIFIED_TENSOR_SPECS) {
    tiers[ROW_OF_TENSOR[spec.id] ?? 2].push(spec);
  }
  const spots: CubeSpot[] = [];
  let colour = 0;
  for (let row = 0; row < tiers.length; row++) {
    const list = tiers[row];
    for (let index = 0; index < list.length; index++) {
      const spec = list[index];
      const fx = COLUMN_FX[spec.id as keyof typeof COLUMN_FX]
        ?? (list.length === 1 ? 0.5 : 0.1 + 0.8 * index / (list.length - 1));
      const fy = ROW_FY[row] ?? 0.5;
      spots.push({
        id: spec.id, name: spec.id, role: spec.role, rank: spec.rank,
        dims: spec.dims, inputs: spec.inputs, outputs: spec.outputs,
        rgb: PALETTE[colour++ % PALETTE.length], fx, fy,
      });
    }
  }
  return spots;
}

/** Unified tensor-to-tensor synapses. */
export function synapsesForUnified(spots: readonly CubeSpot[] =
  ASTRA_CUBE_SPOTS): ReadonlyArray<readonly [number, number]> {
  const index = new Map(spots.map((spot, i) => [spot.id, i]));
  const synapses: Array<readonly [number, number]> = [];
  for (const [fromId, toId] of UNIFIED_TENSOR_SYNAPSES) {
    const from = index.get(fromId);
    const to = index.get(toId);
    if (from !== undefined && to !== undefined && from !== to) {
      synapses.push([from, to]);
    }
  }
  return synapses;
}

/** The unified tensor layout (kept for UI/tests). */
export const ASTRA_CUBE_SPOTS: readonly CubeSpot[] = unifiedCubeSpots();

// ---------------------------------------------------------------------------
// Hover balloon — explains each tensor's inputs and outputs
// ---------------------------------------------------------------------------

interface ProjectedSpot {
  readonly spot: CubeSpot;
  readonly x: number;
  readonly y: number;
  readonly r: number;
}

interface BrainHover {
  projected: readonly ProjectedSpot[];
  readonly tooltip: HTMLDivElement;
  activeId: string | null;
}

const brainHovers = new Map<HTMLCanvasElement, BrainHover>();

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function ensureBrainHover(canvas: HTMLCanvasElement): BrainHover {
  const cached = brainHovers.get(canvas);
  if (cached !== undefined) return cached;
  const host = canvas.parentElement ?? canvas;
  if (getComputedStyle(host).position === "static") {
    host.style.position = "relative";
  }
  const tooltip = document.createElement("div");
  tooltip.className = "brain-tooltip";
  tooltip.style.display = "none";
  host.appendChild(tooltip);
  const hover: BrainHover = { projected: [], tooltip, activeId: null };
  const hide = (): void => {
    hover.activeId = null;
    tooltip.style.display = "none";
  };
  const show = (spot: CubeSpot): void => {
    if (hover.activeId === spot.id) return;
    hover.activeId = spot.id;
    tooltip.innerHTML = `
      <div class="bt-title">${escapeHtml(spot.name)}</div>
      <div class="bt-meta">${escapeHtml(spot.role)} &middot; ${escapeHtml(spot.dims)}</div>
      <div class="bt-row"><span class="bt-key">Inputs</span><br>${escapeHtml(spot.inputs)}</div>
      <div class="bt-row"><span class="bt-key">Output</span><br>${escapeHtml(spot.outputs)}</div>`;
    tooltip.style.display = "block";
  };
  const move = (event: PointerEvent): void => {
    const rect = canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    let hit: ProjectedSpot | null = null;
    let bestScore = Infinity;
    for (const entry of hover.projected) {
      const dx = mx - entry.x;
      const dy = my - entry.y;
      const cubeHit = dx * dx + dy * dy <= entry.r * entry.r;
      const labelHit = Math.abs(dx) <= 78 && dy >= entry.r * 0.35
        && dy <= entry.r + 52;
      if (!cubeHit && !labelHit) continue;
      const score = cubeHit ? Math.hypot(dx, dy) : 1000 + Math.hypot(dx, dy);
      if (score < bestScore) {
        bestScore = score;
        hit = entry;
      }
    }
    if (hit === null) {
      hide();
      return;
    }
    show(hit.spot);
    const host = canvas.parentElement ?? canvas;
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    const pad = 8;
    const tipW = tooltip.offsetWidth || 280;
    const tipH = tooltip.offsetHeight || 130;
    let left = hit.x + hit.r + 14;
    if (left + tipW > W - pad) left = hit.x - hit.r - 14 - tipW;
    if (left < pad) left = pad;
    let top = hit.y - tipH * 0.5;
    if (top < pad) top = pad;
    if (top + tipH > H - pad) top = Math.max(pad, H - tipH - pad);
    const hostRect = host.getBoundingClientRect();
    tooltip.style.left = `${rect.left - hostRect.left + left}px`;
    tooltip.style.top = `${rect.top - hostRect.top + top}px`;
  };
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerleave", hide);
  brainHovers.set(canvas, hover);
  return hover;
}

// ---------------------------------------------------------------------------
// WebGPU helpers — 1 radian FOV perspective, no HTML layout
// ---------------------------------------------------------------------------

type GpuState = {
  device: any;
  format: any;
  context: any;
  pipelineCube: any;
  pipelineLine: any;
  pipelineParticle: any;
  uniformBuffer: any;
  uniformBindGroup: any;
  vertexBuffer: any;
  indexBuffer: any;
  indexCount: number;
  depthTexture: any;
  depthView: any;
  instanceBuffer: any;
  lineVertexBuffer: any;
  particleBuffer: any;
  particleCount: number;
  labelsDiv: HTMLDivElement | null;
};

const gpuStates = new Map<HTMLCanvasElement, GpuState>();
const gpuPending = new Set<HTMLCanvasElement>();
let sharedBrainGpuDevice: GpuDevice | null = null;

/** Share the main cockpit world's GPU device with the boot brain view
 *  (Safari allows one active WebGPU device cleanly). */
export function setBrainGpuDevice(device: GpuDevice | null): void {
  sharedBrainGpuDevice = device;
}

function perspectiveRH(out: Float32Array, fovY: number, aspect: number,
                       near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovY * 0.5);
  const nf = 1 / (near - far);
  out[0] = f / aspect; out[1] = 0; out[2] = 0; out[3] = 0;
  out[4] = 0; out[5] = f; out[6] = 0; out[7] = 0;
  out[8] = 0; out[9] = 0; out[10] = far * nf; out[11] = -1;
  out[12] = 0; out[13] = 0; out[14] = far * near * nf; out[15] = 0;
  return out;
}

function lookAt(out: Float32Array, eye: readonly number[],
                center: readonly number[], up: readonly number[]): Float32Array {
  const fx = center[0] - eye[0], fy = center[1] - eye[1], fz = center[2] - eye[2];
  let rlf = Math.hypot(fx, fy, fz); const nx = fx / rlf, ny = fy / rlf, nz = fz / rlf;
  let rx = ny * up[2] - nz * up[1], ry = nz * up[0] - nx * up[2], rz = nx * up[1] - ny * up[0];
  const rl = Math.hypot(rx, ry, rz); rx /= rl; ry /= rl; rz /= rl;
  const ux = ry * nz - rz * ny, uy = rz * nx - rx * nz, uz = rx * ny - ry * nx;
  out[0] = rx; out[1] = ux; out[2] = -nx; out[3] = 0;
  out[4] = ry; out[5] = uy; out[6] = -ny; out[7] = 0;
  out[8] = rz; out[9] = uz; out[10] = -nz; out[11] = 0;
  out[12] = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
  out[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  out[14] = nx * eye[0] + ny * eye[1] + nz * eye[2];
  out[15] = 1;
  return out;
}

function multiply(out: Float32Array, a: Float32Array, b: Float32Array): Float32Array {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += b[c * 4 + k] * a[k * 4 + r];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

function translate(out: Float32Array, x: number, y: number, z: number): Float32Array {
  out.fill(0); out[0] = 1; out[5] = 1; out[10] = 1; out[15] = 1;
  out[12] = x; out[13] = y; out[14] = z; return out;
}

function rotateY(out: Float32Array, a: number): Float32Array {
  const c = Math.cos(a), s = Math.sin(a);
  out.fill(0); out[0] = c; out[2] = -s; out[5] = 1; out[8] = s; out[10] = c; out[15] = 1; return out;
}

async function ensureBrainGpu(canvas: HTMLCanvasElement): Promise<any | null> {
  const cached = gpuStates.get(canvas);
  if (cached !== undefined) {
    // Resize depth if needed
    const w = canvas.clientWidth * (window.devicePixelRatio || 1);
    const h = canvas.clientHeight * (window.devicePixelRatio || 1);
    const tex = cached.depthTexture as unknown as GPUTexture;
    if ((tex as unknown as { width: number; height: number }).width !== w || (tex as unknown as { height: number }).height !== h) {
      try { (tex as unknown as { destroy(): void }).destroy(); } catch {}
      const depth = (cached.device as unknown as GPUDevice).createTexture({ size: [w, h], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      cached.depthTexture = depth as unknown as any;
      cached.depthView = (depth as unknown as GPUTexture).createView() as unknown as any;
    }
    return cached;
  }
  const gpuDevice = sharedBrainGpuDevice ?? await GpuDevice.create();
  if (gpuDevice === null) return null;
  const device = gpuDevice.device as unknown as GPUDevice;
  const context = canvas.getContext("webgpu") as unknown as GPUCanvasContext;
  if (context === null) return null;
  const format = gpuDevice.canvasFormat as unknown as GPUTextureFormat;
  context.configure({ device: device as unknown as GPUDevice, format: format as GPUTextureFormat, alphaMode: "opaque" as GPUCanvasAlphaMode });
  const wgsl = `
struct Uniforms { viewProj: mat4x4<f32>, viewport: vec4f };
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var glyphTex : texture_2d<f32>;
@group(0) @binding(2) var glyphSamp : sampler;
struct CubeIn { @location(0) position: vec3f, @location(1) model0: vec4f, @location(2) model1: vec4f, @location(3) model2: vec4f, @location(4) model3: vec4f, @location(5) color: vec4f, };
struct CubeOut { @builtin(position) position: vec4f, @location(0) color: vec4f, @location(1) normal: vec3f, };
@vertex fn vsCube(i: CubeIn) -> CubeOut {
  let m = mat4x4<f32>(i.model0, i.model1, i.model2, i.model3);
  var o: CubeOut;
  o.position = u.viewProj * m * vec4f(i.position, 1.0);
  o.color = i.color;
  o.normal = normalize((m * vec4f(0.0, 0.0, 1.0, 0.0)).xyz);
  return o;
}
@fragment fn fsCube(i: CubeOut) -> @location(0) vec4f {
  let l = normalize(vec3f(0.3, 0.9, 0.4));
  let nd = max(dot(i.normal, l), 0.0);
  let c = i.color.rgb * (0.45 + 0.55 * nd);
  return vec4f(c, i.color.a);
}
struct LineIn { @location(0) position: vec3f, @location(1) color: vec4f, };
struct LineOut { @builtin(position) position: vec4f, @location(0) color: vec4f, };
@vertex fn vsLine(i: LineIn) -> LineOut {
  var o: LineOut;
  o.position = u.viewProj * vec4f(i.position, 1.0);
  o.color = i.color;
  return o;
}
@fragment fn fsLine(i: LineOut) -> @location(0) vec4f { return i.color; }
struct ParticleIn { @location(0) center: vec3f, @location(1) size: f32, @location(2) color: vec4f, @location(3) glyph: f32 };
struct ParticleOut { @builtin(position) position: vec4f, @location(0) color: vec4f, @location(1) uv: vec2f, @location(2) glyph: f32 };
@vertex fn vsParticle(@builtin(vertex_index) vi: u32, i: ParticleIn) -> ParticleOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let c = corners[vi];
  var clip = u.viewProj * vec4f(i.center, 1.0);
  let px = vec2f(c.x * i.size * 2.0 / max(u.viewport.x, 1.0),
                 c.y * i.size * 2.0 / max(u.viewport.y, 1.0));
  clip = vec4f(clip.xy + px * clip.w, clip.z, clip.w);
  var o: ParticleOut;
  o.position = clip;
  o.color = i.color;
  o.uv = c;
  o.glyph = i.glyph;
  return o;
}
@fragment fn fsParticle(i: ParticleOut) -> @location(0) vec4f {
  // Matrix-style glowing digit: 4x4 glyph atlas cell 0..9.
  let col = i.glyph - floor(i.glyph / 4.0) * 4.0;
  let row = floor(i.glyph / 4.0);
  let luv = vec2f(i.uv.x * 0.5 + 0.5, 0.5 - i.uv.y * 0.5);
  let atlasUV = vec2f(col, row) * 0.25 + luv * 0.25;
  let glyph = textureSample(glyphTex, glyphSamp, atlasUV).a;
  let r = length(i.uv);
  let halo = pow(max(0.0, 1.0 - r), 2.8);
  let dust = pow(max(0.0, 1.0 - r), 1.5);
  let core = glyph * glyph;
  let v = glyph * 1.15 + core * 0.85 + halo * 0.85 + dust * 0.35;
  let tint = mix(i.color.rgb, vec3f(1.0), core * 0.22);
  return vec4f(tint * v * i.color.a, 0.0);
}
`;
  const module = device.createShaderModule({ code: wgsl });
  const uniformBuffer = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  // Glyph atlas: 4x4 cells, digits 0..9 (white alpha mask).
  const ATLAS = 128;
  const atlasCanvas = document.createElement("canvas");
  atlasCanvas.width = ATLAS; atlasCanvas.height = ATLAS;
  const actx = atlasCanvas.getContext("2d")!;
  actx.clearRect(0, 0, ATLAS, ATLAS);
  actx.fillStyle = "#ffffff";
  actx.textAlign = "center";
  actx.textBaseline = "middle";
  actx.font = "bold 26px monospace";
  for (let g = 0; g < 10; g++) {
    actx.fillText(String(g), (g % 4) * 32 + 16, Math.floor(g / 4) * 32 + 16);
  }
  const atlasImage = actx.getImageData(0, 0, ATLAS, ATLAS);
  const glyphTexture = device.createTexture({
    size: [ATLAS, ATLAS], format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: glyphTexture }, atlasImage.data,
    { bytesPerRow: ATLAS * 4, rowsPerImage: ATLAS },
    { width: ATLAS, height: ATLAS });
  const glyphSampler = device.createSampler({
    magFilter: "linear", minFilter: "linear",
    addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
  });
  const bgl = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
  ] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const uniformBG = device.createBindGroup({ layout: bgl, entries: [
    { binding: 0, resource: { buffer: uniformBuffer } },
    { binding: 1, resource: glyphTexture.createView() },
    { binding: 2, resource: glyphSampler },
  ] });
  const box = new BoxGeometry();
  const cubeVerts = box.vertexData();
  const cubeIndices = new Uint16Array(box.indicesOf() ?? []);
  const vb = device.createBuffer({ size: cubeVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  (device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(vb, 0, cubeVerts);
  const ib = device.createBuffer({ size: cubeIndices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  (device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(ib, 0, cubeIndices);
  const depthTex = device.createTexture({ size: [canvas.clientWidth * (window.devicePixelRatio || 1), canvas.clientHeight * (window.devicePixelRatio || 1)], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT }) as unknown as GPUTexture;
  const pipelineCube = device.createRenderPipeline({
    layout,
    vertex: {
      module, entryPoint: "vsCube",
      buffers: [
        { arrayStride: 32, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
        { arrayStride: 80, stepMode: "instance", attributes: [
          { shaderLocation: 1, offset: 0, format: "float32x4" }, { shaderLocation: 2, offset: 16, format: "float32x4" },
          { shaderLocation: 3, offset: 32, format: "float32x4" }, { shaderLocation: 4, offset: 48, format: "float32x4" },
          { shaderLocation: 5, offset: 64, format: "float32x4" },
        ]},
      ],
    },
    fragment: { module, entryPoint: "fsCube", targets: [{ format, blend: { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: {} } }] },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
  }) as unknown as GPURenderPipeline;
  const pipelineLine = device.createRenderPipeline({
    layout,
    vertex: { module, entryPoint: "vsLine", buffers: [{ arrayStride: 28, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x4" }] }] },
    fragment: { module, entryPoint: "fsLine", targets: [{ format, blend: { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: {} } }] },
    primitive: { topology: "line-list" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
  }) as unknown as GPURenderPipeline;
  const pipelineParticle = device.createRenderPipeline({
    layout,
    vertex: {
      module, entryPoint: "vsParticle",
      buffers: [{ arrayStride: 36, stepMode: "instance", attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32" },
        { shaderLocation: 2, offset: 16, format: "float32x4" },
        { shaderLocation: 3, offset: 32, format: "float32" },
      ] }],
    },
    fragment: {
      module, entryPoint: "fsParticle",
      targets: [{ format, blend: {
        color: { srcFactor: "one", dstFactor: "one" },
        alpha: { srcFactor: "one", dstFactor: "one" },
      } }],
    },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less" },
  }) as unknown as GPURenderPipeline;
  const instanceBuffer = device.createBuffer({ size: 9 * 80, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  const lineBuffer = device.createBuffer({ size: 4096 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  const particleBuffer = device.createBuffer({ size: 1100 * 36, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  const labelsDiv = (() => {
    const host = canvas.parentElement;
    if (host === null) return null;
    let div = host.querySelector<HTMLDivElement>("#bootLabels");
    if (div !== null) return div;
    div = document.createElement("div");
    div.id = "bootLabels";
    div.style.position = "absolute";
    div.style.inset = "0";
    div.style.pointerEvents = "none";
    div.style.font = "12px Rajdhani, 'SF Mono', monospace";
    const cs = getComputedStyle(host);
    if (cs.position === "static") host.style.position = "relative";
    host.appendChild(div);
    return div;
  })();
  const state: GpuState = {
    device: device as unknown as GPUDevice, format: format as GPUTextureFormat, context: context as unknown as GPUCanvasContext,
    pipelineCube, pipelineLine, pipelineParticle,
    uniformBuffer: uniformBuffer as unknown as GPUBuffer, uniformBindGroup: uniformBG as unknown as GPUBindGroup,
    vertexBuffer: vb as unknown as GPUBuffer, indexBuffer: ib as unknown as GPUBuffer, indexCount: cubeIndices.length,
    depthTexture: depthTex as unknown as GPUTexture, depthView: (depthTex as unknown as GPUTexture).createView() as unknown as GPUTextureView,
    instanceBuffer: instanceBuffer as unknown as GPUBuffer, lineVertexBuffer: lineBuffer as unknown as GPUBuffer,
    particleBuffer: particleBuffer as unknown as GPUBuffer, particleCount: 0, labelsDiv,
  } as unknown as GpuState;
  // augment width/height for resize handling
  (state as unknown as { canvasW: number; canvasH: number }).canvasW = canvas.clientWidth;
  (state as unknown as { canvasH: number }).canvasH = canvas.clientHeight;
  gpuStates.set(canvas, state as unknown as GpuState);
  return state as unknown as GpuState;
}

function renderBrainWebGpu(state: any, time: number, activity: AstraBrainActivity): void {
  const canvas = state.context.canvas as unknown as HTMLCanvasElement;
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  const dprNow = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dprNow) || canvas.height !== Math.round(H * dprNow)) {
    canvas.width = Math.round(W * dprNow);
    canvas.height = Math.round(H * dprNow);
    try {
      (state.context as GPUCanvasContext).configure({
        device: state.device, format: state.format,
        alphaMode: "opaque" as GPUCanvasAlphaMode,
      });
    } catch {}
  }
  if ((state as unknown as { canvasW: number }).canvasW !== W || (state as unknown as { canvasH: number }).canvasH !== H) {
    (state as unknown as { canvasW: number }).canvasW = W;
    (state as unknown as { canvasH: number }).canvasH = H;
    const dpr = window.devicePixelRatio || 1;
    if (state.depthTexture) (state.depthTexture as unknown as GPUTexture).destroy();
    const depth = (state.device as unknown as GPUDevice).createTexture({ size: [Math.round(W * dpr), Math.round(H * dpr)], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT }) as unknown as GPUTexture;
    (state as unknown as { depthTexture: GPUTexture }).depthTexture = depth as unknown as GPUTexture;
    (state as unknown as { depthView: GPUTextureView }).depthView = (depth as unknown as GPUTexture).createView() as unknown as GPUTextureView;
  }
  const spots = ASTRA_CUBE_SPOTS;
  const synapses = synapsesForUnified(spots);
  const WORLD_W = 10, WORLD_D = 14;
  const worldFor = (spot: CubeSpot): [number, number, number] => {
    const x = (spot.fx - 0.5) * WORLD_W;
    const z = (0.5 - spot.fy) * WORLD_D;
    return [x, 0, z];
  };
  const spotsWorld = spots.map((s) => worldFor(s));
  const aspect = W / Math.max(1, H);
  // Start from the cluster's own world centre, then iterate the LookAt
  // point against the actual 1-radian pinhole projection so the
  // perspective-shifted cluster lands centred in the viewport.
  const minX = Math.min(...spotsWorld.map((p) => p[0]));
  const maxX = Math.max(...spotsWorld.map((p) => p[0]));
  const minZ = Math.min(...spotsWorld.map((p) => p[2]));
  const maxZ = Math.max(...spotsWorld.map((p) => p[2]));
  const groupCentreX = (minX + maxX) * 0.5;
  const groupCentreZ = (minZ + maxZ) * 0.5;
  const center = new Float32Array([groupCentreX, 0, groupCentreZ]);
  const eye = new Float32Array([
    groupCentreX,
    center[1] + 7.2,
    center[2] + 8.5,
  ]);
  const up = new Float32Array([0, 1, 0]);
  const FOV_RAD = 1.0;
  const focal = H / (2 * Math.tan(FOV_RAD * 0.5));
  const HALF = 0.62;                 // rotated cube half-extent
  const camera = new Camera();
  const camBasis = () => {
    const fwd = new Float32Array([
      center[0] - eye[0], center[1] - eye[1], center[2] - eye[2],
    ]);
    let fl = Math.hypot(fwd[0], fwd[1], fwd[2]);
    fwd[0] /= fl; fwd[1] /= fl; fwd[2] /= fl;
    const right = new Float32Array([
      fwd[1] * up[2] - fwd[2] * up[1],
      fwd[2] * up[0] - fwd[0] * up[2],
      fwd[0] * up[1] - fwd[1] * up[0],
    ]);
    let rl = Math.hypot(right[0], right[1], right[2]);
    right[0] /= rl; right[1] /= rl; right[2] /= rl;
    const camUp = new Float32Array([
      right[1] * fwd[2] - right[2] * fwd[1],
      right[2] * fwd[0] - right[0] * fwd[2],
      right[0] * fwd[1] - right[1] * fwd[0],
    ]);
    return { fwd, right, camUp };
  };
  for (let pass = 0; pass < 4; pass++) {
    const { fwd, right, camUp } = camBasis();
    let minSX = Infinity, maxSX = -Infinity;
    let minSY = Infinity, maxSY = -Infinity;
    for (const spot of spotsWorld) {
      for (const dx of [-HALF, HALF]) {
        for (const dy of [-HALF, HALF]) {
          for (const dz of [-HALF, HALF]) {
            const vx = spot[0] + dx - eye[0];
            const vy = spot[1] + dy - eye[1];
            const vz = spot[2] + dz - eye[2];
            const depth = vx * fwd[0] + vy * fwd[1] + vz * fwd[2];
            if (depth <= 0.2) continue;
            const sx = W * 0.5
              + focal * (vx * right[0] + vy * right[1] + vz * right[2]) / depth;
            const sy = H * 0.5
              - focal * (vx * camUp[0] + vy * camUp[1] + vz * camUp[2]) / depth;
            minSX = Math.min(minSX, sx); maxSX = Math.max(maxSX, sx);
            minSY = Math.min(minSY, sy); maxSY = Math.max(maxSY, sy);
          }
        }
      }
    }
    if (!Number.isFinite(minSX)) break;
    const offX = W * 0.5 - (minSX + maxSX) * 0.5;
    const offY = H * 0.5 - (minSY + maxSY) * 0.5;
    if (Math.abs(offX) < 0.25 && Math.abs(offY) < 0.25) break;
    const depth = Math.hypot(center[0] - eye[0], center[1] - eye[1],
                             center[2] - eye[2]);
    const k = depth / focal;
    for (let i = 0; i < 3; i++) {
      center[i] += right[i] * (-offX * k) + camUp[i] * (offY * k);
    }
  }
  const { fwd, right, camUp } = camBasis();
  camera.adopt({
    px: eye[0], py: eye[1], pz: eye[2],
    fx: fwd[0], fy: fwd[1], fz: fwd[2],
    ux: camUp[0], uy: camUp[1], uz: camUp[2],
    rx: right[0], ry: right[1], rz: right[2],
    f: focal, cx: W * 0.5, cy: H * 0.5, W, H,
  }, focal);
  const viewProj = camera.viewProj as Float32Array;
  const uniforms = new Float32Array(20);
  uniforms.set(viewProj, 0);
  uniforms[16] = W; uniforms[17] = H; uniforms[18] = time; uniforms[19] = 0;
  (state.device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(state.uniformBuffer, 0, uniforms);
  const lineData: number[] = [];
  const MAX_PARTICLES = 1100;
  const particleData = new Float32Array(MAX_PARTICLES * 9);
  let particleCount = 0;
  const instanceData = new Float32Array(spots.length * 20);
  for (let i = 0; i < spots.length; i++) {
    const [wx, wy, wz] = spotsWorld[i];
    const s = ASTRA_CUBE_SPOTS[i];
    const rot = rotateY(new Float32Array(16), time * 0.55);
    const tr = translate(new Float32Array(16), wx, wy, wz);
    const model = multiply(new Float32Array(16), tr, rot);
    for (let j = 0; j < 12; j++) model[j] *= 0.9;
    const base = i * 20;
    instanceData[base + 0] = model[0]; instanceData[base + 1] = model[1]; instanceData[base + 2] = model[2]; instanceData[base + 3] = model[3];
    instanceData[base + 4] = model[4]; instanceData[base + 5] = model[5]; instanceData[base + 6] = model[6]; instanceData[base + 7] = model[7];
    instanceData[base + 8] = model[8]; instanceData[base + 9] = model[9]; instanceData[base + 10] = model[10]; instanceData[base + 11] = model[11];
    instanceData[base + 12] = model[12]; instanceData[base + 13] = model[13]; instanceData[base + 14] = model[14]; instanceData[base + 15] = model[15];
    const fill = Math.max(0, Math.min(1, activity[s.id] ?? 0));
    instanceData[base + 16] = s.rgb[0] / 255; instanceData[base + 17] = s.rgb[1] / 255; instanceData[base + 18] = s.rgb[2] / 255; instanceData[base + 19] = 0.55 + 0.45 * fill;
    // Wireframe: transform each 3x3-subdivided face into world space,
    // culling faces whose outward normal points away from the camera.
    const r = s.rgb[0] / 255, g = s.rgb[1] / 255, b = s.rgb[2] / 255;
    const alpha = 0.35 + 0.65 * fill;
    for (const face of CUBE_FACE_WIRES) {
      const n = face.normal;
      const worldNx = model[0] * n[0] + model[4] * n[1] + model[8] * n[2];
      const worldNy = model[1] * n[0] + model[5] * n[1] + model[9] * n[2];
      const worldNz = model[2] * n[0] + model[6] * n[1] + model[10] * n[2];
      const localCx = n[0] * 0.5, localCy = n[1] * 0.5, localCz = n[2] * 0.5;
      const worldCx = model[0] * localCx + model[4] * localCy + model[8] * localCz + model[12];
      const worldCy = model[1] * localCx + model[5] * localCy + model[9] * localCz + model[13];
      const worldCz = model[2] * localCx + model[6] * localCy + model[10] * localCz + model[14];
      const toEyeX = eye[0] - worldCx;
      const toEyeY = eye[1] - worldCy;
      const toEyeZ = eye[2] - worldCz;
      if (worldNx * toEyeX + worldNy * toEyeY + worldNz * toEyeZ <= 0) continue;
      for (const seg of face.segments) {
        const ax = seg[0], ay = seg[1], az = seg[2];
        const bx = seg[3], by = seg[4], bz = seg[5];
        lineData.push(
          model[0] * ax + model[4] * ay + model[8] * az + model[12],
          model[1] * ax + model[5] * ay + model[9] * az + model[13],
          model[2] * ax + model[6] * ay + model[10] * az + model[14],
          r, g, b, alpha,
          model[0] * bx + model[4] * by + model[8] * bz + model[12],
          model[1] * bx + model[5] * by + model[9] * bz + model[13],
          model[2] * bx + model[6] * by + model[10] * bz + model[14],
          r, g, b, alpha,
        );
      }
    }
  }
  (state.device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(state.instanceBuffer, 0, instanceData);
  // Glowing motes orbiting each tensor cube; brightness follows activity.
  for (let i = 0; i < spots.length; i++) {
    const [wx, , wz] = spotsWorld[i];
    const spot = ASTRA_CUBE_SPOTS[i];
    const fill = Math.max(0, Math.min(1, activity[spot.id] ?? 0));
    const cr = spot.rgb[0] / 255, cg = spot.rgb[1] / 255, cb = spot.rgb[2] / 255;
    for (let j = 0; j < 72 && particleCount < MAX_PARTICLES; j++) {
      const base = particleCount * 9;
      const h1 = ((j * 13 + i * 7) % 17) / 17;
      const h2 = ((j * 5 + i * 3) % 11) / 11;
      const life = (time * (0.34 + 0.14 * (j % 4)) + h1) % 1;
      const fade = Math.pow(Math.sin(Math.PI * life), 0.8);
      const ang = j * 2.399963 + i * 1.37 + (h2 - 0.5) * 0.6 + life * 0.55;
      const radius = 0.40 + 0.30 * life + 0.08 * h2;
      const y = (h1 - 0.5) * 0.75 + (life - 0.5) * 0.18;
      const twinkle = 0.5 + 0.5 * Math.sin(time * 3.1 + j * 1.31 + i);
      const glyph = (j * 7 + i * 3
        + Math.floor(time * (1.4 + (j % 4) * 0.35))) % 10;
      particleData[base + 0] = wx + Math.cos(ang) * radius;
      particleData[base + 1] = y;
      particleData[base + 2] = wz + Math.sin(ang) * radius;
      particleData[base + 3] = (2.4 + 1.4 * fill + 0.8 * twinkle)
        * (0.8 + 0.3 * life);
      particleData[base + 4] = cr;
      particleData[base + 5] = cg;
      particleData[base + 6] = cb;
      particleData[base + 7] = (0.55 + 0.45 * fill) * fade
        * (0.6 + 0.4 * twinkle);
      particleData[base + 8] = glyph;
      particleCount += 1;
    }
    // soft glowing dust motes hugging the cube and fading out (blank glyph)
    for (let j = 0; j < 40 && particleCount < MAX_PARTICLES; j++) {
      const base = particleCount * 9;
      const h1 = ((j * 11 + i * 5) % 19) / 19;
      const h2 = ((j * 7 + i * 2) % 13) / 13;
      const life = (time * (0.26 + 0.12 * (j % 3)) + h1) % 1;
      const fade = Math.pow(Math.sin(Math.PI * life), 0.85);
      const ang = j * 2.399963 + i * 2.11 + (h2 - 0.5) * 0.5 + life * 0.45;
      const radius = 0.38 + 0.28 * life + 0.08 * h2;
      const y = (h1 - 0.5) * 0.8 + (life - 0.5) * 0.14;
      const twinkle = 0.5 + 0.5 * Math.sin(time * 2.2 + j * 1.61 + i);
      particleData[base + 0] = wx + Math.cos(ang) * radius;
      particleData[base + 1] = y;
      particleData[base + 2] = wz + Math.sin(ang) * radius;
      particleData[base + 3] = (4.0 + 2.2 * h2 + 1.2 * fill)
        * (0.8 + 0.25 * life);
      particleData[base + 4] = cr;
      particleData[base + 5] = cg;
      particleData[base + 6] = cb;
      particleData[base + 7] = (0.10 + 0.16 * fill) * fade
        * (0.5 + 0.5 * twinkle);
      particleData[base + 8] = 15;
      particleCount += 1;
    }
  }
  function pushLine(ax: number, ay: number, az: number, bx: number, by: number, bz: number, color: readonly [number, number, number]) {
    const mx = (ax + bx) * 0.5, mz = (az + bz) * 0.5, my = Math.max(ay, by) + 1.2;
    const steps = 24;
    let px = ax, py = ay, pz = az;
    for (let step = 1; step <= steps; step++) {
      const t = step / steps, it = 1 - t;
      const x = it * it * ax + 2 * it * t * mx + t * t * bx;
      const y = it * it * ay + 2 * it * t * my + t * t * by;
      const z = it * it * az + 2 * it * t * mz + t * t * bz;
      lineData.push(px, py, pz, color[0] / 255, color[1] / 255, color[2] / 255, 0.55);
      lineData.push(x, y, z, color[0] / 255, color[1] / 255, color[2] / 255, 0.55);
      px = x; py = y; pz = z;
    }
  }
  for (let s = 0; s < synapses.length; s++) {
    const [from, to] = synapses[s];
    const [ax, , az] = spotsWorld[from];
    const [bx, , bz] = spotsWorld[to];
    pushLine(ax, 0, az, bx, 0, bz, ASTRA_CUBE_SPOTS[from].rgb);
  }
  for (let s = 0; s < synapses.length; s++) {
    const [from, to] = synapses[s];
    const [ax, , az] = spotsWorld[from];
    const [bx, , bz] = spotsWorld[to];
    const mx = (ax + bx) * 0.5, mz = (az + bz) * 0.5, my = 1.2;
    for (let k = 0; k < 2; k++) {
      const t = (time * 0.30 + s * 0.37 + k * 0.5) % 1.0;
      const it = 1 - t;
      const x = it * it * ax + 2 * it * t * mx + t * t * bx;
      const y = it * it * 0 + 2 * it * t * my + t * t * 0;
      const z = it * it * az + 2 * it * t * mz + t * t * bz;
      const t2 = Math.min(1, t + 0.04);
      const it2 = 1 - t2;
      const x2 = it2 * it2 * ax + 2 * it2 * t2 * mx + t2 * t2 * bx;
      const y2 = it2 * it2 * 0 + 2 * it2 * t2 * my + t2 * t2 * 0;
      const z2 = it2 * it2 * az + 2 * it2 * t2 * mz + t2 * t2 * bz;
      const pulse = 0.55 + 0.45 * Math.sin(t * Math.PI);
      const spot = ASTRA_CUBE_SPOTS[from];
      lineData.push(x, y, z, spot.rgb[0] / 255, spot.rgb[1] / 255, spot.rgb[2] / 255, pulse);
      lineData.push(x2, y2, z2, spot.rgb[0] / 255, spot.rgb[1] / 255, spot.rgb[2] / 255, pulse);
    }
  }
  const lineVerts = new Float32Array(lineData);
  (state.device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(state.lineVertexBuffer, 0, lineVerts);
  (state.device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(state.particleBuffer, 0, particleData.subarray(0, particleCount * 9));
  state.particleCount = particleCount;
  const encoder = (state.device as unknown as GPUDevice).createCommandEncoder();
  const tex = state.context.getCurrentTexture();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: tex.createView(), clearValue: { r: 0.02, g: 0.04, b: 0.10, a: 1 }, loadOp: "clear", storeOp: "store" }],
    depthStencilAttachment: { view: state.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
  });
  pass.setBindGroup(0, state.uniformBindGroup);
  pass.setPipeline(state.pipelineLine);
  pass.setVertexBuffer(0, state.lineVertexBuffer);
  pass.draw(lineVerts.length / 7);
  pass.setPipeline(state.pipelineParticle);
  pass.setVertexBuffer(0, state.particleBuffer);
  pass.draw(6, state.particleCount);
  pass.end();
  state.device.queue.submit([encoder.finish()]);
  const hover = ensureBrainHover(canvas);
  const projected: ProjectedSpot[] = [];
  const labels = spots.map((spot, i) => {
    const [wx, , wz] = spotsWorld[i];
    const tx = viewProj[0] * wx + viewProj[8] * wz + viewProj[12];
    const ty = viewProj[1] * wx + viewProj[9] * wz + viewProj[13];
    const tw = viewProj[3] * wx + viewProj[11] * wz + viewProj[15];
    const ndcX = tx / tw, ndcY = ty / tw;
    const screenX = (ndcX * 0.5 + 0.5) * W;
    const screenY = (1 - (ndcY * 0.5 + 0.5)) * H;
    const distance = Math.hypot(wx - eye[0], -eye[1], wz - eye[2]);
    const radius = Math.max(18, focal * 0.55 / Math.max(1, distance));
    projected.push({ spot, x: screenX, y: screenY, r: radius });
    return `<div style="position:absolute;left:${screenX}px;top:${screenY + 32}px;transform:translate(-50%,0);font:12px Rajdhani,monospace;color:rgba(200,235,255,0.95);text-align:center">${spot.name}<div style="color:rgba(70,115,140,0.9)">${spot.dims}</div></div>`;
  }).join("");
  hover.projected = projected;
  if (state.labelsDiv !== null) state.labelsDiv.innerHTML = labels;
}

// ---------------------------------------------------------------------------
// 2D fallback draw helpers (headless tests)
// ---------------------------------------------------------------------------

const CUBE_CORNERS: ReadonlyArray<readonly [number, number, number]> = [
  [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
];
const CUBE_FACES: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7], [1, 5, 6, 2], [4, 5, 1, 0], [3, 2, 6, 7],
];
const CUBE_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1,2], [2,3], [3,0], [4,5], [5,6], [6,7], [7,4],
  [0,4], [1,5], [2,6], [3,7],
];
function project2D(p: readonly [number, number, number], rotY: number,
                  tilt: number, cx: number, cy: number,
                  s: number): [number, number, number] {
  const x1 = p[0] * Math.cos(rotY) + p[2] * Math.sin(rotY);
  const z1 = -p[0] * Math.sin(rotY) + p[2] * Math.cos(rotY);
  const y2 = p[1] * Math.cos(tilt) - z1 * Math.sin(tilt);
  const z2 = p[1] * Math.sin(tilt) + z1 * Math.cos(tilt);
  return [cx + x1 * s, cy - y2 * s, z2];
}
function drawCube2D(ctx: CanvasRenderingContext2D, cx: number, cy: number,
                   s: number, rotY: number, tilt: number,
                   rgb: readonly [number, number, number], fill: number): void {
  const colour = (alpha: number) =>
    `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
  const proj = CUBE_CORNERS.map((c) => project2D(c, rotY, tilt, cx, cy, s));
  for (const face of CUBE_FACES) {
    const points = face.map((i) => proj[i]);
    const depth = (points[0][2] + points[1][2] + points[2][2] + points[3][2]) / 4.0;
    const facing = depth < 0.0;
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.closePath();
    ctx.fillStyle = colour((facing ? 0.10 : 0.03) + 0.30 * fill * (facing ? 1.0 : 0.25));
    ctx.fill();
    const lineAlpha = (facing ? 0.34 : 0.10) + 0.25 * fill * (facing ? 1.0 : 0.3);
    ctx.strokeStyle = colour(lineAlpha);
    ctx.lineWidth = 1;
    for (let k = 1; k < 3; k++) {
      const t = k / 3.0;
      // fallback minimal grid
    }
  }
  ctx.strokeStyle = colour(0.75);
  ctx.lineWidth = 1.4;
  for (const [i, j] of CUBE_EDGES) {
    ctx.beginPath();
    ctx.moveTo(proj[i][0], proj[i][1]);
    ctx.lineTo(proj[j][0], proj[j][1]);
    ctx.stroke();
  }
}
function drawBrainView2D(canvas: HTMLCanvasElement, time: number,
                          activity: AstraBrainActivity): void {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (W === 0 || H === 0) return;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const rotY = time * 0.55;
  const tilt = 0.42;
  const size = Math.min(34, W / 26, H / 14);
  const spots = ASTRA_CUBE_SPOTS;
  const synapses = synapsesForUnified(spots);
  const centres = spots.map((spot) => ({ x: spot.fx * W, y: spot.fy * H, spot }));
  const hover = ensureBrainHover(canvas);
  hover.projected = centres.map((centre) => ({
    spot: centre.spot, x: centre.x, y: centre.y, r: size,
  }));
  for (let s = 0; s < synapses.length; s++) {
    const [from, to] = synapses[s];
    const a = centres[from];
    const b = centres[to];
    ctx.strokeStyle = "rgba(40, 90, 120, 0.4)";
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  for (const centre of centres) {
    drawCube2D(ctx, centre.x, centre.y, size, rotY, tilt,
      centre.spot.rgb, Math.max(0, Math.min(1, activity[centre.spot.id] ?? 0)));
    ctx.fillStyle = "rgba(200, 235, 255, 0.95)";
    ctx.font = `${W < 560 ? "10px" : "12px"} Rajdhani, 'SF Mono', monospace`;
    ctx.textAlign = "center";
    ctx.fillText(centre.spot.name, centre.x, centre.y + size + 18.0);
    ctx.fillStyle = "rgba(70, 115, 140, 0.9)";
    ctx.fillText(centre.spot.dims, centre.x, centre.y + size + 32.0);
  }
}

/**
 * Paint the brain view: WebGPU 1 radian FOV when available, otherwise
 * the 2D fallback (for the headless harness).
 */
export function drawBrainView(canvas: HTMLCanvasElement, time: number,
                              activity: AstraBrainActivity,
                              _map?: unknown): void {
  const maybeGpu = typeof navigator !== "undefined"
    ? (navigator as unknown as { gpu?: unknown }).gpu as unknown
    : undefined;
  if (maybeGpu === undefined) {
    drawBrainView2D(canvas, time, activity);
    return;
  }
  const existing = gpuStates.get(canvas);
  if (existing === undefined) {
    if (!gpuPending.has(canvas)) {
      gpuPending.add(canvas);
      void ensureBrainGpu(canvas).then((state) => {
        gpuPending.delete(canvas);
        if (state === null) drawBrainView2D(canvas, time, activity);
      });
    }
    return;
  }
  renderBrainWebGpu(existing, time, activity);
}
