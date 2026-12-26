// @ts-nocheck
/**
 * The full-screen pretraining page's ARCHITECTURE VIEW: rotating 3D
 * cubes laid out in layers on the same Y=0 plane in a true 3D viewport
 * drawn with WebGPU at a fixed 1 radian field of view (the
 * imperfect-graphics helpers). The camera is perspective-adjusted to
 * look at the centre of the whole graph.
 *
 * Layers (top to bottom):
 *   spec providers -> fuzzy encoders -> perception tensors + PlanExecutor
 *   -> FuzzyFeatureBuilder providers -> Temporal/Manoeuvre
 *   -> Intuition/Skills -> Executive
 */
import { BoxGeometry, Camera, GpuDevice } from "imperfect-graphics";
import {
  ARCHITECTURE_EDGES, ARCHITECTURE_NODES, type ArchitectureNodeSpec,
} from "./architecture-graph.js";
import { nodeFieldRows } from "./architecture-fields.js";
import { documentationUrlForNode } from "./documentation.js";

/** Every cube's fill (0..1): the tensor's live activity EMA. */
export type AstraBrainActivity = Readonly<Record<string, number>>;

export interface CubeSpot {
  readonly id: string;
  readonly name: string;
  readonly kind: string;
  readonly layer: number;
  readonly role: string;
  readonly rank: number;
  readonly dims: string;
  /** Shape notation: all input axes -> all output axes. */
  readonly label: string;
  readonly readings?: string;
  readonly parameters?: string;
  readonly inputs?: string;
  readonly stores?: string;
  readonly outputs?: string;
  readonly passThrough?: string;
  readonly training?: string;
  readonly description: string;
  readonly rgb: readonly [number, number, number];
  readonly fx: number;
  readonly fy: number;
}

const PALETTE: ReadonlyArray<readonly [number, number, number]> = [
  [87, 217, 163], [60, 130, 255], [255, 184, 74], [140, 226, 255],
  [122, 162, 247], [180, 140, 255], [255, 128, 197], [255, 106, 122],
  [255, 214, 102], [104, 211, 145], [255, 159, 67], [122, 200, 255],
];
const SPEC_RGB: readonly [number, number, number] = [112, 150, 175];

const MAX_PARTICLES = 5200;
/** Only tensors with trained/learned weights get sparkles. */
const ML_TENSOR_IDS = new Set([
  "InteroceptiveTensor", "IntuitionTensor", "ExecutiveTensor",
]);
/** Three Y-planes, top to bottom: constants, fuzzy/PlanExecutor spheres, tensors. */
const PLANE_Y = {
  spec: 4,
  fuzzy: 2,
  tensor: 0,
} as const;

function isBallSpot(spot: CubeSpot): boolean {
  return spot.kind === "fuzzy" || spot.kind === "plan";
}

function planeYOf(spot: CubeSpot): number {
  if (spot.kind === "spec") return PLANE_Y.spec;
  if (isBallSpot(spot)) return PLANE_Y.fuzzy;
  return PLANE_Y.tensor;
}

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

/** Build the layered architecture cube layout. */
export function unifiedCubeSpots(): readonly CubeSpot[] {
  const layerCount = Math.max(...ARCHITECTURE_NODES.map((node) => node.layer)) + 1;
  const layers: ArchitectureNodeSpec[][] = Array.from(
    { length: layerCount }, () => []);
  for (const node of ARCHITECTURE_NODES) {
    layers[node.layer]?.push(node);
  }
  const spots: CubeSpot[] = [];
  let colour = 0;
  for (let layer = 0; layer < layers.length; layer++) {
    const list = layers[layer] ?? [];
    const baseFy = layers.length === 1 ? 0.5
      : 0.07 + 0.86 * layer / (layers.length - 1);
    for (let index = 0; index < list.length; index++) {
      const node = list[index];
      const count = list.length;
      const t = count === 1 ? 0 : (index / (count - 1)) * 2 - 1;
      // Orchestra layout: ExecutiveTensor sits at the front centre like a
      // conductor, and each smaller layer forms a tighter arc around it.
      const span = count === 1 ? 0
        : Math.min(0.46, 0.10 + 0.055 * (count - 1));
      const fx = 0.5 + span * t;
      const arcBow = count === 1 ? 0 : span * 0.10 * (1 - t * t);
      const fy = Math.max(0.02, Math.min(0.98, baseFy - arcBow));
      spots.push({
        id: node.id, name: node.name, kind: node.kind, layer: node.layer,
        role: node.role, rank: node.rank, dims: node.dims,
        label: node.label,
        readings: node.readings, parameters: node.parameters,
        inputs: node.inputs, stores: node.stores, outputs: node.outputs,
        passThrough: node.passThrough, training: node.training,
        description: node.description,
        rgb: node.kind === "spec"
          ? SPEC_RGB : PALETTE[colour++ % PALETTE.length], fx, fy,
      });
    }
  }
  return spots;
}

/** Architecture graph edges (tensor synapses + component/spec wiring). */
export function synapsesForUnified(spots: readonly CubeSpot[] =
  ASTRA_CUBE_SPOTS): ReadonlyArray<readonly [number, number]> {
  const index = new Map(spots.map((spot, i) => [spot.id, i]));
  const synapses: Array<readonly [number, number]> = [];
  const seen = new Set<string>();
  for (const [fromId, toId] of ARCHITECTURE_EDGES) {
    const from = index.get(fromId);
    const to = index.get(toId);
    if (from === undefined || to === undefined || from === to) continue;
    const key = `${from}:${to}`;
    if (seen.has(key)) continue;
    seen.add(key);
    synapses.push([from, to]);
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
  /** Distance from the camera; smaller is closer to the viewer. */
  readonly depth: number;
}

interface BrainHover {
  projected: readonly ProjectedSpot[];
  readonly tooltip: HTMLDivElement;
  activeId: string | null;
  hide: () => void;
}

const brainHovers = new Map<HTMLCanvasElement, BrainHover>();

function hitTestProjected(canvas: HTMLCanvasElement,
                          clientX: number,
                          clientY: number): ProjectedSpot | null {
  const hover = brainHovers.get(canvas);
  if (hover === undefined) return null;
  const rect = canvas.getBoundingClientRect();
  const mx = clientX - rect.left;
  const my = clientY - rect.top;
  let hit: ProjectedSpot | null = null;
  let bestScore = Infinity;
  let bestDepth = Infinity;
  for (const entry of hover.projected) {
    const dx = mx - entry.x;
    const dy = my - entry.y;
    if (dx * dx + dy * dy > entry.r * entry.r) continue;
    const score = Math.hypot(dx, dy);
    if (entry.depth < bestDepth - 1e-6
        || (Math.abs(entry.depth - bestDepth) <= 1e-6 && score < bestScore)) {
      bestDepth = entry.depth;
      bestScore = score;
      hit = entry;
    }
  }
  return hit;
}

interface BrainViewState {
  yaw: number;
  pitch: number;
  zoom: number;
  panX: number;
  panY: number;
  dragging: boolean;
  mode: "pan" | "rotate" | null;
  lastX: number;
  lastY: number;
  downX: number;
  downY: number;
  downButton: number;
  moved: boolean;
  selectedIds: string[];
  panWorld: [number, number, number];
  dragRight: [number, number, number];
  dragUp: [number, number, number];
  worldPerPixel: number;
}

const brainViews = new Map<HTMLCanvasElement, BrainViewState>();

function brainViewOf(canvas: HTMLCanvasElement): BrainViewState {
  let state = brainViews.get(canvas);
  if (state === undefined) {
    state = {
      yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0,
      dragging: false, mode: null, lastX: 0, lastY: 0,
      downX: 0, downY: 0, downButton: 0, moved: false,
      selectedIds: [],
      panWorld: [0, 0, 0],
      dragRight: [1, 0, 0],
      dragUp: [0, 1, 0],
      worldPerPixel: 0.01,
    };
    brainViews.set(canvas, state);
  }
  return state;
}

function ensureBrainViewControls(canvas: HTMLCanvasElement): BrainViewState {
  const state = brainViewOf(canvas);
  if (canvas.dataset.viewControls === "1") return state;
  canvas.dataset.viewControls = "1";
  canvas.style.cursor = "grab";
  canvas.style.touchAction = "none";
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    state.zoom = Math.max(0.35, Math.min(4.0,
      state.zoom * Math.exp(-event.deltaY * 0.0015)));
  }, { passive: false });
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 && event.button !== 2) return;
    event.preventDefault();
    state.dragging = true;
    state.mode = event.ctrlKey || event.metaKey ? "rotate" : "pan";
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    state.downX = event.clientX;
    state.downY = event.clientY;
    state.downButton = event.button;
    state.moved = false;
    canvas.style.cursor = state.mode === "rotate" ? "crosshair" : "grabbing";
    try { canvas.setPointerCapture(event.pointerId); } catch {}
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!state.dragging) return;
    const dx = event.clientX - state.lastX;
    const dy = event.clientY - state.lastY;
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    if (Math.abs(event.clientX - state.downX) > 3
        || Math.abs(event.clientY - state.downY) > 3) {
      state.moved = true;
    }
    if (state.mode === "rotate") {
      state.yaw -= dx * 0.006;
      state.pitch = Math.max(-0.5, Math.min(0.65, state.pitch + dy * 0.006));
    } else {
      state.panX += dx;
      state.panY += dy;
      const scale = state.worldPerPixel;
      for (let axis = 0; axis < 3; axis++) {
        state.panWorld[axis] +=
          state.dragRight[axis] * (-dx * scale)
          + state.dragUp[axis] * (dy * scale);
      }
    }
    event.preventDefault();
  });
  const endDrag = (event: PointerEvent): void => {
    if (!state.dragging) return;
    const wasClick = !state.moved && state.mode === "pan"
      && state.downButton === 0;
    state.dragging = false;
    state.mode = null;
    canvas.style.cursor = "grab";
    try { canvas.releasePointerCapture(event.pointerId); } catch {}
    if (wasClick) {
      brainHovers.get(canvas)?.hide();
      const hit = hitTestProjected(canvas, event.clientX, event.clientY);
      if (event.shiftKey) {
        if (hit !== null) {
          const existing = state.selectedIds.indexOf(hit.spot.id);
          if (existing >= 0) {
            state.selectedIds.splice(existing, 1);
          } else {
            state.selectedIds.push(hit.spot.id);
          }
        }
      } else {
        state.selectedIds = hit === null ? [] : [hit.spot.id];
      }
      updateSelectionInfo(ASTRA_CUBE_SPOTS, state.selectedIds);
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  return state;
}

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

/** Human-readable architecture label: camelCase / dot paths -> words. */
export function humanizeLabel(text: string): string {
  return text
    .replace(/\(\)/g, "")
    .replace(/\./g, " ")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
    .replace(/_/g, " ")
    .trim()
    .split(/\s+/)
    .filter((word) => word.length > 0)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function displayLabelOf(spot: CubeSpot): string {
  return spot.kind === "tensor" ? spot.label : humanizeLabel(spot.label);
}

function updateSelectionInfo(spots: readonly CubeSpot[],
                             selectedIds: readonly string[]): void {
  const panel = document.getElementById("bootInfo");
  if (panel === null) return;
  const selectedId = selectedIds[selectedIds.length - 1];
  const spot = selectedId === undefined
    ? undefined : spots.find((candidate) => candidate.id === selectedId);
  if (spot === undefined) {
    panel.hidden = true;
    panel.innerHTML = "";
    return;
  }
  const more = selectedIds.length > 1
    ? `<div class="bi-more">+${selectedIds.length - 1} more selected</div>` : "";
  const rows = nodeFieldRows(spot).map((row) =>
    `<div class="bi-row"><span class="bi-key">${row.label}</span> ` +
    `${escapeHtml(row.value)}</div>`).join("");
  const docLink = `<div class="bi-doc"><a class="bi-doc-link" ` +
    `href="${escapeHtml(documentationUrlForNode(spot.id))}" ` +
    `target="_blank" rel="noopener noreferrer">Read documentation →</a></div>`;
  panel.innerHTML =
    `<div class="bi-kicker">${escapeHtml(spot.kind)} &middot; ${escapeHtml(spot.role)}</div>` +
    `<div class="bi-title">${escapeHtml(humanizeLabel(spot.name))}</div>` +
    `<div class="bi-desc">${escapeHtml(spot.description)}</div>` +
    `<div class="bi-meta">${escapeHtml(displayLabelOf(spot))}`
    + `${spot.kind === "tensor" ? "" : ` &middot; ${escapeHtml(spot.dims)}`}</div>` +
    rows + docLink + more;
  panel.hidden = false;
}

/** Split a long label into at most two balanced word-wrapped lines. */
function wrapIntoTwoLines(text: string, maxLength: number): string[] {
  if (text.length <= maxLength) return [text];
  const words = text.split(/\s+/).filter((word) => word.length > 0);
  if (words.length <= 1) return [text];
  let best = 1;
  let bestScore = Infinity;
  for (let split = 1; split < words.length; split++) {
    const left = words.slice(0, split).join(" ").length;
    const right = words.slice(split).join(" ").length;
    const score = Math.max(left, right);
    if (score < bestScore) {
      bestScore = score;
      best = split;
    }
  }
  return [words.slice(0, best).join(" "), words.slice(best).join(" ")];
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
  const hover: BrainHover = {
    projected: [], tooltip, activeId: null, hide: () => {},
  };
  let pendingTimer: number | null = null;
  let pendingId: string | null = null;
  let pendingHit: ProjectedSpot | null = null;
  const balloonsToggle = document.getElementById("bootBalloons") as
    HTMLInputElement | null;
  const balloonsEnabled = (): boolean =>
    balloonsToggle === null || balloonsToggle.checked;
  const cancelPending = (): void => {
    if (pendingTimer !== null) {
      window.clearTimeout(pendingTimer);
      pendingTimer = null;
    }
    pendingId = null;
    pendingHit = null;
  };
  const hide = (): void => {
    cancelPending();
    hover.activeId = null;
    tooltip.style.display = "none";
  };
  hover.hide = hide;
  if (balloonsToggle !== null) {
    balloonsToggle.addEventListener("change", () => {
      if (!balloonsToggle.checked) hide();
    });
  }
  const show = (spot: CubeSpot): void => {
    if (!balloonsEnabled()) return;
    if (hover.activeId === spot.id) return;
    hover.activeId = spot.id;
    const rows = nodeFieldRows(spot).map((row) =>
      `<div class="bt-row"><span class="bt-key">${row.label}</span><br>` +
      `${escapeHtml(row.value)}</div>`).join("");
    tooltip.innerHTML = `
      <div class="bt-title">${escapeHtml(humanizeLabel(spot.name))}</div>
      <div class="bt-meta">${escapeHtml(spot.role)} &middot; ${escapeHtml(displayLabelOf(spot))}${spot.kind === "tensor" ? "" : ` &middot; ${escapeHtml(spot.dims)}`}</div>
      ${rows}`;
    tooltip.style.display = "block";
  };
  const positionTooltip = (hit: ProjectedSpot): void => {
    const host = canvas.parentElement ?? canvas;
    const rect = canvas.getBoundingClientRect();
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
  const move = (event: PointerEvent): void => {
    if (!balloonsEnabled()) {
      hide();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    let hit: ProjectedSpot | null = null;
    let bestScore = Infinity;
    let bestDepth = Infinity;
    for (const entry of hover.projected) {
      const dx = mx - entry.x;
      const dy = my - entry.y;
      if (dx * dx + dy * dy > entry.r * entry.r) continue;
      const score = Math.hypot(dx, dy);
      if (entry.depth < bestDepth - 1e-6
          || (Math.abs(entry.depth - bestDepth) <= 1e-6 && score < bestScore)) {
        bestDepth = entry.depth;
        bestScore = score;
        hit = entry;
      }
    }
    if (hit === null) {
      hide();
      return;
    }
    if (hover.activeId === hit.spot.id) {
      positionTooltip(hit);
      return;
    }
    if (pendingId !== hit.spot.id) {
      if (hover.activeId !== null) {
        hover.activeId = null;
        tooltip.style.display = "none";
      }
      cancelPending();
      pendingId = hit.spot.id;
      pendingTimer = window.setTimeout(() => {
        pendingTimer = null;
        const pending = pendingHit;
        pendingId = null;
        pendingHit = null;
        if (pending === null || !balloonsEnabled()) return;
        show(pending.spot);
        positionTooltip(pending);
      }, 500);
    }
    pendingHit = hit;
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
  pipelineSphere: any;
  pipelineLine: any;
  pipelineParticle: any;
  uniformBuffer: any;
  uniformBindGroup: any;
  vertexBuffer: any;
  indexBuffer: any;
  indexCount: number;
  sphereVertexBuffer: any;
  sphereIndexBuffer: any;
  sphereIndexCount: number;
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

/** Unit sphere mesh (radius 0.5) for fuzzy component cubes. */
function sphereGeometry(rings: number = 12, sectors: number = 18):
  { vertices: Float32Array; indices: Uint16Array } {
  const vertices: number[] = [];
  const indices: number[] = [];
  for (let ring = 0; ring <= rings; ring++) {
    const phi = Math.PI * ring / rings;
    const y = 0.5 * Math.cos(phi);
    const radius = 0.5 * Math.sin(phi);
    for (let sector = 0; sector <= sectors; sector++) {
      const theta = Math.PI * 2 * sector / sectors;
      vertices.push(radius * Math.cos(theta), y, radius * Math.sin(theta));
    }
  }
  for (let ring = 0; ring < rings; ring++) {
    for (let sector = 0; sector < sectors; sector++) {
      const a = ring * (sectors + 1) + sector;
      const b = a + sectors + 1;
      indices.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  return {
    vertices: new Float32Array(vertices),
    indices: new Uint16Array(indices),
  };
}

/** Sphere wireframe lattice (meridians + parallels) in local space. */
function appendSphereLattice(
  lineData: number[], model: Float32Array,
  r: number, g: number, b: number, alpha: number,
): void {
  const pushPoint = (x: number, y: number, z: number): void => {
    lineData.push(
      model[0] * x + model[4] * y + model[8] * z + model[12],
      model[1] * x + model[5] * y + model[9] * z + model[13],
      model[2] * x + model[6] * y + model[10] * z + model[14],
      r, g, b, alpha,
    );
  };
  const radius = 0.5;
  const segments = 28;
  // Latitude rings.
  for (const latDeg of [-60, -30, 0, 30, 60]) {
    const lat = latDeg * Math.PI / 180;
    const ringRadius = radius * Math.cos(lat);
    const y = radius * Math.sin(lat);
    for (let index = 0; index < segments; index++) {
      const a0 = Math.PI * 2 * index / segments;
      const a1 = Math.PI * 2 * (index + 1) / segments;
      pushPoint(ringRadius * Math.cos(a0), y, ringRadius * Math.sin(a0));
      pushPoint(ringRadius * Math.cos(a1), y, ringRadius * Math.sin(a1));
    }
  }
  // Longitude meridians.
  for (let m = 0; m < 12; m++) {
    const lon = Math.PI * m / 12;
    for (let index = 0; index < segments / 2; index++) {
      const p0 = Math.PI * index / (segments / 2);
      const p1 = Math.PI * (index + 1) / (segments / 2);
      const y0 = radius * Math.cos(p0), r0 = radius * Math.sin(p0);
      const y1 = radius * Math.cos(p1), r1 = radius * Math.sin(p1);
      pushPoint(r0 * Math.cos(lon), y0, r0 * Math.sin(lon));
      pushPoint(r1 * Math.cos(lon), y1, r1 * Math.sin(lon));
    }
  }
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
  context.configure({ device: device as unknown as GPUDevice, format: format as GPUTextureFormat, alphaMode: "premultiplied" as GPUCanvasAlphaMode });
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
@vertex fn vsSphere(i: CubeIn) -> CubeOut {
  let m = mat4x4<f32>(i.model0, i.model1, i.model2, i.model3);
  var o: CubeOut;
  o.position = u.viewProj * m * vec4f(i.position, 1.0);
  o.color = i.color;
  o.normal = normalize((m * vec4f(i.position, 0.0)).xyz);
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
@fragment fn fsLine(i: LineOut) -> @location(0) vec4f { return i.color; }struct ParticleIn { @location(0) center: vec3f, @location(1) size: f32, @location(2) color: vec4f, @location(3) glyph: f32 };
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
  const sphere = sphereGeometry();
  const sphereVb = device.createBuffer({ size: sphere.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  (device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(sphereVb, 0, sphere.vertices);
  const sphereIb = device.createBuffer({ size: sphere.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  (device as unknown as { queue: { writeBuffer(b: GPUBuffer, o: number, d: ArrayBufferView): void } }).queue.writeBuffer(sphereIb, 0, sphere.indices);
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
  const pipelineSphere = device.createRenderPipeline({
    layout,
    vertex: {
      module, entryPoint: "vsSphere",
      buffers: [
        { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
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
  const instanceBuffer = device.createBuffer({ size: ASTRA_CUBE_SPOTS.length * 80, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  const lineBuffer = device.createBuffer({ size: 32768 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  const particleBuffer = device.createBuffer({ size: MAX_PARTICLES * 36, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }) as unknown as GPUBuffer;
  const labelsDiv = (() => {
    const host = canvas.parentElement;
    if (host === null) return null;
    let div = host.querySelector<HTMLDivElement>("#bootLabels");
    if (div !== null) return div;
    div = document.createElement("div");
    div.id = "bootLabels";
    div.style.position = "absolute";
    div.style.inset = "0";
    div.style.zIndex = "20";
    div.style.pointerEvents = "none";
    div.style.font = '800 12px "Inter Display", Rajdhani, sans-serif';
    const cs = getComputedStyle(host);
    if (cs.position === "static") host.style.position = "relative";
    host.appendChild(div);
    return div;
  })();
  const state: GpuState = {
    device: device as unknown as GPUDevice, format: format as GPUTextureFormat, context: context as unknown as GPUCanvasContext,
    pipelineCube, pipelineSphere, pipelineLine, pipelineParticle,
    uniformBuffer: uniformBuffer as unknown as GPUBuffer,
    uniformBindGroup: uniformBG as unknown as GPUBindGroup,
    vertexBuffer: vb as unknown as GPUBuffer, indexBuffer: ib as unknown as GPUBuffer, indexCount: cubeIndices.length,
    sphereVertexBuffer: sphereVb as unknown as GPUBuffer,
    sphereIndexBuffer: sphereIb as unknown as GPUBuffer,
    sphereIndexCount: sphere.indices.length,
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
        alphaMode: "premultiplied" as GPUCanvasAlphaMode,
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
  const layerCount = Math.max(...spots.map((spot) => spot.layer)) + 1;
  const maxColumns = Math.max(1, ...Array.from({ length: layerCount },
    (_, layer) => spots.filter((spot) => spot.layer === layer).length));
  const WORLD_W = Math.max(10, maxColumns * 2.0);
  const WORLD_D = Math.max(14, layerCount * 2.0);
  const Z_SPACING = 1.5;
  const viewScale = Math.max(1, WORLD_D / 14);
  const worldFor = (spot: CubeSpot): [number, number, number] => {
    const x = (spot.fx - 0.5) * WORLD_W;
    const z = (0.5 - spot.fy) * WORLD_D * Z_SPACING;
    return [x, planeYOf(spot), z];
  };
  const spotsWorld = spots.map((s) => worldFor(s));
  // Default camera view (from the readout): LookAt centre and spherical
  // coordinates around it.
  const center = new Float32Array([0.11, -1.60, -0.32]);
  const defaultAlpha = 84 * Math.PI / 180;
  const defaultTheta = 74 * Math.PI / 180;
  const defaultDistance = 17.85;
  const eye = new Float32Array([
    center[0] + defaultDistance * Math.cos(defaultTheta) * Math.sin(defaultAlpha),
    center[1] + defaultDistance * Math.sin(defaultTheta),
    center[2] + defaultDistance * Math.cos(defaultTheta) * Math.cos(defaultAlpha),
  ]);
  const up = new Float32Array([0, 1, 0]);
  const FOV_RAD = 1.0;
  const focal = H / (2 * Math.tan(FOV_RAD * 0.5));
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
  ensureBrainViewControls(canvas);
  const view = brainViewOf(canvas);
  const selectedIndices = new Set<number>();
  for (const selectedId of view.selectedIds) {
    const index = spots.findIndex((spot) => spot.id === selectedId);
    if (index >= 0) selectedIndices.add(index);
  }
  const connectedIndices = new Set<number>(selectedIndices);
  for (const selectedIndex of selectedIndices) {
    for (const [from, to] of synapses) {
      if (from === selectedIndex) connectedIndices.add(to);
      else if (to === selectedIndex) connectedIndices.add(from);
    }
  }
  const isIncident = (from: number, to: number): boolean =>
    selectedIndices.size === 0
    || selectedIndices.has(from) || selectedIndices.has(to);
  const isDimmed = (index: number): boolean =>
    selectedIndices.size > 0 && !connectedIndices.has(index);
  // Orbit/zoom around the panned LookAt point; pan moves that LookAt
  // point, and rotation always pivots around it.
  const baseCenter = [center[0], center[1], center[2]] as const;
  const baseOffset = [
    eye[0] - baseCenter[0],
    eye[1] - baseCenter[1],
    eye[2] - baseCenter[2],
  ] as const;
  const baseRadius = Math.hypot(baseOffset[0], baseOffset[1], baseOffset[2]);
  const baseElevation = Math.asin(baseOffset[1] / Math.max(1e-6, baseRadius));
  const baseAzimuth = Math.atan2(baseOffset[0], baseOffset[2]);
  const radius = baseRadius / Math.max(0.1, view.zoom);
  const elevation = Math.max(0.12, Math.min(1.45,
    baseElevation + view.pitch));
  const azimuth = baseAzimuth + view.yaw;
  const rotatedOffset = [
    radius * Math.cos(elevation) * Math.sin(azimuth),
    radius * Math.sin(elevation),
    radius * Math.cos(elevation) * Math.cos(azimuth),
  ] as const;
  for (let axis = 0; axis < 3; axis++) {
    center[axis] = baseCenter[axis] + view.panWorld[axis];
    eye[axis] = center[axis] + rotatedOffset[axis];
  }
  const { fwd, right, camUp } = camBasis();
  view.dragRight[0] = right[0];
  view.dragRight[1] = right[1];
  view.dragRight[2] = right[2];
  view.dragUp[0] = camUp[0];
  view.dragUp[1] = camUp[1];
  view.dragUp[2] = camUp[2];
  const cameraDistance = Math.hypot(
    center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]);
  view.worldPerPixel = cameraDistance / focal;
  const readout = document.getElementById("bootCameraReadout");
  if (readout !== null) {
    const alpha = (Math.atan2(eye[0] - center[0], eye[2] - center[2])
      * 180 / Math.PI + 360) % 360;
    const theta = Math.asin(Math.max(-1, Math.min(1,
      (eye[1] - center[1]) / Math.max(1e-6, cameraDistance))))
      * 180 / Math.PI;
    readout.textContent =
      `X=${center[0].toFixed(2)} Y=${center[1].toFixed(2)} `
      + `Z=${center[2].toFixed(2)} A=${Math.round(alpha)}\u00b0 `
      + `T=${Math.round(theta)}\u00b0 D=${cameraDistance.toFixed(2)}`;
  }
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
  const particleData = new Float32Array(MAX_PARTICLES * 9);
  let particleCount = 0;
  const cubeCount = spots.filter((spot) => !isBallSpot(spot)).length;
  const sphereCount = spots.length - cubeCount;
  const instanceData = new Float32Array(spots.length * 20);
  let cubeCursor = 0;
  let sphereCursor = cubeCount;
  for (let i = 0; i < spots.length; i++) {
    const [wx, wy, wz] = spotsWorld[i];
    const s = ASTRA_CUBE_SPOTS[i];
    const dimmed = isDimmed(i);
    const rgb = dimmed ? [105, 110, 118] : s.rgb;
    const rotAngle = s.kind === "spec" ? 0 : time * 0.55;
    const rot = rotateY(new Float32Array(16), rotAngle);
    const tr = translate(new Float32Array(16), wx, wy, wz);
    const model = multiply(new Float32Array(16), tr, rot);
    for (let j = 0; j < 12; j++) model[j] *= 0.9;
    const instanceIndex = isBallSpot(s) ? sphereCursor++ : cubeCursor++;
    const base = instanceIndex * 20;
    instanceData[base + 0] = model[0]; instanceData[base + 1] = model[1]; instanceData[base + 2] = model[2]; instanceData[base + 3] = model[3];
    instanceData[base + 4] = model[4]; instanceData[base + 5] = model[5]; instanceData[base + 6] = model[6]; instanceData[base + 7] = model[7];
    instanceData[base + 8] = model[8]; instanceData[base + 9] = model[9]; instanceData[base + 10] = model[10]; instanceData[base + 11] = model[11];
    instanceData[base + 12] = model[12]; instanceData[base + 13] = model[13]; instanceData[base + 14] = model[14]; instanceData[base + 15] = model[15];
    const fill = Math.max(0, Math.min(1, activity[s.id] ?? 0));
    instanceData[base + 16] = rgb[0] / 255; instanceData[base + 17] = rgb[1] / 255; instanceData[base + 18] = rgb[2] / 255;
    instanceData[base + 19] = dimmed ? 0.32 : 0.55 + 0.45 * fill;
    const r = rgb[0] / 255, g = rgb[1] / 255, b = rgb[2] / 255;
    const alpha = dimmed ? 0.25 : 0.35 + 0.65 * fill;
    if (isBallSpot(s)) {
      appendSphereLattice(lineData, model, r, g, b, alpha);
      continue;
    }
    // Cube wireframe: transform each 3x3-subdivided face into world
    // space, culling faces whose outward normal points away from camera.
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
  // Sparkles only over ML-backed tensors; deterministic components,
  // constants, fuzzy spheres, and dimmed nodes have none.
  for (let i = 0; i < spots.length; i++) {
    const [wx, , wz] = spotsWorld[i];
    const spot = ASTRA_CUBE_SPOTS[i];
    if (!ML_TENSOR_IDS.has(spot.id) || isDimmed(i)) continue;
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
  function pushLine(ax: number, ay: number, az: number, bx: number, by: number, bz: number,
                   color: readonly [number, number, number], alpha: number = 0.55) {
    const mx = (ax + bx) * 0.5, mz = (az + bz) * 0.5, my = Math.max(ay, by) + 1.2;
    const steps = 24;
    let px = ax, py = ay, pz = az;
    for (let step = 1; step <= steps; step++) {
      const t = step / steps, it = 1 - t;
      const x = it * it * ax + 2 * it * t * mx + t * t * bx;
      const y = it * it * ay + 2 * it * t * my + t * t * by;
      const z = it * it * az + 2 * it * t * mz + t * t * bz;
      lineData.push(px, py, pz, color[0] / 255, color[1] / 255, color[2] / 255, alpha);
      lineData.push(x, y, z, color[0] / 255, color[1] / 255, color[2] / 255, alpha);
      px = x; py = y; pz = z;
    }
  }
  const dimConnectionColor: readonly [number, number, number] = [70, 75, 82];
  for (let s = 0; s < synapses.length; s++) {
    const [from, to] = synapses[s];
    const [ax, ay, az] = spotsWorld[from];
    const [bx, by, bz] = spotsWorld[to];
    const incident = isIncident(from, to);
    pushLine(ax, ay, az, bx, by, bz,
      incident ? ASTRA_CUBE_SPOTS[from].rgb : dimConnectionColor,
      incident ? 0.55 : 0.18);
  }
  for (let s = 0; s < synapses.length; s++) {
    const [from, to] = synapses[s];
    if (!isIncident(from, to)) continue;
    const [ax, ay, az] = spotsWorld[from];
    const [bx, by, bz] = spotsWorld[to];
    const mx = (ax + bx) * 0.5, mz = (az + bz) * 0.5;
    const my = Math.max(ay, by) + 1.2;
    for (let k = 0; k < 2; k++) {
      const t = (time * 0.30 + s * 0.37 + k * 0.5) % 1.0;
      const it = 1 - t;
      const x = it * it * ax + 2 * it * t * mx + t * t * bx;
      const y = it * it * ay + 2 * it * t * my + t * t * by;
      const z = it * it * az + 2 * it * t * mz + t * t * bz;
      const t2 = Math.min(1, t + 0.04);
      const it2 = 1 - t2;
      const x2 = it2 * it2 * ax + 2 * it2 * t2 * mx + t2 * t2 * bx;
      const y2 = it2 * it2 * ay + 2 * it2 * t2 * my + t2 * t2 * by;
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
    colorAttachments: [{ view: tex.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" }],
    depthStencilAttachment: { view: state.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
  });
  pass.setBindGroup(0, state.uniformBindGroup);
  if (cubeCount > 0) {
    pass.setPipeline(state.pipelineCube);
    pass.setVertexBuffer(0, state.vertexBuffer);
    pass.setVertexBuffer(1, state.instanceBuffer);
    pass.setIndexBuffer(state.indexBuffer, "uint16");
    pass.drawIndexed(state.indexCount, cubeCount, 0, 0, 0);
  }
  if (sphereCount > 0) {
    pass.setPipeline(state.pipelineSphere);
    pass.setVertexBuffer(0, state.sphereVertexBuffer);
    pass.setVertexBuffer(1, state.instanceBuffer);
    pass.setIndexBuffer(state.sphereIndexBuffer, "uint16");
    pass.drawIndexed(state.sphereIndexCount, sphereCount, 0, 0, cubeCount);
  }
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
    const [wx, wy, wz] = spotsWorld[i];
    const tx = viewProj[0] * wx + viewProj[4] * wy
      + viewProj[8] * wz + viewProj[12];
    const ty = viewProj[1] * wx + viewProj[5] * wy
      + viewProj[9] * wz + viewProj[13];
    const tw = viewProj[3] * wx + viewProj[7] * wy
      + viewProj[11] * wz + viewProj[15];
    const ndcX = tx / tw, ndcY = ty / tw;
    const screenX = (ndcX * 0.5 + 0.5) * W;
    const screenY = (1 - (ndcY * 0.5 + 0.5)) * H;
    const distance = Math.hypot(wx - eye[0], wy - eye[1], wz - eye[2]);
    const radius = Math.max(18, focal * 0.55 / Math.max(1, distance));
    projected.push({ spot, x: screenX, y: screenY, r: radius,
      depth: distance });
    const isTensor = spot.kind === "tensor";
    const dimmed = isDimmed(i);
    const selected = selectedIndices.has(i);
    const nameColor = dimmed ? "rgba(120,128,138,0.5)"
      : selected ? "rgba(127,224,168,0.98)" : "rgba(200,235,255,0.98)";
    const shapeColor = dimmed ? "rgba(100,108,118,0.45)"
      : "rgba(110,170,200,0.95)";
    const nameLines = isTensor
      ? wrapIntoTwoLines(humanizeLabel(spot.name), 18)
      : wrapIntoTwoLines(displayLabelOf(spot), 20);
    const lineStyle = "line-height:1.05";
    const body = isTensor
      ? nameLines.map((line) =>
        `<div style="font:900 12px 'Inter Display',Rajdhani,sans-serif;color:${nameColor};${lineStyle}">${line}</div>`).join("") +
        `<div style="font:700 10px 'Inter Display',Rajdhani,sans-serif;color:${shapeColor};${lineStyle}">${spot.label}</div>`
      : nameLines.map((line) =>
        `<div style="font:800 10px 'Inter Display',Rajdhani,sans-serif;color:${nameColor};${lineStyle}">${line}</div>`).join("");
    return `<div style="position:absolute;left:${screenX}px;top:${screenY + 22}px;transform:translate(-50%,0);text-align:center;white-space:nowrap">${body}</div>`;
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
function drawSphere2D(ctx: CanvasRenderingContext2D, cx: number, cy: number,
                      s: number, rotY: number,
                      rgb: readonly [number, number, number], fill: number): void {
  const colour = (alpha: number) =>
    `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
  ctx.beginPath();
  ctx.arc(cx, cy, s, 0, Math.PI * 2);
  ctx.fillStyle = colour(0.08 + 0.22 * fill);
  ctx.fill();
  ctx.strokeStyle = colour(0.55 + 0.35 * fill);
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.lineWidth = 0.8;
  ctx.strokeStyle = colour(0.35 + 0.45 * fill);
  for (const lat of [-0.6, -0.3, 0, 0.3, 0.6]) {
    const y = cy + lat * s;
    const rx = s * Math.sqrt(Math.max(0, 1 - lat * lat));
    const ry = Math.max(1.2, s * 0.14);
    ctx.beginPath();
    ctx.ellipse(cx, y, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
  }
  for (let m = 0; m < 6; m++) {
    const angle = m * Math.PI / 6 + rotY * 0.18;
    ctx.beginPath();
    ctx.ellipse(cx, cy, Math.max(1.2, s * 0.14), s, angle, 0, Math.PI * 2);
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
  const view = ensureBrainViewControls(canvas);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.translate(W / 2 + view.panX, H / 2 + view.panY);
  ctx.rotate(view.yaw);
  ctx.scale(view.zoom, view.zoom);
  ctx.translate(-W / 2, -H / 2);
  const rotY = time * 0.55;
  const tilt = 0.42;
  const size = Math.min(26, W / 34, H / 20);
  const spots = ASTRA_CUBE_SPOTS;
  const synapses = synapsesForUnified(spots);
  const selectedIndices = new Set<number>();
  for (const selectedId of view.selectedIds) {
    const index = spots.findIndex((spot) => spot.id === selectedId);
    if (index >= 0) selectedIndices.add(index);
  }
  const connectedIndices = new Set<number>(selectedIndices);
  for (const selectedIndex of selectedIndices) {
    for (const [from, to] of synapses) {
      if (from === selectedIndex) connectedIndices.add(to);
      else if (to === selectedIndex) connectedIndices.add(from);
    }
  }
  const isIncident = (from: number, to: number): boolean =>
    selectedIndices.size === 0
    || selectedIndices.has(from) || selectedIndices.has(to);
  const isDimmed = (index: number): boolean =>
    selectedIndices.size > 0 && !connectedIndices.has(index);
  const centres = spots.map((spot) => ({ x: spot.fx * W, y: spot.fy * H, spot }));
  const cos = Math.cos(view.yaw), sin = Math.sin(view.yaw);
  const transform = (x: number, y: number): [number, number] => {
    const dx = x - W / 2, dy = y - H / 2;
    return [
      (dx * cos - dy * sin) * view.zoom + W / 2 + view.panX,
      (dx * sin + dy * cos) * view.zoom + H / 2 + view.panY,
    ];
  };
  const hover = ensureBrainHover(canvas);
  hover.projected = centres.map((centre) => {
    const [sx, sy] = transform(centre.x, centre.y);
    return { spot: centre.spot, x: sx, y: sy, r: size * view.zoom, depth: 0 };
  });
  for (let s = 0; s < synapses.length; s++) {
    const [from, to] = synapses[s];
    const a = centres[from];
    const b = centres[to];
    ctx.strokeStyle = isIncident(from, to)
      ? "rgba(40, 90, 120, 0.4)" : "rgba(70, 75, 82, 0.18)";
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  for (let i = 0; i < centres.length; i++) {
    const centre = centres[i];
    const dimmed = isDimmed(i);
    const selected = selectedIndices.has(i);
    const rgb: readonly [number, number, number] = dimmed
      ? [105, 110, 118] : centre.spot.rgb;
    const fill = Math.max(0, Math.min(1, activity[centre.spot.id] ?? 0));
    const spotRot = centre.spot.kind === "spec" ? 0 : rotY;
    if (isBallSpot(centre.spot)) {
      drawSphere2D(ctx, centre.x, centre.y, size, rotY, rgb,
        dimmed ? fill * 0.35 : fill);
    } else {
      drawCube2D(ctx, centre.x, centre.y, size, spotRot, tilt, rgb,
        dimmed ? fill * 0.35 : fill);
    }
    ctx.fillStyle = dimmed ? "rgba(120, 128, 138, 0.5)"
      : selected ? "rgba(127, 224, 168, 0.98)"
      : "rgba(200, 235, 255, 0.95)";
    ctx.font = `${W < 760 ? "8px" : centre.spot.kind === "tensor" ? "900 12px" : "800 10px"} "Inter Display", Rajdhani, sans-serif`;
    ctx.textAlign = "center";
    if (centre.spot.kind === "tensor") {
      const nameLines = wrapIntoTwoLines(humanizeLabel(centre.spot.name), 18);
      nameLines.forEach((line, index) => {
        ctx.fillText(line, centre.x, centre.y + size + 17.0 + index * 12.0);
      });
      ctx.font = `${W < 760 ? "7px" : "700 10px"} "Inter Display", Rajdhani, sans-serif`;
      ctx.fillStyle = dimmed ? "rgba(100, 108, 118, 0.45)"
        : "rgba(110, 170, 200, 0.95)";
      ctx.fillText(centre.spot.label, centre.x,
        centre.y + size + 17.0 + nameLines.length * 12.0);
    } else {
      const lines = wrapIntoTwoLines(displayLabelOf(centre.spot), 20);
      lines.forEach((line, index) => {
        ctx.fillText(line, centre.x, centre.y + size + 19.0 + index * 11.0);
      });
    }
  }
  ctx.restore();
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
