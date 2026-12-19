/**
 * The boot dialog's BRAIN VIEW: one rotating 3D wireframe cube per
 * tensor — a grid on every face — each labeled below, with the synapses
 * between them drawn live: pulses travel the connections the way
 * signals travel synapses, and each cube brightens as its tensor
 * classifies ever more confidently while the classroom trains.
 *
 * The TEN ASTRA TENSORS, one cube each, in three tiers:
 *   row 1 — the PERCEPTION tensors (they classify the Aircraft's
 *     measured panel):
 *       LocationTensor, FlightTensor, EnergyTensor, ControlsTensor,
 *       ManeuverTensor (the temporal one)
 *   row 2 — the PROPOSAL tensors: MissionTensor (left: the mission's
 *     reference proposal) and IntuitionTensor (right: the protective
 *     hazard proposal)
 *   row 3 — ACTION AND EVALUATION: ServoTensor (bounded demands),
 *     ActuatorFeedbackTensor (commanded vs measured response),
 *     ErrorTensor (reference vs outcome)
 *
 * The deterministic ActionArbiter sits between the proposals and the
 * servo (no cube of its own — it is a fixed rule, not a tensor).
 */
import { DEFAULT_PROFILE, type AircraftProfile }
  from "../brain/config/profile.js";
import { LocationTensor } from "../brain/tensors/location.js";
import { FlightTensor } from "../brain/tensors/flight.js";
import { EnergyTensor } from "../brain/tensors/energy.js";
import { ControlsTensor } from "../brain/tensors/controls.js";
import { ManeuverTensor } from "../brain/tensors/maneuver.js";
import { MissionTensor } from "../brain/tensors/mission.js";
import { IntuitionTensor } from "../brain/tensors/intuition.js";
import { ServoTensor } from "../brain/tensors/servo.js";
import { ActuatorFeedbackTensor } from "../brain/tensors/actuator-feedback.js";
import { ErrorTensor } from "../brain/tensors/error.js";

/** Every cube's fill (0..1): the tensor's live classification
 *  confidence EMA, keyed by tensor id. */
export type AstraBrainActivity = Readonly<Record<string, number>>;

const profile: AircraftProfile = DEFAULT_PROFILE;
const specs = [
  new MissionTensor(profile).spec,
  new IntuitionTensor(profile).spec,
  new LocationTensor(profile).spec,
  new FlightTensor(profile).spec,
  new EnergyTensor(profile).spec,
  new ControlsTensor(profile).spec,
  new ManeuverTensor(profile).spec,
  new ServoTensor(profile).spec,
  new ActuatorFeedbackTensor(profile).spec,
  new ErrorTensor(profile).spec,
];

/** One cube's spot: position as a fraction of the canvas, its label
 *  below it (name on one line, its output axes in braces on the next),
 *  and its colour. The cubes are VISUAL; the axis cardinalities are
 *  the truth. */
interface CubeSpot {
  readonly id: string;
  readonly name: string;
  /** The tensor's output-axis cardinalities, one line. */
  readonly dims: string;
  readonly rgb: readonly [number, number, number];
  readonly fx: number;
  readonly fy: number;
}

/** The tensor's true dimensions: its output axes' cardinalities. */
const outputDims = (index: number): string =>
  `\u2192${specs[index].outputAxes.map((axis) => axis.cardinality)
    .join("\u00d7")}`;

/**
 * THE LAYOUT — three tiers, the way the signals flow:
 *   row 1: the five PERCEPTION tensors
 *   row 2: the two PROPOSAL tensors (mission, intuition) — the
 *          deterministic arbiter between them and the servo
 *   row 3: ACTION and EVALUATION (servo demands, actuator feedback,
 *          error/outcome)
 */
export const ASTRA_CUBE_SPOTS: readonly CubeSpot[] = [
  { id: "LocationTensor", name: "LocationTensor",
    dims: outputDims(2), rgb: [87, 217, 163], fx: 0.10, fy: 0.14 },
  { id: "FlightTensor", name: "FlightTensor",
    dims: outputDims(3), rgb: [60, 130, 255], fx: 0.30, fy: 0.14 },
  { id: "EnergyTensor", name: "EnergyTensor",
    dims: outputDims(4), rgb: [255, 184, 74], fx: 0.50, fy: 0.14 },
  { id: "ControlsTensor", name: "ControlsTensor",
    dims: outputDims(5), rgb: [140, 226, 255], fx: 0.70, fy: 0.14 },
  { id: "ManeuverTensor", name: "ManeuverTensor",
    dims: outputDims(6), rgb: [122, 162, 247], fx: 0.90, fy: 0.14 },
  { id: "MissionTensor", name: "MissionTensor",
    dims: outputDims(0), rgb: [180, 140, 255], fx: 0.30, fy: 0.50 },
  { id: "IntuitionTensor", name: "IntuitionTensor",
    dims: outputDims(1), rgb: [255, 128, 197], fx: 0.70, fy: 0.50 },
  { id: "ServoTensor", name: "ServoTensor",
    dims: outputDims(7), rgb: [255, 106, 122], fx: 0.20, fy: 0.86 },
  { id: "ActuatorFeedbackTensor", name: "ActuatorFeedback",
    dims: outputDims(8), rgb: [255, 214, 102], fx: 0.50, fy: 0.86 },
  { id: "ErrorTensor", name: "ErrorTensor",
    dims: outputDims(9), rgb: [129, 231, 181], fx: 0.80, fy: 0.86 },
];

/** Cube indices for the synapse comments below. */
const [LOCATION, FLIGHT, ENERGY, CONTROLS, MANEUVER, MISSION, INTUITION,
       SERVO, FEEDBACK, ERROR] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/**
 * THE SYNAPSES (by index into ASTRA_CUBE_SPOTS), the plan's §2.1 dataflow:
 *   perception -> Intuition (it observes perception only — never the
 *   servo's requested command);
 *   location & flight -> Mission (its typed request context);
 *   both proposals -> Servo (through the deterministic arbiter);
 *   Servo -> the perception tensors (the closed loop: new observations);
 *   Servo's command -> ActuatorFeedback; feedback + proposals ->
 *   Error/Outcome evaluation.
 */
const SYNAPSES: ReadonlyArray<readonly [number, number]> = [
  [LOCATION, INTUITION], [FLIGHT, INTUITION], [ENERGY, INTUITION],
  [CONTROLS, INTUITION], [MANEUVER, INTUITION],
  [LOCATION, MISSION], [FLIGHT, MISSION],
  [MISSION, SERVO], [INTUITION, SERVO],
  [SERVO, LOCATION], [SERVO, FLIGHT], [SERVO, ENERGY],
  [SERVO, CONTROLS], [SERVO, MANEUVER],
  [SERVO, FEEDBACK],
  [FEEDBACK, ERROR], [MISSION, ERROR], [INTUITION, ERROR],
];

/** The unit cube: corners and the six faces (corner indices, in order). */
const CUBE_CORNERS: ReadonlyArray<readonly [number, number, number]> = [
  [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
];
const CUBE_FACES: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 1, 2, 3],   // back   (z = -1)
  [5, 4, 7, 6],   // front  (z = +1)
  [4, 0, 3, 7],   // left   (x = -1)
  [1, 5, 6, 2],   // right  (x = +1)
  [4, 5, 1, 0],   // bottom (y = -1)
  [3, 2, 6, 7],   // top    (y = +1)
];
const CUBE_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1,2], [2,3], [3,0], [4,5], [5,6], [6,7], [7,4],
  [0,4], [1,5], [2,6], [3,7],
];

/** Rotate (about Y, then a fixed tilt about X) and project a unit-cube
 *  point; returns screen x, screen y, and the depth (for face shading). */
function project(p: readonly [number, number, number], rotY: number,
                  tilt: number, cx: number, cy: number,
                  s: number): [number, number, number] {
  const x1 = p[0] * Math.cos(rotY) + p[2] * Math.sin(rotY);
  const z1 = -p[0] * Math.sin(rotY) + p[2] * Math.cos(rotY);
  const y2 = p[1] * Math.cos(tilt) - z1 * Math.sin(tilt);
  const z2 = p[1] * Math.sin(tilt) + z1 * Math.cos(tilt);
  return [cx + x1 * s, cy - y2 * s, z2];
}

function lerp3(a: readonly [number, number, number],
               b: readonly [number, number, number],
               t: number): [number, number, number] {
  return [a[0] + (b[0] - a[0]) * t,
          a[1] + (b[1] - a[1]) * t,
          a[2] + (b[2] - a[2]) * t];
}

/** One wireframe cube with a grid on every face, filled by the tensor's
 *  activity (0..1) and shaded by which faces the rotation shows. */
function drawCube(ctx: CanvasRenderingContext2D, cx: number, cy: number,
                   s: number, rotY: number, tilt: number,
                   rgb: readonly [number, number, number], fill: number): void {
  const colour = (alpha: number) =>
    `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
  const proj = CUBE_CORNERS.map((c) => project(c, rotY, tilt, cx, cy, s));
  // the faces: translucent fill (brighter toward the viewer) + the grid
  for (const face of CUBE_FACES) {
    const corners = face.map((i) => CUBE_CORNERS[i]);
    const points = face.map((i) => proj[i]);
    const depth = (points[0][2] + points[1][2] + points[2][2] + points[3][2]) / 4.0;
    const facing = depth < 0.0;
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < 4; i++) {
      ctx.lineTo(points[i][0], points[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = colour((facing ? 0.10 : 0.03) + 0.30 * fill * (facing ? 1.0 : 0.25));
    ctx.fill();
    // the grid: a 3x3 division each way across the face (visual only)
    const lineAlpha = (facing ? 0.34 : 0.10) + 0.25 * fill * (facing ? 1.0 : 0.3);
    ctx.strokeStyle = colour(lineAlpha);
    ctx.lineWidth = 1;
    for (let k = 1; k < 3; k++) {
      const t = k / 3.0;
      for (const [i0, i1, j0, j1] of [[0, 3, 1, 2], [0, 1, 3, 2]]) {
        const a = project(lerp3(corners[i0], corners[i1], t), rotY, tilt, cx, cy, s);
        const b = project(lerp3(corners[j0], corners[j1], t), rotY, tilt, cx, cy, s);
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      }
    }
  }
  // the 12 edges: the frame on top of the grids
  ctx.strokeStyle = colour(0.75);
  ctx.lineWidth = 1.4;
  for (const [i, j] of CUBE_EDGES) {
    ctx.beginPath();
    ctx.moveTo(proj[i][0], proj[i][1]);
    ctx.lineTo(proj[j][0], proj[j][1]);
    ctx.stroke();
  }
}

/**
 * Paint the brain view once: the synapses (with their traveling pulses),
 * the ten Astra cubes, and the labels below them. `time` is seconds —
 * the cubes rotate and the pulses travel with it; `activity` is each
 * tensor's live classification-confidence EMA (the AstraMonitor's
 * snapshot activity map).
 */
export function drawBrainView(canvas: HTMLCanvasElement, time: number,
                              activity: AstraBrainActivity): void {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (W === 0 || H === 0) {
    return;
  }
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const rotY = time * 0.55;
  const tilt = 0.42;
  const size = Math.min(30.0, W / 28.0);
  const centres = ASTRA_CUBE_SPOTS.map((spot) => ({
    x: spot.fx * W,
    y: spot.fy * H,
    spot,
  }));

  // the synapses: each connection a faint line with pulses traveling it
  for (let s = 0; s < SYNAPSES.length; s++) {
    const [from, to] = SYNAPSES[s];
    const a = centres[from];
    const b = centres[to];
    ctx.strokeStyle = "rgba(40, 90, 120, 0.4)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    // two pulses per synapse, offset so the mesh shimmers
    const rgb = a.spot.rgb;
    for (let k = 0; k < 2; k++) {
      const t = (time * 0.30 + s * 0.37 + k * 0.5) % 1.0;
      const px = a.x + (b.x - a.x) * t;
      const py = a.y + (b.y - a.y) * t;
      const pulse = 0.55 + 0.45 * Math.sin(t * Math.PI);
      ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${pulse.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  // the cubes + their labels (the name, then the output axes below it)
  const font = W < 560 ? "10px" : "12px";
  ctx.font = `${font} Rajdhani, 'SF Mono', monospace`;
  ctx.textAlign = "center";
  for (const centre of centres) {
    drawCube(ctx, centre.x, centre.y, size, rotY, tilt,
             centre.spot.rgb, Math.max(0, Math.min(1,
               activity[centre.spot.id] ?? 0)));
    ctx.fillStyle = "rgba(200, 235, 255, 0.95)";
    ctx.fillText(centre.spot.name, centre.x, centre.y + size + 18.0);
    ctx.fillStyle = "rgba(70, 115, 140, 0.9)";
    ctx.fillText(centre.spot.dims, centre.x, centre.y + size + 32.0);
  }
}
