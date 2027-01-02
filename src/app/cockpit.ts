/**
 * The cockpit view: the selected drone's own instruments and controls.
 * Pure rendering from a DroneView snapshot — the app builds a view per
 * frame (live sim state or playback sample) and this module draws it: a
 * 3D world (a gradient sky with the sun, its glare and drifting clouds;
 * textured ground plane; runway with markings and a control tower)
 * filling the whole square under an MFD-style HUD — HDG tape on
 * top, ASI tape on the left edge, ALT tape on the right edge with the VSI
 * segment beside it — plus the controls strip (yoke, rudder pedals,
 * vertical trim, flap selector, and RPM indicator with throttle slider).
 * Over the world
 * ride two airframe references: the flight path marker (the velocity
 * vector, glued to the world transform) and the fixed miniature airplane
 * ''''\/\/'''' (the nose). Display laws mirror the Python panel
 * (see src/app/units.ts).
 *
 * THE 3D PIPELINE is the standard one: a pinhole camera bolted to the
 * airframe — it MOVES and ROTATES with the drone — while the viewport (the
 * canvas) stays FIXED; every world point, direction and object is
 * transformed INTO it by the same perspective projection. The ground is a
 * per-pixel TEXTURE, not polygons: one ray per pixel intersects the
 * z = 0 plane and samples the infinite world-fixed terrain texture, full
 * resolution, through a MANUALLY DEFINED mip pyramid (4 levels, each
 * level the same pattern at twice the cell size and brighter),
 * trilinearly + anisotropically filtered, faded to atmospheric haze. The ground itself is the Ground class
 * (src/app/ground.ts) — flat today, a height field with mountains and
 * valleys tomorrow.
 */
import { MAX_ANGLE_WRAP_STEPS } from "../core/loop-limits.js";
import {
  mphOf, vsHundredsOf, altFtOf, rpmOf, rpmBarLitCount,
} from "./units.js";
import { Ground } from "./ground.js";
import { Flora, hash01, SUN_DIR,
         type TreeSpot, type HouseSpot, type CloudSpot,
         type BoulderSpot } from "./land.js";
import type { SceneAircraft } from "./scene.js";
import { levelOf } from "../learning/instruments.js";
import {
  SURFACE_LIMITS, TRIM_TAB_DOWN_RAD, TRIM_TAB_UP_RAD,
} from "../physics/surfaces.js";
import type { AircraftSpotLight, WorldRenderer } from "imperfect-graphics";
import { CRASH_FLOOR_EYE_M, GROUND_GRADE } from "imperfect-graphics";
import {
  HAZE_REFERENCE_RANGE, RENDER_STATE, type LensFlare,
} from "./render-state.js";
import {
  AIRPORT_FLOOD_POLES, AIRPORT_LIGHTS, aircraftHeadlightLevel,
  airportLightLevel, c172HeadlightSpots, headlightIllumination,
} from "./airport-lights.js";
import {
  ExposureEma, FLARE_VERTICAL_SQUASH, FlareVisibilityEma,
  flareRayExposureGain, flareRayStrength, flareTintFor, lensFlareGeometry,
  lensFlareStrength, sampleSunVisibility,
  type FlareVec3, type LensFlareGeometry, type SmoothedSunVisibility,
} from "./lens-flare.js";
import {
  curvedSideParams, paneRay, projectDirectionToPanel, worldToEye,
  type EyeAxes, type PanelProjectionLayout,
} from "./windshield-projection.js";
import { groundRender } from "./ground-render.js";
import { structureInstancesOf } from "./solid-scene.js";
import type { FlareRenderParams } from "./flare-types.js";
import {
  occludedMaskOf, segmentBlockedByCollider, segmentTerrainOccluded,
  type SightRayBlocked, type SightVec3,
} from "./light-occlusion.js";
import {
  boxObstacle, cylinderObstacle, sphereObstacle, type ObstacleCollider,
} from "../physics/collision.js";
import {
  SKY_GROUND_COLOUR, TREE_PALETTE, samplePalette,
} from "./texture-palettes.js";

/** One aircraft's instantaneous reading, for the cockpit and controls. */
export interface DroneView {
  x: number;
  y: number;
  z: number;
  fwdX: number;
  fwdY: number;
  fwdZ: number;
  /** Aircraft body axes in world space (FLU: forward, left, up). */
  leftX: number;
  leftY: number;
  leftZ: number;
  upX: number;
  upY: number;
  upZ: number;
  velX: number;     // velocity components, m/s — drive the flight path marker
  velY: number;
  pitch: number;    // rad, positive nose up
  bank: number;     // rad, positive right wing down
  speed: number;    // m/s
  vs: number;       // m/s, vertical speed
  throttle: number; // commanded 0..1
  engineOn: boolean; // false = engine shut off (0 RPM, 0 bars)
  /** Landing/taxi headlights (visual only; toggled with H). */
  headlightsOn: boolean;
  ail: number;      // physical surface positions, rad
  elev: number;
  rud: number;
  alive: boolean;
  /** True when the airframe sank in water (blue `sunk` postmortem). */
  sunk: boolean;
  /** True when the flight ended by leaving the mission area (non-dead). */
  outOfBounds: boolean;
  /**
   * THE PILOT'S DECISIONS — the overlay on top of the machine's state:
   *  - handChoices: the student's last per-channel decision, the
   *    commanded lever LEVEL (a stop, or -1 for hold) — null while the
   *    instructor's hand eases (no decisions happen);
   *  - handFresh: a decision window just opened — the 5 Hz brain beat.
   *
   * The CONTROLS themselves (yoke, pedals, throttle, the surfaces) are
   * the machine's own state: ail / elev / rud / throttle below, read
   * through the aircraft's sealed getters — what the selected aircraft
   * is actually holding, not what a hand asked for.
   */
  handChoices: readonly number[] | null;
  handFresh: boolean;
  /** Player key directions (-1/0/+1) per channel; null unless Solo: Player. */
  playerDirections: readonly number[] | null;
  /** Elevator trim, rad, as held by the player pilot. */
  trim: number;
  /** Selected flap detent (0..3) and actual flap deflection in degrees. */
  flapSelector: number;
  flapPositionDeg: number;
  /** Independent left/right main-wheel brake pressures, 0..1. */
  brakeLeft: number;
  brakeRight: number;
}

/**
 * The panel's view of one scene aircraft: its instruments (the machine's
 * physical truth) and its controls (the hand's inputs on it), as the
 * cockpit and controls canvases draw them.
 */
export function droneViewOf(entry: SceneAircraft): DroneView {
  const machine = entry.aircraft;
  const body = machine.body;
  const [fwd, left, up] = body.bodyAxes;
  const choices = entry.hand.choices;
  return {
    x: body.position.x, y: body.position.y, z: body.position.z,
    fwdX: fwd.x, fwdY: fwd.y, fwdZ: fwd.z,
    leftX: left.x, leftY: left.y, leftZ: left.z,
    upX: up.x, upY: up.y, upZ: up.z,
    pitch: machine.pitch, bank: machine.bank,
    speed: machine.asi, vs: machine.vsi,
    velX: body.velocity.x, velY: body.velocity.y,
    // The state of controls — the machine's own, via its sealed
    // getters: the yoke, the pedals, and the throttle lever as the
    // selected aircraft actually holds them.
    throttle: machine.throttle,
    engineOn: machine.engineOn,
    headlightsOn: machine.headlightsOn,
    ail: machine.aileron, elev: machine.elevator, rud: machine.rudder,
    handChoices: choices === null
      ? null : [choices[0], choices[1], choices[2], choices[3]],
    handFresh: entry.hand.fresh,
    playerDirections: entry.hand.playerDirections ?? null,
    trim: entry.hand.trim ?? 0.0,
    flapSelector: machine.flapSelector,
    flapPositionDeg: machine.flapPositionDegrees,
    brakeLeft: machine.brakeLeft,
    brakeRight: machine.brakeRight,
    alive: !entry.dead,
    sunk: entry.sunk === true,
    outOfBounds: entry.outOfBounds === true,
  };
}

const FOV_H = (90 * Math.PI) / 180; // the windshield's horizontal field of view
/** Half the view's FOV — the curved windshield's shared-focal law
 *  (main.ts derives the panes' common focal from it). */
export const FOV_HALF = FOV_H / 2;
/** The sky's gradient: pale haze at the horizon, deep blue overhead —
 *  and the ground's far haze fades INTO the same fog colour, so earth
 *  and sky melt together far away instead of meeting at a line. */
const SKY_ZENITH: readonly [number, number, number] = [30, 46, 84];
const SKY_FOG: readonly [number, number, number] = [184, 200, 214];
const SKY_GRAD_SIN = 0.35;         // sin(elevation) where the sky is fully zenith
/** THE CRASH FLOOR: the background ends 15° UNDER the horizon — below
 *  it the world is black (the crashed view), never sky. */
const SKY_FLOOR_SIN = 0.25881904510252074;   // sin(15°)
/** The sun's screen constants — its world direction (SUN_DIR) is the
 *  land's own light, shared with the terrain's relief shading. */
const SUN_ANG = 0.035;             // the disc's angular radius, rad (~2°)
const SUN_GLOW = 9.0;              // the glow's radius, in discs
const INNER_GLARE_SCALE = 0.65;    // inner sun glow relative to the old size
const GLARE_STRENGTH = 0.42;       // the veil's peak alpha, facing the sun
const GLARE_DARKEN = 0.12;         // slight HDR exposure drop when glare is on
const GLARE_BOOST = 10 ** (20 / 20); // glare is +20 dB over scene brightness
const WORLD_SCALE = 1;               // the world renders at full resolution

function fitCanvas(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  // the size is only REASSIGNED when it changed — rewriting
  // canvas.width clears and reallocs the whole surface (a ~10M-pixel
  // HUD canvas per frame was the drag stall's biggest cost)
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

// --- the camera: bolted to the airframe ----------------------------------
// The standard 3D pipeline's whole contract: the camera MOVES with the
// drone and ROTATES with its attitude; the viewport (the canvas) stays
// FIXED, and every world point and direction is transformed INTO it by
// the same perspective projection.

/** The pinhole camera: position + orientation (unit axes) + focal length. */
export interface Camera {
  px: number; py: number; pz: number;    // position, world metres
  fx: number; fy: number; fz: number;   // forward, unit
  ux: number; uy: number; uz: number;   // up, unit
  rx: number; ry: number; rz: number;   // right, unit
  f: number;                             // focal length, px
  cx: number; cy: number;                // viewport centre, px
  W: number; H: number;                  // viewport size, px
  /** Curved side-pane projection metadata; absent for the flat front pane. */
  curvedSide?: -1 | 1;
  curvedFrontWidth?: number;
  curvedEdgeTan?: number;
  curvedSpan?: number;
  curvedElevationDen?: number;
  /** The shared eye axes (independent of a three-view pane's yaw). */
  eyeForward?: readonly [number, number, number];
  eyeRight?: readonly [number, number, number];
  eyeUp?: readonly [number, number, number];
}

/** The camera from one aircraft's reading: heading, deck pitch, bank. */
function cameraOf(s: DroneView, W: number, H: number,
                  centerY: number = H * 0.5): Camera {
  const heading = Math.atan2(s.fwdY, s.fwdX);
  const ch = Math.cos(heading);
  const sh = Math.sin(heading);
  const ct = Math.cos(s.pitch);
  const st = Math.sin(s.pitch);
  const cb = Math.cos(s.bank);
  const sb = Math.sin(s.bank);
  // Right-handed FLU: +X forward, +Y left, +Z up. Screen-right is -Y
  // (world right), so at heading 0 the levelled right axis is (0, -1, 0).
  // Positive bank = right wing down: the right axis tips below the horizon.
  const rl = { x: sh, y: -ch, z: 0.0 };
  const ul = { x: -st * ch, y: -st * sh, z: ct };
  return {
    px: s.x, py: s.y, pz: s.z,
    fx: ch * ct, fy: sh * ct, fz: st,
    rx: cb * rl.x - sb * ul.x, ry: cb * rl.y - sb * ul.y, rz: cb * rl.z - sb * ul.z,
    ux: cb * ul.x + sb * rl.x, uy: cb * ul.y + sb * rl.y, uz: cb * ul.z + sb * rl.z,
    f: (W / 2) / Math.tan(FOV_H / 2),
    cx: W / 2, cy: centerY,
    W, H,
  };
}

/** The camera of a curved side viewport: the SAME shared eye position and
 *  aircraft-attitude axes as the front pane (never a per-pane yaw), with the
 *  curved horizontal-angle projection metadata attached (vertical stays
 *  flat perspective). */
function sideCameraOf(s: DroneView, W: number, H: number,
                      side: -1 | 1, focal: number,
                      frontWidth: number,
                      centerY: number = H * 0.5): Camera {
  const cam = cameraOf(s, W, H, centerY);
  cam.f = focal;
  const params = curvedSideParams(W, focal, frontWidth);
  cam.curvedSide = side;
  cam.curvedFrontWidth = frontWidth;
  cam.curvedEdgeTan = Math.tan(params.edgeAzimuth);
  cam.curvedSpan = params.spanAzimuth;
  return cam;
}

/** The flat three-view side camera: yawed about the eye's up axis. */
function yawedCameraOf(s: DroneView, W: number, H: number,
                       deg: number, centerY: number = H * 0.5): Camera {
  const cam = cameraOf(s, W, H, centerY);
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a);
  const sn = Math.sin(a);
  return {
    ...cam,
    fx: c * cam.fx + sn * cam.rx,
    fy: c * cam.fy + sn * cam.ry,
    fz: c * cam.fz + sn * cam.rz,
    rx: c * cam.rx - sn * cam.fx,
    ry: c * cam.ry - sn * cam.fy,
    rz: c * cam.rz - sn * cam.fz,
  };
}

function cameraEyeAxes(cam: Camera): EyeAxes {
  return {
    forward: [cam.fx, cam.fy, cam.fz],
    right: [cam.rx, cam.ry, cam.rz],
    up: [cam.ux, cam.uy, cam.uz],
  };
}

function cameraPaneKind(cam: Camera): "front" | "left" | "right" {
  return cam.curvedSide === -1 ? "left"
    : cam.curvedSide === 1 ? "right" : "front";
}

function cameraPaneRay(cam: Camera, x: number, y: number):
    readonly [number, number, number] {
  const frontWidth = cam.curvedFrontWidth ?? cam.W;
  return paneRay(cameraPaneKind(cam), x, y, cam.W, cam.H, cam.f, frontWidth,
    cam.cy);
}

/** Project a world POINT into the viewport; null when behind the camera. */
function projectPoint(cam: Camera, x: number, y: number,
                      z: number): [number, number] | null {
  const dx = x - cam.px;
  const dy = y - cam.py;
  const dz = z - cam.pz;
  const depth = dx * cam.fx + dy * cam.fy + dz * cam.fz;
  if (depth <= 0.2) {
    return null;
  }
  if (cam.curvedSide === undefined) {
    const sx = cam.cx + cam.f * (dx * cam.rx + dy * cam.ry + dz * cam.rz) / depth;
    const sy = cam.cy - cam.f * (dx * cam.ux + dy * cam.uy + dz * cam.uz) / depth;
    return [sx, sy];
  }
  const eyeDir = worldToEye(cameraEyeAxes(cam), [dx, dy, dz]);
  const [xf, yr, zu] = eyeDir;
  if (xf <= 0.05) {
    return null;
  }
  const side = cam.curvedSide;
  const edgeTan = cam.curvedEdgeTan ?? 0.0;
  const span = cam.curvedSpan ?? 1.0;
  const az = Math.atan2(yr, xf);
  const edgeAz = Math.atan(edgeTan);
  const t = side > 0
    ? (az - edgeAz) / span
    : (az + edgeAz + span) / span;
  return [t * cam.W, cam.cy - cam.f * (zu / xf)];
}

/** Project a world DIRECTION — a point at infinity: the horizon line, the
 *  pitch ladder's elevations, the flight path marker's velocity vector. */
function projectDir(cam: Camera, dx: number, dy: number,
                    dz: number): [number, number] | null {
  const depth = dx * cam.fx + dy * cam.fy + dz * cam.fz;
  if (depth <= 0.2) {
    return null;
  }
  if (cam.curvedSide === undefined) {
    const sx = cam.cx + cam.f * (dx * cam.rx + dy * cam.ry + dz * cam.rz) / depth;
    const sy = cam.cy - cam.f * (dx * cam.ux + dy * cam.uy + dz * cam.uz) / depth;
    return [sx, sy];
  }
  const eyeDir = worldToEye(cameraEyeAxes(cam), [dx, dy, dz]);
  const [xf, yr, zu] = eyeDir;
  if (xf <= 0.05) {
    return null;
  }
  const side = cam.curvedSide;
  const edgeTan = cam.curvedEdgeTan ?? 0.0;
  const span = cam.curvedSpan ?? 1.0;
  const az = Math.atan2(yr, xf);
  const edgeAz = Math.atan(edgeTan);
  const t = side > 0
    ? (az - edgeAz) / span
    : (az + edgeAz + span) / span;
  return [t * cam.W, cam.cy - cam.f * (zu / xf)];
}

// --- the world: sky + the ground's textured squares, per pixel ------------

/** The one ground the cockpit renders (flat today; a height field later). */
const ground = new Ground();

/** The world render buffer, reused frame to frame (full resolution). */
let worldBuf: {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  img: ImageData;
  w: number;
  h: number;
  hitU: Float32Array;    // per-pixel ground hits, u (world x)
  hitV: Float32Array;    // per-pixel ground hits, v (world y)
  hitZ: Float32Array;    // per-pixel ground hits, z (world height)
  hitT: Float32Array;    // per-pixel ground distances; -1 = sky
} | null = null;

function worldBuffer(w: number, h: number): {
  canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D;
  img: ImageData; w: number; h: number;
  hitU: Float32Array; hitV: Float32Array; hitZ: Float32Array;
  hitT: Float32Array;
} {
  if (worldBuf !== null && worldBuf.w === w && worldBuf.h === h) {
    return worldBuf;
  }
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const bufCtx = canvas.getContext("2d");
  if (bufCtx === null) {
    throw new Error("cockpit world buffer: no 2d context");
  }
  worldBuf = {
    canvas, ctx: bufCtx, img: bufCtx.createImageData(w, h), w, h,
    hitU: new Float32Array(w * h),
    hitV: new Float32Array(w * h),
    hitZ: new Float32Array(w * h),
    hitT: new Float32Array(w * h),
  };
  return worldBuf;
}

/**
 * Render the world — sky above, the ground's textured squares below —
 * through the camera, one ray per pixel, in two passes: the ground HITS
 * first, then the filtered texture — each pixel samples the Ground with
 * its footprint (the neighbour-stepped parallelogram), so the texture is
 * filtered and anisotropically tapped: exact by
 * construction, no polygon shearing anywhere, at any attitude — the
 * spin's nose-down view included. Cells render only within the ground's
 * K distance; beyond, haze fades the far earth into the sky.
 */
function drawWorld(ctx: CanvasRenderingContext2D, cam: Camera,
                   lights: readonly AircraftSpotLight[] = []): void {
  // CPU fallback is capped at 400 px on its longest side so a fullscreen
  // Safari window (or a lost GPU device) can never freeze the main thread
  // in the per-pixel ray march; the result is scaled to the canvas.
  const step = Math.max(WORLD_SCALE,
    Math.ceil(Math.max(cam.W, cam.H) / 400));
  const w = Math.max(2, Math.ceil(cam.W / step));
  const h = Math.max(2, Math.ceil(cam.H / step));
  const buf = worldBuffer(w, h);
  const data = buf.img.data;
  const range = Math.max(0.05, groundRender.renderRange);
  const K = ground.drawDistance;
  // Haze matches the GPU law: at range 2.4 it is the original distance;
  // below/above it scales proportionally.
  const hazeScale = range / HAZE_REFERENCE_RANGE;
  const hazeFrom = K * 0.45 * hazeScale;
  const hazeSpan = K * 0.5 * hazeScale;
  const nowSeconds = (globalThis.performance?.now?.() ?? Date.now())
    / 1000.0;
  const { hitU, hitV, hitZ, hitT } = buf;
  // the mood's colours (the GPU uniform's twin): the classic look IS
  // the noon row, so the default renders exactly as before
  const mood = RENDER_STATE.mood;
  const zenith = mood.zenith;
  const fog = mood.fog;
  // THE PILOT'S IRIS: the whole composed world dims by the exposure
  // (the GPU uniform's extras.y twin), and glare adds its HDR darkening.
  const glare = glareAmount(cam, groundRender.glare);
  const ex = dynamicExposureFactor(cam, groundRender.glare)
    * RENDER_STATE.brightness;
  // THE HOUR'S GRADE: the ground wears the mood's colour — a mean-1
  // filter (tint without darkening), noon-neutral (the GPU frame
  // uniform's ground row twin). Applied before the haze: the near
  // ground wears the hour, the far dissolves into the mood's fog
  const grade = mood.grade;
  const gradeMean = (grade[0] + grade[1] + grade[2]) / 3.0;
  const gradeR = 1.0 + (grade[0] / gradeMean - 1.0) * GROUND_GRADE;
  const gradeG = 1.0 + (grade[1] / gradeMean - 1.0) * GROUND_GRADE;
  const gradeB = 1.0 + (grade[2] / gradeMean - 1.0) * GROUND_GRADE;

  // PASS 1 — the ground hits: one ray per pixel, stored so pass 2 can
  // difference neighbours into footprints (the texture filter's input).
  for (let py = 0; py < h; py++) {
    const sy = (py + 0.5) * step;
    const b = (cam.cy - sy) / cam.f;        // the ray's up-axis component
    const row = py * w;
    for (let px = 0; px < w; px++) {
      const sx = (px + 0.5) * step;
      const a = (sx - cam.cx) / cam.f;      // the ray's right-axis component
      const invL = 1.0 / Math.sqrt(1.0 + a * a + b * b);
      const dx = (cam.fx + a * cam.rx + b * cam.ux) * invL;
      const dy = (cam.fy + a * cam.ry + b * cam.uy) * invL;
      const dz = (cam.fz + a * cam.rz + b * cam.uz) * invL;
      const t = ground.intersectRay(cam.px, cam.py, cam.pz, dx, dy, dz,
        nowSeconds);
      const i = row + px;
      if (t !== null && t <= K) {
        hitU[i] = cam.px + dx * t;
        hitV[i] = cam.py + dy * t;
        hitZ[i] = cam.pz + dz * t;
        hitT[i] = t;
      } else {
        hitT[i] = -1.0;                      // sky
      }
    }
  }

  // PASS 2 — the filtered texture: each pixel's ground footprint is the
  // parallelogram spanned by its right and down neighbour steps, and the
  // Ground sample filters and aniso-taps the terrain texture over it.
  for (let py = 0; py < h; py++) {
    const row = py * w;
    const b = (cam.cy - (py + 0.5) * step) / cam.f;   // the ray's up component
    for (let px = 0; px < w; px++) {
      const i = row + px;
      let r: number;
      let g: number;
      let bl: number;
      if (hitT[i] >= 0.0) {
        // the footprint steps: forward differences to the neighbours
        // (backward at the buffer's rim; a sky neighbour dissolves)
        const rx = px + 1 < w ? i + 1 : i - 1;
        const dy0 = py + 1 < h ? i + w : i - w;
        const sxF = hitT[rx] >= 0.0 ? (rx - i) : 0;   // 0 flags a sky step
        const syF = hitT[dy0] >= 0.0 ? (dy0 - i) : 0;
        let stepXU: number;
        let stepXV: number;
        if (sxF !== 0) {
          stepXU = hitU[i + sxF] - hitU[i];
          stepXV = hitV[i + sxF] - hitV[i];
        } else {
          stepXU = 1e6;                                // grazing the horizon
          stepXV = 1e6;
        }
        let stepYU: number;
        let stepYV: number;
        if (syF !== 0) {
          stepYU = hitU[i + syF] - hitU[i];
          stepYV = hitV[i + syF] - hitV[i];
        } else {
          stepYU = 1e6;
          stepYV = 1e6;
        }
        const c = ground.sample(hitU[i], hitV[i], stepXU, stepXV,
                                stepYU, stepYV, hitT[i] / range,
                                cam.pz - ground.heightAt(cam.px, cam.py),
                                [cam.px, cam.py, cam.pz], nowSeconds,
                                hitZ[i]);
        let cr = c[0] * gradeR;
        let cg = c[1] * gradeG;
        let cb = c[2] * gradeB;
        if (lights.length > 0) {
          const lit = headlightIllumination(lights,
            hitU[i], hitV[i], hitZ[i]) * 0.55 * 255.0;
          cr += lit;
          cg += lit * 0.93;
          cb += lit * 0.76;
        }
        const mix = Math.min(1.0, Math.max(0.0, (hitT[i] - hazeFrom) / hazeSpan));
        r = cr + (fog[0] - cr) * mix;
        g = cg + (fog[1] - cg) * mix;
        bl = cb + (fog[2] - cb) * mix;
      } else {
        // the sky's gradient: fog at the horizon, deepening with
        // elevation — the mood's own colours (the GPU uniform's twin)
        const sx = (px + 0.5) * step;
        const a = (sx - cam.cx) / cam.f;
        const invL = 1.0 / Math.sqrt(1.0 + a * a + b * b);
        const dz = (cam.fz + a * cam.rz + b * cam.uz) * invL;
        // THE CRASH FLOOR (the GPU extras.z twin): 15° under the
        // horizon the background is black ONLY for the LOW camera —
        // the crash. A flying camera keeps the haze band there: the
        // world's far edge dissolves into fog, never a black band.
        if (dz < -SKY_FLOOR_SIN && cam.pz - ground.heightAt(cam.px, cam.py)
            < CRASH_FLOOR_EYE_M) {
          // THE CRASH FLOOR: 15° under the horizon the background is
          // black — a crashed camera looks into darkness, never sky
          r = 0; g = 0; bl = 0;
        } else {
          const t = Math.min(1.0, Math.max(0.0, dz / SKY_GRAD_SIN));
          r = fog[0] + (zenith[0] - fog[0]) * t;
          g = fog[1] + (zenith[1] - fog[1]) * t;
          bl = fog[2] + (zenith[2] - fog[2]) * t;
          // below the horizon: blended mud/forest/grass earth backdrop
          // (the GPU skyFs twin), so terrain LOD gaps never show sky
          if (dz < 0.0) {
            const below = Math.min(1.0, Math.max(0.0, -dz / 0.06));
            const s = below * below * (3.0 - 2.0 * below);
            // Same haze law as the CPU terrain: distant grazing backdrop
            // melts into fog, so earth sits below the haze band.
            const dist = Math.max(0.0, cam.pz) / Math.max(-dz, 0.001);
            const haze = Math.min(1.0, Math.max(0.0,
              (dist - hazeFrom) / hazeSpan));
            const er = SKY_GROUND_COLOUR[0] * gradeR
              + (fog[0] - SKY_GROUND_COLOUR[0] * gradeR) * haze;
            const eg = SKY_GROUND_COLOUR[1] * gradeG
              + (fog[1] - SKY_GROUND_COLOUR[1] * gradeG) * haze;
            const eb = SKY_GROUND_COLOUR[2] * gradeB
              + (fog[2] - SKY_GROUND_COLOUR[2] * gradeB) * haze;
            r = r + (er - r) * s;
            g = g + (eg - g) * s;
            bl = bl + (eb - bl) * s;
          }
        }
      }
      const o = i * 4;
      const graded = hdrGlareCpu(r, g, bl, glare);
      // the mood's saturation (the GPU tone pass's twin): luma-preserving
      const sat = mood.saturation;
      const luma = 0.2126 * graded[0] + 0.7152 * graded[1]
        + 0.0722 * graded[2];
      data[o] = (luma + (graded[0] - luma) * sat) * ex;
      data[o + 1] = (luma + (graded[1] - luma) * sat) * ex;
      data[o + 2] = (luma + (graded[2] - luma) * sat) * ex;
      data[o + 3] = 255;
    }
  }
  buf.ctx.putImageData(buf.img, 0, 0);
  ctx.drawImage(buf.canvas, 0, 0, cam.W, cam.H);
}

// --- the landscape's objects: trees, houses, the tower --------------------
// True 3D objects drawn as projected polygons over the ground texture
// (like the tower always was): collected each frame from the flora's
// deterministic world, depth-sorted (painter's algorithm, far to near),
// with their ground shadows painted first.

/** One drawable 3D thing, at a camera-space depth for sorting. */
interface WorldObject {
  depth: number;
  shadow?: (ctx: CanvasRenderingContext2D, cam: Camera) => void;
  draw: (ctx: CanvasRenderingContext2D, cam: Camera) => void;
}

/** The shared flora, reading the ground's own land-use plan. */
const flora = new Flora(ground.land);

import {
  CONTROL_TOWER_BOXES, CONTROL_TOWER_POSITION, type TowerBox,
} from "./tower.js";
export {
  CONTROL_TOWER_BOXES, CONTROL_TOWER_POSITION, type TowerBox,
} from "./tower.js";

export type TowerPart = TowerBox["id"] | "antenna";
export interface TowerFace {
  readonly depth: number;
  readonly part: TowerPart;
  readonly kind: "wall" | "glass" | "roof" | "metal";
  readonly pts: readonly [number, number][];
  readonly colour: string;
  /** World-space face centroid, for terrain occlusion tests. */
  readonly world: readonly [number, number, number];
}

type TowerVec = readonly [number, number, number];
type TowerQuad = readonly [TowerVec, TowerVec, TowerVec, TowerVec];
type TowerSide = "x-" | "x+" | "y-" | "y+";

const towerSub = (a: TowerVec, b: TowerVec): TowerVec =>
  [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const towerDot = (a: TowerVec, b: TowerVec): number =>
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const towerCross = (a: TowerVec, b: TowerVec): TowerVec =>
  [a[1] * b[2] - a[2] * b[1],
   a[2] * b[0] - a[0] * b[2],
   a[0] * b[1] - a[1] * b[0]];
const towerUnit = (v: TowerVec): TowerVec => {
  const len = Math.hypot(v[0], v[1], v[2]) || 1.0;
  return [v[0] / len, v[1] / len, v[2] / len];
};

/** Sort tower faces far-to-near for the painter's algorithm. */
export function sortTowerFaces(faces: readonly TowerFace[]): TowerFace[] {
  return [...faces].sort((a, b) => b.depth - a.depth);
}

/** Build the visible control-tower mesh projected through the camera:
 *  backface-culled, sun-shaded faces for the wide terminal, shaft, glazed
 *  cab and antenna. */
export function buildControlTowerFaces(cam: Camera): TowerFace[] {
  const faces: TowerFace[] = [];
  const eye: TowerVec = [cam.px, cam.py, cam.pz];
  const forward: TowerVec = [cam.fx, cam.fy, cam.fz];
  const sun = towerUnit(RENDER_STATE.mood.sunDir as TowerVec);
  const terrainZ = ground.heightAt(CONTROL_TOWER_POSITION.x,
                                   CONTROL_TOWER_POSITION.y);
  const addQuad = (part: TowerPart, kind: TowerFace["kind"],
                   corners: TowerQuad,
                   base: readonly [number, number, number],
                   tint = 1.0): void => {
    const [a, b, c] = corners;
    const normal = towerUnit(towerCross(towerSub(b, a), towerSub(c, a)));
    const centre: TowerVec = [
      (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]) / 4,
      (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) / 4,
      (corners[0][2] + corners[1][2] + corners[2][2] + corners[3][2]) / 4,
    ];
    if (towerDot(normal, towerSub(eye, centre)) <= 0.001) {
      return;                                   // backface cull
    }
    const projected: [number, number][] = [];
    for (const [x, y, z] of corners) {
      const p = projectPoint(cam, x, y, z);
      if (p === null) return;
      projected.push(p);
    }
    const light = (0.58 + 0.52 * Math.max(0, towerDot(normal, sun))) * tint;
    faces.push({
      depth: towerDot(towerSub(centre, eye), forward),
      part, kind, pts: projected, colour: shadeOf(base, light),
      world: centre,
    });
  };
  const addWalls = (part: TowerPart, x0: number, x1: number,
                    y0: number, y1: number, zLow: number, zHigh: number,
                    base: readonly [number, number, number],
                    kind: TowerFace["kind"] = "wall", tint = 1.0): void => {
    addQuad(part, kind,
      [[x0, y0, zLow], [x1, y0, zLow], [x1, y0, zHigh], [x0, y0, zHigh]],
      base, tint);
    addQuad(part, kind,
      [[x1, y1, zLow], [x0, y1, zLow], [x0, y1, zHigh], [x1, y1, zHigh]],
      base, tint);
    addQuad(part, kind,
      [[x0, y1, zLow], [x0, y0, zLow], [x0, y0, zHigh], [x0, y1, zHigh]],
      base, tint);
    addQuad(part, kind,
      [[x1, y0, zLow], [x1, y1, zLow], [x1, y1, zHigh], [x1, y0, zHigh]],
      base, tint);
  };
  const addRoof = (part: TowerPart, x0: number, x1: number,
                   y0: number, y1: number, z: number,
                   base: readonly [number, number, number]): void => {
    addQuad(part, "roof",
      [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], base);
  };
  const addPanel = (part: TowerPart, kind: TowerFace["kind"],
                    side: TowerSide, at: number, aMin: number, aMax: number,
                    zLow: number, zHigh: number,
                    base: readonly [number, number, number],
                    offset = 0.06): void => {
    const o = offset;
    if (side === "y-") {
      addQuad(part, kind, [[aMin, at - o, zLow], [aMax, at - o, zLow],
        [aMax, at - o, zHigh], [aMin, at - o, zHigh]], base);
    } else if (side === "y+") {
      addQuad(part, kind, [[aMax, at + o, zLow], [aMin, at + o, zLow],
        [aMin, at + o, zHigh], [aMax, at + o, zHigh]], base);
    } else if (side === "x-") {
      addQuad(part, kind, [[at - o, aMax, zLow], [at - o, aMin, zLow],
        [at - o, aMin, zHigh], [at - o, aMax, zHigh]], base);
    } else {
      addQuad(part, kind, [[at + o, aMin, zLow], [at + o, aMax, zLow],
        [at + o, aMax, zHigh], [at + o, aMin, zHigh]], base);
    }
  };
  const addWindowRow = (side: TowerSide, at: number, aMin: number,
                        aMax: number, zLow: number, zHigh: number,
                        base: readonly [number, number, number]): void => {
    const width = 2.6, gap = 1.8, step = width + gap;
    const span = aMax - aMin;
    const count = Math.max(1, Math.floor((span - gap) / step));
    const total = count * width + (count - 1) * gap;
    const start = aMin + (span - total) / 2;
    for (let i = 0; i < count; i++) {
      const a = start + i * step;
      addPanel("base", "glass", side, at, a, a + width, zLow, zHigh, base);
    }
  };
  const addMullions = (side: TowerSide, at: number, aMin: number,
                       aMax: number, zLow: number, zHigh: number,
                       base: readonly [number, number, number]): void => {
    for (let i = 1; i < 4; i++) {
      const a = aMin + (aMax - aMin) * (i / 4);
      addPanel("cab", "wall", side, at, a - 0.11, a + 0.11,
        zLow, zHigh, base, 0.09);
    }
  };

  const base = CONTROL_TOWER_BOXES.find((box) => box.id === "base")!;
  const bx0 = base.x - base.width / 2, bx1 = base.x + base.width / 2;
  const by0 = base.y - base.depth / 2, by1 = base.y + base.depth / 2;
  const bz0 = terrainZ + base.baseZ;
  const bzTop = bz0 + base.height;
  const roofH = 0.55;
  const bzWallTop = bzTop - roofH;
  const terminalWall: readonly [number, number, number] = [176, 174, 164];
  const terminalRoof: readonly [number, number, number] = [112, 118, 120];
  addWalls("base", bx0, bx1, by0, by1, bz0, bzWallTop, terminalWall);
  const winLow = bz0 + 2.15, winHigh = bz0 + 5.15;
  addWindowRow("y-", by0, bx0 + 1.8, bx1 - 1.8, winLow, winHigh,
    [86, 124, 148]);
  addWindowRow("y+", by1, bx0 + 1.8, bx1 - 1.8, winLow, winHigh,
    [86, 124, 148]);
  addWindowRow("x-", bx0, by0 + 1.8, by1 - 1.8, winLow, winHigh,
    [86, 124, 148]);
  addWindowRow("x+", bx1, by0 + 1.8, by1 - 1.8, winLow, winHigh,
    [86, 124, 148]);
  const bOv = 1.2;
  addWalls("base", bx0 - bOv, bx1 + bOv, by0 - bOv, by1 + bOv,
    bzWallTop, bzTop, terminalRoof, "roof");
  addRoof("base", bx0 - bOv, bx1 + bOv, by0 - bOv, by1 + bOv,
    bzTop, terminalRoof);

  const shaft = CONTROL_TOWER_BOXES.find((box) => box.id === "shaft")!;
  const sx0 = shaft.x - shaft.width / 2, sx1 = shaft.x + shaft.width / 2;
  const sy0 = shaft.y - shaft.depth / 2, sy1 = shaft.y + shaft.depth / 2;
  const sz0 = terrainZ + shaft.baseZ, sz1 = sz0 + shaft.height;
  const shaftWall: readonly [number, number, number] = [124, 132, 136];
  addWalls("shaft", sx0, sx1, sy0, sy1, sz0, sz1, shaftWall);
  const slitLow = sz0 + 8.0, slitHigh = sz1 - 4.0;
  addPanel("shaft", "glass", "y-", sy0, shaft.x - 0.55, shaft.x + 0.55,
    slitLow, slitHigh, [66, 98, 118]);
  addPanel("shaft", "glass", "y+", sy1, shaft.x - 0.55, shaft.x + 0.55,
    slitLow, slitHigh, [66, 98, 118]);
  addPanel("shaft", "glass", "x-", sx0, shaft.y - 0.55, shaft.y + 0.55,
    slitLow, slitHigh, [66, 98, 118]);
  addPanel("shaft", "glass", "x+", sx1, shaft.y - 0.55, shaft.y + 0.55,
    slitLow, slitHigh, [66, 98, 118]);

  const cab = CONTROL_TOWER_BOXES.find((box) => box.id === "cab")!;
  const cx0 = cab.x - cab.width / 2, cx1 = cab.x + cab.width / 2;
  const cy0 = cab.y - cab.depth / 2, cy1 = cab.y + cab.depth / 2;
  const cz0 = terrainZ + cab.baseZ, cz1 = cz0 + cab.height;
  const cabLower = 0.9, cabRoofH = 0.65;
  const glassLow = cz0 + cabLower, glassHigh = cz1 - cabRoofH;
  const cabBase: readonly [number, number, number] = [128, 138, 144];
  const cabFrame: readonly [number, number, number] = [74, 88, 96];
  const cabRoof: readonly [number, number, number] = [88, 100, 106];
  const glass: readonly [number, number, number] = [104, 158, 190];
  addWalls("cab", cx0, cx1, cy0, cy1, cz0, glassLow, cabBase);
  addWalls("cab", cx0, cx1, cy0, cy1, glassLow, glassHigh, cabFrame);
  addPanel("cab", "glass", "y-", cy0, cx0 + 0.2, cx1 - 0.2,
    glassLow, glassHigh, glass);
  addPanel("cab", "glass", "y+", cy1, cx0 + 0.2, cx1 - 0.2,
    glassLow, glassHigh, glass);
  addPanel("cab", "glass", "x-", cx0, cy0 + 0.2, cy1 - 0.2,
    glassLow, glassHigh, glass);
  addPanel("cab", "glass", "x+", cx1, cy0 + 0.2, cy1 - 0.2,
    glassLow, glassHigh, glass);
  addMullions("y-", cy0, cx0, cx1, glassLow, glassHigh, cabFrame);
  addMullions("y+", cy1, cx0, cx1, glassLow, glassHigh, cabFrame);
  addMullions("x-", cx0, cy0, cy1, glassLow, glassHigh, cabFrame);
  addMullions("x+", cx1, cy0, cy1, glassLow, glassHigh, cabFrame);
  const cOv = 1.0;
  addWalls("cab", cx0 - cOv, cx1 + cOv, cy0 - cOv, cy1 + cOv,
    glassHigh, cz1, cabRoof, "roof");
  addRoof("cab", cx0 - cOv, cx1 + cOv, cy0 - cOv, cy1 + cOv,
    cz1, cabRoof);

  const mast = 0.36, mastH = 3.4;
  const mx0 = cab.x - mast / 2, mx1 = cab.x + mast / 2;
  const my0 = cab.y - mast / 2, my1 = cab.y + mast / 2;
  const mz0 = cz1, mz1 = mz0 + mastH;
  const metal: readonly [number, number, number] = [146, 154, 160];
  addWalls("antenna", mx0, mx1, my0, my1, mz0, mz1, metal, "metal");
  const beacon: readonly [number, number, number] = [208, 66, 54];
  addWalls("antenna", mx0 - 0.16, mx1 + 0.16, my0 - 0.16, my1 + 0.16,
    mz1, mz1 + 0.5, beacon, "metal");
  addRoof("antenna", mx0 - 0.16, mx1 + 0.16, my0 - 0.16, my1 + 0.16,
    mz1 + 0.5, beacon);
  return sortTowerFaces(faces);
}

/** True when terrain lies between the camera and a world point — the
 *  CPU fallback's per-face/per-object terrain occlusion test. */
function terrainOccludesPoint(cam: Camera, x: number, y: number,
                              z: number): boolean {
  return segmentTerrainOccluded(
    [cam.px, cam.py, cam.pz], [x, y, z],
    (ox, oy, oz, dx, dy, dz) =>
      ground.intersectRay(ox, oy, oz, dx, dy, dz));
}

/** The control tower object: planted beside the runway, projected corner
 *  by corner through the camera and depth-sorted. */
function pushTower(objects: WorldObject[], cam: Camera): void {
  const TW = CONTROL_TOWER_POSITION;
  const TWz = ground.heightAt(TW.x, TW.y);
  const centreDepth = (TW.x - cam.px) * cam.fx + (TW.y - cam.py) * cam.fy
    + (TWz - cam.pz) * cam.fz;
  if (centreDepth < 30.0 || centreDepth > 2000.0) {
    return;
  }
  const faces = buildControlTowerFaces(cam).filter((face) =>
    !terrainOccludesPoint(cam, face.world[0], face.world[1], face.world[2]));
  if (faces.length === 0) return;
  objects.push({
    depth: centreDepth,
    draw: (ctx) => {
      for (const face of faces) {
        ctx.beginPath();
        ctx.moveTo(face.pts[0]![0], face.pts[0]![1]);
        for (let i = 1; i < face.pts.length; i++) {
          ctx.lineTo(face.pts[i]![0], face.pts[i]![1]);
        }
        ctx.closePath();
        ctx.fillStyle = face.colour;
        ctx.fill();
        ctx.strokeStyle = "rgba(20,30,34,0.20)";
        ctx.lineWidth = 0.4;
        ctx.stroke();
      }
    },
  });
}

/** One tree: a trunk stroke plus a canopy — a round deciduous blob or a
 *  conifer's triangle — projected through the camera, with its shadow on
 *  the ground. Sub-pixel trees are skipped: the forest tiles' mottled
 *  texture carries them from altitude. */
function pushTree(objects: WorldObject[], cam: Camera, t: TreeSpot): void {
  const bz = ground.heightAt(t.x, t.y);     // planted on the terrain
  const pB = projectPoint(cam, t.x, t.y, bz);
  if (pB === null) {
    return;
  }
  const depth = (t.x - cam.px) * cam.fx + (t.y - cam.py) * cam.fy
              + (bz - cam.pz) * cam.fz;
  if (depth < 3.0 || depth > 2000.0) {
    return;
  }
  const cr = (t.r * cam.f) / depth;          // the canopy's projected radius
  if (cr < 0.8) {
    return;                                  // sub-pixel: the texture carries
  }
  // The top can clip behind the near plane while the base does not when
  // the camera is pitched hard (the stall-recovery dive): the projection
  // returns null and the tree is simply not drawn.
  const pT = projectPoint(cam, t.x, t.y, bz + t.h);
  if (pT === null) {
    return;
  }
  const mX = 40.0 + cr * 2.0;
  if (Math.min(pB[0], pT[0]) < -mX || Math.max(pB[0], pT[0]) > cam.W + mX
      || Math.min(pB[1], pT[1]) < -mX || Math.max(pB[1], pT[1]) > cam.H + mX) {
    return;                                  // off the windshield
  }
  const trunkTopX = pB[0] + (pT[0] - pB[0]) * 0.75;
  const trunkTopY = pB[1] + (pT[1] - pB[1]) * 0.75;
  const canopyX = pB[0] + (pT[0] - pB[0]) * 0.7;
  const canopyY = pB[1] + (pT[1] - pB[1]) * 0.7;
  const baseY = pB[1] + (pT[1] - pB[1]) * 0.3;
  const treeStrength = Math.max(0, Math.min(1, (2000 - depth) / 1800));
  const treeShade = 1 + (t.shade - 1) * treeStrength;
  const treeColour = samplePalette(TREE_PALETTE, treeShade);
  const green = `rgb(${Math.round(treeColour[0])},` +
    `${Math.round(treeColour[1])},${Math.round(treeColour[2])})`;
  const baseVisible = !terrainOccludesPoint(cam, t.x, t.y, bz + 0.4);
  const canopyVisible = !terrainOccludesPoint(cam, t.x, t.y,
    bz + t.h * 0.7);
  if (!baseVisible && !canopyVisible) {
    return;
  }
  objects.push({
    depth,
    shadow: (ctx, cam2) => {
      const sx = t.x + t.h * 0.6;
      const sy = t.y + t.h * 0.15;
      const shz = ground.heightAt(sx, sy);
      if (terrainOccludesPoint(cam2, sx, sy, shz + 0.1)) {
        return;
      }
      const pS = projectPoint(cam2, sx, sy, shz);
      if (pS === null) {
        return;
      }
      ctx.fillStyle = "rgba(16,22,14,0.30)";
      ctx.beginPath();
      ctx.ellipse(pS[0], pS[1], cr * 0.9, cr * 0.35, 0, 0, 2 * Math.PI);
      ctx.fill();
    },
    draw: (ctx) => {
      if (baseVisible) {
        ctx.strokeStyle = "#4a3626";          // the trunk
        ctx.lineWidth = Math.max(0.8, cr * 0.22);
        ctx.beginPath();
        ctx.moveTo(pB[0], pB[1]);
        ctx.lineTo(trunkTopX, trunkTopY);
        ctx.stroke();
      }
      if (!canopyVisible) {
        return;
      }
      ctx.fillStyle = green;                  // the canopy
      ctx.beginPath();
      if (t.conifer) {
        ctx.moveTo(pT[0], pT[1]);
        ctx.lineTo(canopyX - cr * 1.1, baseY);
        ctx.lineTo(canopyX + cr * 1.1, baseY);
        ctx.closePath();
      } else {
        ctx.arc(canopyX, canopyY, cr, 0, 2 * Math.PI);
      }
      ctx.fill();
    },
  });
}

/** One boulder: a faceted rock polygon projected on the terrain. */
function pushBoulder(objects: WorldObject[], cam: Camera, b: BoulderSpot): void {
  const bz = ground.heightAt(b.x, b.y);
  const pB = projectPoint(cam, b.x, b.y, bz);
  if (pB === null) {
    return;
  }
  const depth = (b.x - cam.px) * cam.fx + (b.y - cam.py) * cam.fy
              + (bz - cam.pz) * cam.fz;
  if (depth < 3.0 || depth > 2000.0) {
    return;
  }
  const rr = (b.r * cam.f) / depth;
  if (rr < 0.7) {
    return;
  }
  const hpx = (b.h * cam.f) / depth;
  const extent = rr + hpx + 40.0;
  if (pB[0] < -extent || pB[0] > cam.W + extent
      || pB[1] < -extent || pB[1] > cam.H + extent) {
    return;
  }
  const shade = 0.7 + 0.3 * b.shade;
  const r = Math.round((80 + (158 - 80) * b.shade) * shade);
  const g = Math.round((73 + (136 - 73) * b.shade) * shade);
  const bl = Math.round((35 + (100 - 35) * b.shade) * shade);
  const colour = `rgb(${r},${g},${bl})`;
  const phase = b.kind * Math.PI * 2;
  if (terrainOccludesPoint(cam, b.x, b.y, bz + b.h * 0.5)) {
    return;
  }
  objects.push({
    depth,
    shadow: (ctx, cam2) => {
      const sx = b.x + b.h * 0.4;
      const sy = b.y + b.h * 0.15;
      const shz = ground.heightAt(sx, sy);
      if (terrainOccludesPoint(cam2, sx, sy, shz + 0.1)) {
        return;
      }
      const pS = projectPoint(cam2, sx, sy, shz);
      if (pS === null) {
        return;
      }
      ctx.fillStyle = "rgba(16,22,14,0.30)";
      ctx.beginPath();
      ctx.ellipse(pS[0], pS[1], rr * 0.9, rr * 0.35, 0, 0, 2 * Math.PI);
      ctx.fill();
    },
    draw: (ctx) => {
      ctx.fillStyle = colour;
      ctx.beginPath();
      for (let i = 0; i < 7; i++) {
        const a = phase + (i / 7) * Math.PI * 2;
        const k = 0.82 + 0.28 * Math.sin(i * 2.3 + b.pad * 9.0);
        const px = pB[0] + Math.cos(a) * rr * k;
        const py = pB[1] - hpx * 0.35 - Math.sin(a) * rr * k * 0.75;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
    },
  });
}

const WALL: readonly [number, number, number] = [178, 170, 152];
const ROOF: readonly [number, number, number] = [128, 86, 72];
const shadeOf = (base: readonly [number, number, number], f: number): string =>
  `rgb(${Math.round(base[0] * f)}, ${Math.round(base[1] * f)}, ${Math.round(base[2] * f)})`;

/** One house: an axis-aligned box with a ridge roof, every face projected
 *  and shaded by its orientation, drawn far face first (painter's
 *  algorithm within the object). Faces behind intervening terrain are
 *  rejected so the CPU fallback cannot paint a house over a hill. */
function pushHouse(objects: WorldObject[], cam: Camera, h: HouseSpot): void {
  const x0 = h.x - h.w / 2, x1 = h.x + h.w / 2;
  const y0 = h.y - h.d / 2, y1 = h.y + h.d / 2;
  // the foundation conforms: each corner planted at its own terrain
  // height, the walls rising from the ground it stands on
  const gz = [ground.heightAt(x0, y0), ground.heightAt(x1, y0),
              ground.heightAt(x1, y1), ground.heightAt(x0, y1)];
  const bz = ground.heightAt(h.x, h.y);
  const depth = (h.x - cam.px) * cam.fx + (h.y - cam.py) * cam.fy
              + (bz - cam.pz) * cam.fz;
  if (depth < 8.0 || depth > 2000.0) {
    return;
  }
  const pC = projectPoint(cam, h.x, h.y, bz);
  if (pC === null) {
    return;
  }
  const extent = (Math.max(h.w, h.d) * cam.f) / depth + 40.0;
  if (pC[0] < -extent || pC[0] > cam.W + extent
      || pC[1] < -extent || pC[1] > cam.H + extent) {
    return;                                  // off the windshield
  }
  const p = (x: number, y: number, z: number): [number, number] =>
    projectPoint(cam, x, y, z) ?? [0.0, 0.0];
  const g: [number, number][] = [p(x0, y0, gz[0]), p(x1, y0, gz[1]),
                                p(x1, y1, gz[2]), p(x0, y1, gz[3])];
  const e: [number, number][] = [p(x0, y0, gz[0] + h.wallH),
                                 p(x1, y0, gz[1] + h.wallH),
                                 p(x1, y1, gz[2] + h.wallH),
                                 p(x0, y1, gz[3] + h.wallH)];
  const faceDepth = (x: number, y: number, z: number): number =>
    (x - cam.px) * cam.fx + (y - cam.py) * cam.fy + (z - cam.pz) * cam.fz;
  interface Face {
    depth: number;
    pts: [number, number][];
    colour: string;
    world: [number, number, number];
  }
  const faces: Face[] = [];
  const addFace = (pts: [number, number][], colour: string,
                   world: [number, number, number]): void => {
    if (terrainOccludesPoint(cam, world[0], world[1], world[2])) {
      return;
    }
    faces.push({ depth: faceDepth(world[0], world[1], world[2]),
      pts, colour, world });
  };
  // walls (up to the eaves), shaded by orientation (sun from the -x side)
  addFace([g[0], g[3], e[3], e[0]], shadeOf(WALL, 1.0),
    [x0, h.y, bz + h.wallH / 2]);
  addFace([g[1], g[2], e[2], e[1]], shadeOf(WALL, 0.72),
    [x1, h.y, bz + h.wallH / 2]);
  addFace([g[0], g[1], e[1], e[0]], shadeOf(WALL, 0.9),
    [h.x, y0, bz + h.wallH / 2]);
  addFace([g[3], g[2], e[2], e[3]], shadeOf(WALL, 0.8),
    [h.x, y1, bz + h.wallH / 2]);
  const ridgeZ = bz + h.wallH + h.roofH;   // the ridge axis, for sorting
  if (h.along === "x") {
    const r0 = p(x0, h.y, ground.heightAt(x0, h.y) + h.wallH + h.roofH);
    const r1 = p(x1, h.y, ground.heightAt(x1, h.y) + h.wallH + h.roofH);
    addFace([e[0], e[1], r1, r0], shadeOf(ROOF, 1.0),
      [h.x, y0, ridgeZ]);
    addFace([e[3], e[2], r1, r0], shadeOf(ROOF, 0.72),
      [h.x, y1, ridgeZ]);
    addFace([e[0], e[3], r0], shadeOf(WALL, 1.0), [x0, h.y, ridgeZ]);
    addFace([e[1], e[2], r1], shadeOf(WALL, 0.72), [x1, h.y, ridgeZ]);
  } else {
    const r0 = p(h.x, y0, ground.heightAt(h.x, y0) + h.wallH + h.roofH);
    const r1 = p(h.x, y1, ground.heightAt(h.x, y1) + h.wallH + h.roofH);
    addFace([e[0], e[3], r1, r0], shadeOf(ROOF, 1.0),
      [x0, h.y, ridgeZ]);
    addFace([e[1], e[2], r1, r0], shadeOf(ROOF, 0.72),
      [x1, h.y, ridgeZ]);
    addFace([e[0], e[1], r0], shadeOf(WALL, 0.9), [h.x, y0, ridgeZ]);
    addFace([e[3], e[2], r1], shadeOf(WALL, 0.8), [h.x, y1, ridgeZ]);
  }
  if (faces.length === 0) {
    return;
  }
  faces.sort((a, b) => b.depth - a.depth);
  objects.push({
    depth,
    draw: (ctx) => {
      for (const f of faces) {
        ctx.beginPath();
        ctx.moveTo(f.pts[0][0], f.pts[0][1]);
        for (let i = 1; i < f.pts.length; i++) {
          ctx.lineTo(f.pts[i][0], f.pts[i][1]);
        }
        ctx.closePath();
        ctx.fillStyle = f.colour;
        ctx.fill();
      }
    },
  });
}

/** Collect and draw the landscape's objects: the tower, the trees within
 *  1 km, the hamlet houses within 1 km — shadows first (ground
 *  decals), then far to near. */
/** THE PILOT'S EYE — the HDR iris: facing the sun the eye TIGHTENS
 *  and the whole world — sky, ground, sun, glare — dims by the
 *  exposure; away from it the eye stays wide open (1.0). The
 *  tightening follows the glare's own align³ bloom (the veil and the
 *  iris are one reflex), and it EASES on the eye's own time
 *  constants: a fast flinch toward the light, a slow reopening away
 *  from it — never a snap. */
class IrisAdaptation {
  private level = 1.0;                 // the exposure, 1 = wide open
  private lastMs: number | null = null;

  /** The exposure an alignment asks for: full open facing away,
   *  ~45% down dead ahead at the sun. */
  private static targetOf(align: number): number {
    return 1.0 - 0.55 * align ** 3;
  }

  /** One frame: ease the level toward the alignment's target. */
  update(align: number): void {
    const clock = (globalThis as { performance?: { now(): number } })
      .performance;
    const now = clock !== undefined ? clock.now() : 0.0;
    const dt = this.lastMs === null
      ? 0.0
      : Math.min(0.1, Math.max(0.0, (now - this.lastMs) / 1000.0));
    this.lastMs = now;
    const target = IrisAdaptation.targetOf(align);
    // tighten in a flinch (~0.2 s), reopen like night vision (~1 s)
    const tau = target < this.level ? 0.20 : 1.0;
    const k = dt > 0.0 ? 1.0 - Math.exp(-dt / tau) : 0.0;
    this.level += (target - this.level) * k;
  }

  get exposure(): number {
    return this.level;
  }
}

/** The one pilot's eye every cockpit view renders through — the main
 *  windshield and the side viewports share its exposure. */
const iris = new IrisAdaptation();

/** THE WINDSHIELD'S SHARED LIGHT — computed ONCE per frame from the
 *  CENTRE pane's camera: the sun-align that drives the glare veil and
 *  the flare strength, and the aperture the iris settled at. The side
 *  panes REUSE these numbers exactly (only their PROJECTION differs —
 *  where the sun lands on each pane); one environment, three windows. */

/** THE HOUR'S GRADE — the controls strip's filter: the instruments
 *  wear the mood's colour over their ink (noon's white grade tints
 *  nothing), so the panel belongs to its hour. The veil draws
 *  'source-atop' — it tints only the DRAWN ink; the strip's own CSS
 *  background stays untouched beneath the transparent canvas. */
const CONTROLS_GRADE = 0.5;
function gradeControlsVeil(ctx: CanvasRenderingContext2D,
                           W: number, H: number): void {
  const grade = RENDER_STATE.mood.grade;
  const mean = (grade[0] + grade[1] + grade[2]) / 3.0;
  if (mean <= 0.0) {
    return;
  }
  // mean-1: the grade tints without darkening; the alpha is its strength
  const r = Math.round(grade[0] / mean);
  const g = Math.round(grade[1] / mean);
  const b = Math.round(grade[2] / mean);
  ctx.globalCompositeOperation = "source-atop";
  ctx.fillStyle = `rgba(${r},${g},${b},${CONTROLS_GRADE})`;
  ctx.fillRect(0, 0, W, H);
  ctx.globalCompositeOperation = "source-over";
}

/** How directly the camera faces the sun, 0 (away) to 1 (dead ahead). */
function sunAlign(cam: Camera): number {
  const sunDir = RENDER_STATE.mood.sunDir;
  return Math.max(0.0, cam.fx * sunDir[0] + cam.fy * sunDir[1]
                           + cam.fz * sunDir[2]);
}

/** Shared EMA-smoothed 5-ray sun visibility (size + position + glare). */
const flareVisibilityEma = new FlareVisibilityEma();
let flareVisibility: SmoothedSunVisibility | null = null;
let flareVisibilityLastMs: number | null = null;

function updateSunFlareVisibility(cam: Camera): SmoothedSunVisibility {
  const mood = RENDER_STATE.mood;
  const sample = mood.brightness <= 0.001
    ? { centerHit: false, edgeHits: 0, scale: 0.0,
        center: mood.sunDir as FlareVec3 }
    : sampleSunVisibility(
      [cam.px, cam.py, cam.pz],
      mood.sunDir,
      mood.discSize,
      (origin, dir) => dir[2] < 0.0
        || ground.intersectRay(origin[0], origin[1], origin[2],
          dir[0], dir[1], dir[2]) !== null,
    );
  const clock = (globalThis as { performance?: { now(): number } })
    .performance;
  const now = clock !== undefined ? clock.now() : 0.0;
  const dt = flareVisibilityLastMs === null
    ? 0.0
    : clock === undefined
      ? 1.0 / 60.0
      : Math.min(0.1, Math.max(0.0,
        (now - flareVisibilityLastMs) / 1000.0));
  flareVisibilityLastMs = now;
  flareVisibility = flareVisibilityEma.update(sample, dt);
  return flareVisibility;
}

/** HDR exposure multiplier for the glare feature: looking into the sun
 *  with glare enabled darkens the rendered world rather than washing it
 *  with an additive veil. */
function glareAmount(cam: Camera, enabled: boolean): number {
  if (!enabled) {
    return 0.0;
  }
  return sunAlign(cam) ** 2;
}

function glareFactor(cam: Camera, enabled: boolean): number {
  return 1.0 - GLARE_DARKEN * glareAmount(cam, enabled);
}

/** Number of unoccluded sun-visibility rays (centre + 4 edge, 0..5). */
function unoccludedRayCount(): number {
  const visibility = flareVisibility;
  if (visibility === null) {
    return 5;
  }
  return (visibility.centerHit ? 1 : 0)
    + Math.max(0, Math.min(4, visibility.edgeHits));
}

const hdrExposureEma = new ExposureEma(2.0);
let hdrExposureLastMs: number | null = null;

/** Dynamic HDR exposure: iris/glare dimming scaled by the unoccluded ray
 *  count (0 rays +2 dB, 1 ray 0 dB, 5 rays max dim), eased with a long EMA. */
function dynamicExposureFactor(cam: Camera, glareEnabled: boolean): number {
  const baseDim = iris.exposure * glareFactor(cam, glareEnabled);
  const target = flareRayExposureGain(unoccludedRayCount(), baseDim);
  const clock = (globalThis as { performance?: { now(): number } }).performance;
  const now = clock !== undefined ? clock.now() : 0.0;
  const dt = hdrExposureLastMs === null
    ? 0.0
    : clock === undefined
      ? 1.0 / 60.0
      : Math.min(0.1, Math.max(0.0,
        (now - hdrExposureLastMs) / 1000.0));
  hdrExposureLastMs = now;
  return hdrExposureEma.update(target, dt);
}

/** CPU twin of the WGSL hdrGlare tone curve: lift shadows and desaturate
 *  when glare is active. Input/output are 0..255 RGB. */
function hdrGlareCpu(r: number, g: number, b: number, amount: number):
    [number, number, number] {
  if (amount <= 0.001) {
    return [r, g, b];
  }
  const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const desat = 0.35 * amount;
  let nr = r + (luma - r) * desat;
  let ng = g + (luma - g) * desat;
  let nb = b + (luma - b) * desat;
  const lift = 0.12 * amount;
  nr += lift * (255 - nr);
  ng += lift * (255 - ng);
  nb += lift * (255 - nb);
  return [nr, ng, nb];
}

/** The sun: a blendy disc with a soft additive glare, at the mood's
 *  own direction, size and tint — behind the clouds and the objects.
 *  THE SETTING LAW (the GPU skyFs's exact twin): the bigger the disc
 *  the lower the sun, and the more the atmosphere chews its edge — a
 *  wobbled silhouette, a refraction squash, a melted rim that never
 *  turns hard — and a wider, stronger glare. */
function drawSun(ctx: CanvasRenderingContext2D, cam: Camera,
                 flareScale: number = 1.0,
                 centerDir: FlareVec3 = RENDER_STATE.mood.sunDir): void {
  const mood = RENDER_STATE.mood;
  const sunDir = mood.sunDir;
  const at = projectDir(cam, sunDir[0], sunDir[1], sunDir[2]);
  if (at === null || mood.brightness <= 0.001) {
    return;                                // no sun in this mood
  }
  const [sx, sy] = at;
  const disc = cam.f * Math.tan(mood.discSize);
  const tint = mood.disc;
  const tintCss = (a: number): string =>
    `rgba(${Math.round(tint[0])},${Math.round(tint[1])},${Math.round(tint[2])},${a.toFixed(3)})`;
  // the setting factor: 0 at noon's clean circle, 1 at the swell
  const s = Math.min(1.0, Math.max(0.0, (mood.discSize - 0.035) / 0.055));
  const squash = 1.0 + 0.35 * s;            // refraction's vertical squash
  // the pilot's iris this frame: the tightened eye dims the sun too —
  // the glare recedes first of all (the GPU extras.y twin)
  const ex = dynamicExposureFactor(cam, false)
    * RENDER_STATE.brightness * GLARE_BOOST;
  ctx.globalCompositeOperation = "lighter";
  // the wobbled, squashed silhouette: two harmonics of atmospheric chew
  const N = 48;
  ctx.beginPath();
  for (let i = 0; i <= N; i++) {
    const ang = (i / N) * 2.0 * Math.PI;
    const wob = s * (0.08 * Math.sin(4.0 * ang + 1.7)
                     + 0.05 * Math.sin(9.0 * ang + 0.6));
    const r = disc * (1.0 + wob);
    const x = sx + r * Math.cos(ang);
    const y = sy + (r * Math.sin(ang)) / squash;
    if (i === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.closePath();
  // the disc's COLOUR (the GPU core's twin): the tint lifted toward
  // white — the sun is never darker than the sky around it; the rim
  // fades to nothing so the blendy edge melts INTO the sky's shade
  const core = [
    Math.round(tint[0] + (255 - tint[0]) * 0.45),
    Math.round(tint[1] + (255 - tint[1]) * 0.45),
    Math.round(tint[2] + (255 - tint[2]) * 0.45),
  ];
  const coreCss = (a: number): string =>
    `rgba(${core[0]},${core[1]},${core[2]},${a.toFixed(3)})`;
  // the blendy fill: solid at the core, fully melted at the rim
  const fill = ctx.createRadialGradient(sx, sy, disc * 0.45,
                                        sx, sy, disc * 1.08);
  fill.addColorStop(0.0, coreCss(0.72 * ex));
  fill.addColorStop(0.4, coreCss(0.42 * ex));
  fill.addColorStop(0.75, coreCss(0.12 * ex));
  fill.addColorStop(1.0, coreCss(0));
  ctx.fillStyle = fill;
  ctx.fill();
  // the glow: wide and soft, never a hard bright rim; scales with the
  // same 5-ray sun visibility as the flare.
  if (flareScale > 0.0) {
    const glowAt = projectDir(cam, centerDir[0], centerDir[1],
      centerDir[2]) ?? at;
    const [gx, gy] = glowAt;
    const glowR = disc * SUN_GLOW * (1.0 + 0.8 * s)
      * INNER_GLARE_SCALE * flareScale;
    const grad = ctx.createRadialGradient(gx, gy, disc * 0.9, gx, gy, glowR);
    grad.addColorStop(0.0, tintCss((0.28 + 0.22 * s) * ex));
    grad.addColorStop(0.35, tintCss((0.10 + 0.08 * s) * ex));
    grad.addColorStop(1.0, tintCss(0));
    ctx.fillStyle = grad;
    ctx.fillRect(gx - glowR, gy - glowR, glowR * 2.0, glowR * 2.0);
  }
  ctx.globalCompositeOperation = "source-over";
}

/** Additive sun glare veil: light adds over the HDR-world exposure;
 *  the exposure itself still dims/desaturates for HDR adaptation. */
function drawSunGlare(ctx: CanvasRenderingContext2D, cam: Camera,
                      visibilityScale: number = 2.5,
                      centerDir: FlareVec3 = RENDER_STATE.mood.sunDir): void {
  const mood = RENDER_STATE.mood;
  const at = projectDir(cam, centerDir[0], centerDir[1], centerDir[2]);
  if (at === null || mood.brightness <= 0.001) {
    return;
  }
  const align = sunAlign(cam);
  if (align <= 0.05) {
    return;
  }
  const s = Math.min(1.0, Math.max(0.0, (mood.discSize - 0.035) / 0.055));
  const visibilityFactor = Math.max(0.0,
    Math.min(1.0, visibilityScale / 2.5));
  const a = 0.035 * (1.0 + 0.6 * s) * align ** 3
    * dynamicExposureFactor(cam, false)
    * RENDER_STATE.brightness * GLARE_BOOST * visibilityFactor;
  const [sx, sy] = at;
  const R = Math.hypot(cam.W, cam.H);
  const tint = mood.disc;
  const vr = Math.round(tint[0] * 0.5 + 255 * 0.5);
  const vg = Math.round(tint[1] * 0.5 + 246 * 0.5);
  const vb = Math.round(tint[2] * 0.5 + 220 * 0.5);
  const grad = ctx.createRadialGradient(sx, sy, 0.0, sx, sy, R);
  grad.addColorStop(0.0, `rgba(${vr},${vg},${vb},${a.toFixed(3)})`);
  grad.addColorStop(0.35, `rgba(${vr},${vg},${vb},${(a * 0.45).toFixed(3)})`);
  grad.addColorStop(1.0, `rgba(${vr},${vg},${vb},0)`);
  const prev = ctx.globalCompositeOperation;
  ctx.globalCompositeOperation = "lighter";
  ctx.fillStyle = grad;
  ctx.fillRect(0.0, 0.0, cam.W, cam.H);
  ctx.globalCompositeOperation = prev;
}

/** THE LENS FLARE (the toolbar's dropdown, over the world, under the
 *  instruments). A lens flare originates from a 3D light direction but is
 *  an effect ON CAMERA, not in space: the flare centre is projected to
 *  whole-cockpit-view X,Y with the current projection law, then the entire
 *  cockpit view panel is treated as one flat 2D render target. MichaelNerd's
 *  ring is a perfect circle and NERDVision's streaks are perfect straight
 *  lines — never warped by curved side panes. */
function flareRgba(tint: FlareVec3, liftAmount: number,
                   alpha: number): string {
  const clamp = (v: number): number => Math.max(0.0, Math.min(1.0, v));
  const r = Math.round(255.0 * (tint[0] + (1.0 - tint[0]) * liftAmount));
  const g = Math.round(255.0 * (tint[1] + (1.0 - tint[1]) * liftAmount));
  const b = Math.round(255.0 * (tint[2] + (1.0 - tint[2]) * liftAmount));
  return `rgba(${r},${g},${b},${clamp(alpha).toFixed(3)})`;
}

function flareMix(a: FlareVec3, b: FlareVec3, t: number): FlareVec3 {
  return [
    a[0] * (1.0 - t) + b[0] * t,
    a[1] * (1.0 - t) + b[1] * t,
    a[2] * (1.0 - t) + b[2] * t,
  ];
}

function drawFlareStreak(ctx: CanvasRenderingContext2D,
                         start: { x: number; y: number },
                         end: { x: number; y: number },
                         thickness: number, tint: FlareVec3,
                         liftAmount: number, alpha: number): void {
  if (alpha <= 0.0 || thickness <= 0.0) {
    return;
  }
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const length = Math.hypot(dx, dy);
  if (length <= 1e-6) {
    return;
  }
  ctx.save();
  ctx.translate(start.x, start.y);
  ctx.rotate(Math.atan2(dy, dx));
  const grad = ctx.createLinearGradient(0, 0, length, 0);
  grad.addColorStop(0.0, flareRgba(tint, liftAmount, 0));
  grad.addColorStop(0.5, flareRgba(tint, liftAmount, alpha));
  grad.addColorStop(1.0, flareRgba(tint, liftAmount, 0));
  ctx.fillStyle = grad;
  ctx.fillRect(0, -thickness * 0.5, length, thickness);
  ctx.restore();
}

function drawFlareDisc(ctx: CanvasRenderingContext2D, x: number, y: number,
                       radius: number, tint: FlareVec3, liftAmount: number,
                       alpha: number): void {
  if (alpha <= 0.0 || radius <= 0.0) {
    return;
  }
  const grad = ctx.createRadialGradient(x, y, 0.0, x, y, radius);
  grad.addColorStop(0.0, flareRgba(tint, liftAmount, alpha));
  grad.addColorStop(0.45, flareRgba(tint, liftAmount, alpha * 0.55));
  grad.addColorStop(1.0, flareRgba(tint, liftAmount, 0));
  ctx.fillStyle = grad;
  ctx.fillRect(x - radius, y - radius, radius * 2.0, radius * 2.0);
}

function drawFlareHollowDisc(ctx: CanvasRenderingContext2D, x: number,
                             y: number, radius: number, tint: FlareVec3,
                             liftAmount: number, alpha: number): void {
  if (alpha <= 0.0 || radius <= 0.0) {
    return;
  }
  const grad = ctx.createRadialGradient(x, y, 0.0, x, y, radius);
  grad.addColorStop(0.0, flareRgba(tint, liftAmount, 0));
  grad.addColorStop(0.32, flareRgba(tint, liftAmount, alpha * 0.10));
  grad.addColorStop(0.62, flareRgba(tint, liftAmount, alpha * 0.75));
  grad.addColorStop(0.82, flareRgba(tint, liftAmount, alpha * 0.30));
  grad.addColorStop(1.0, flareRgba(tint, liftAmount, 0));
  ctx.fillStyle = grad;
  ctx.fillRect(x - radius, y - radius, radius * 2.0, radius * 2.0);
}

function drawFlareRing(ctx: CanvasRenderingContext2D, x: number, y: number,
                       radius: number, thickness: number, tint: FlareVec3,
                       liftAmount: number, alpha: number): void {
  if (alpha <= 0.0 || radius <= 0.0) {
    return;
  }
  const halfBand = Math.max(1.0, thickness * 1.5);
  const inner = Math.max(0.0, radius - halfBand);
  const outer = radius + halfBand;
  const grad = ctx.createRadialGradient(x, y, inner, x, y, outer);
  grad.addColorStop(0.0, flareRgba(tint, liftAmount, 0));
  grad.addColorStop(0.5, flareRgba(tint, liftAmount, alpha));
  grad.addColorStop(1.0, flareRgba(tint, liftAmount, 0));
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(x, y, outer, 0, 2.0 * Math.PI);
  ctx.fill();
}

const FLARE_STENCIL_RES = 24;
let flareStencilBuffer: {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} | null = null;

function flareStencilOf(): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  if (flareStencilBuffer !== null) {
    return flareStencilBuffer;
  }
  const canvas = document.createElement("canvas");
  canvas.width = FLARE_STENCIL_RES;
  canvas.height = FLARE_STENCIL_RES;
  const ctx = canvas.getContext("2d");
  if (ctx === null) {
    throw new Error("cockpit flare stencil: no 2d context");
  }
  flareStencilBuffer = { canvas, ctx };
  return flareStencilBuffer;
}

/** Build the terrain visibility stencil around the sun hot centre. */
function terrainStencilOf(cam: Camera, sunDir: FlareVec3, radius: number): {
  readonly visible: Float32Array;
  readonly blurred: Float32Array;
  readonly centerBlocked: boolean;
} {
  const res = FLARE_STENCIL_RES;
  const sunLen = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1.0;
  const sun = [sunDir[0] / sunLen, sunDir[1] / sunLen,
    sunDir[2] / sunLen] as const;
  const focal = Math.max(1.0, cam.f);
  const blockedOf = (ray: readonly [number, number, number]): boolean =>
    ray[2] < 0.0
    || ground.intersectRay(cam.px, cam.py, cam.pz,
      ray[0], ray[1], ray[2]) !== null;
  // Binary terrain stencil: 1 = visible ray, 0 = terrain-blocked.
  const visible = new Float32Array(res * res);
  for (let py = 0; py < res; py++) {
    for (let px = 0; px < res; px++) {
      const dx = ((px + 0.5) - res * 0.5) / (res * 0.5) * radius;
      const dy = ((py + 0.5) - res * 0.5) / (res * 0.5) * radius;
      const dir = [
        sun[0] + cam.rx * (dx / focal) - cam.ux * (dy / focal),
        sun[1] + cam.ry * (dx / focal) - cam.uy * (dy / focal),
        sun[2] + cam.rz * (dx / focal) - cam.uz * (dy / focal),
      ] as const;
      const len = Math.hypot(dir[0], dir[1], dir[2]) || 1.0;
      const ray = [dir[0] / len, dir[1] / len, dir[2] / len] as const;
      visible[py * res + px] = blockedOf(ray) ? 0.0 : 1.0;
    }
  }
  // Feather/bleed the stencil edges (separable 5-tap gaussian) so the hot
  // centre glows slightly through mountain silhouettes instead of a hard cut.
  const kernel = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16] as const;
  const temp = new Float32Array(res * res);
  const blurred = new Float32Array(res * res);
  for (let y = 0; y < res; y++) {
    for (let x = 0; x < res; x++) {
      let sum = 0.0;
      for (let k = -2; k <= 2; k++) {
        const sx = Math.max(0, Math.min(res - 1, x + k));
        sum += visible[y * res + sx]! * kernel[k + 2]!;
      }
      temp[y * res + x] = sum;
    }
  }
  for (let y = 0; y < res; y++) {
    for (let x = 0; x < res; x++) {
      let sum = 0.0;
      for (let k = -2; k <= 2; k++) {
        const sy = Math.max(0, Math.min(res - 1, y + k));
        sum += temp[sy * res + x]! * kernel[k + 2]!;
      }
      blurred[y * res + x] = sum;
    }
  }
  return { visible, blurred, centerBlocked: blockedOf(sun) };
}

/** Draw a hot flare centre through the terrain stencil mask (feathered). */
function drawStenciledFlareDisc(ctx: CanvasRenderingContext2D,
                                x: number, y: number, radius: number,
                                tint: FlareVec3, liftAmount: number,
                                alpha: number,
                                blurred: Float32Array): void {
  if (alpha <= 0.0 || radius <= 0.0) {
    return;
  }
  const stencil = flareStencilOf();
  const res = FLARE_STENCIL_RES;
  stencil.ctx.clearRect(0, 0, res, res);
  drawFlareDisc(stencil.ctx, res * 0.5, res * 0.5, res * 0.5,
    tint, liftAmount, alpha);
  const image = stencil.ctx.getImageData(0, 0, res, res);
  const data = image.data;
  for (let i = 0; i < res * res; i++) {
    const o = i * 4;
    if (data[o + 3] === 0) {
      continue;
    }
    // Slight bleed boost on the soft edge (never above full alpha).
    const mask = Math.min(1.0, blurred[i]! * 1.15);
    data[o + 3] = Math.round(data[o + 3]! * mask);
  }
  stencil.ctx.putImageData(image, 0, 0);
  ctx.drawImage(stencil.canvas, x - radius, y - radius,
    radius * 2.0, radius * 2.0);
}

function drawFlareGeometry(ctx: CanvasRenderingContext2D,
                           geometry: LensFlareGeometry, tint: FlareVec3,
                           strength: number, cam: Camera,
                           sunDir: FlareVec3): void {
  const clampAlpha = (value: number): number =>
    Math.max(0.0, Math.min(1.0, value));
  const hotRadius = geometry.mode === "panavision"
    ? geometry.haloRadius : geometry.coreRadius;
  const stencil = terrainStencilOf(cam, sunDir, hotRadius);
  // Always draw the flare centred on the actual sun.
  const flareCentre = geometry.sun;
  const streakCenter = geometry.sun;
  const horizontalHalf = Math.abs(
    geometry.horizontal.end.x - geometry.horizontal.start.x) * 0.5;
  const verticalHalf = Math.abs(
    geometry.vertical.end.y - geometry.vertical.start.y) * 0.5;
  const horizontal = {
    start: { x: streakCenter.x - horizontalHalf, y: streakCenter.y },
    end: { x: streakCenter.x + horizontalHalf, y: streakCenter.y },
  };
  const vertical = {
    start: { x: streakCenter.x, y: streakCenter.y - verticalHalf },
    end: { x: streakCenter.x, y: streakCenter.y + verticalHalf },
  };
  // Seven small radial star streaks (50% of the outer ring), cycling
  // blue / gold / purple, for both MichaelNerd and NERDVision; each has a
  // soft glow 2x the central glow size.
  for (const streak of geometry.smallStreaks) {
    const glowWidth = Math.max(streak.thickness * 2.0,
      streak.glowRadius * 2.0);
    const blurPx = Math.max(1.0, Math.min(6.0, streak.glowRadius * 0.15));
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    ctx.filter = `blur(${blurPx.toFixed(2)}px)`;
    drawFlareStreak(ctx, streak.start, streak.end, glowWidth,
      streak.colour, 0.0, clampAlpha(strength * 0.010));
    drawFlareStreak(ctx, streak.start, streak.end,
      Math.max(streak.thickness * 1.5, streak.glowRadius),
      streak.colour, 0.0, clampAlpha(strength * 0.020));
    drawFlareStreak(ctx, streak.start, streak.end, streak.thickness,
      streak.colour, 0.0, clampAlpha(strength * 0.050));
    ctx.restore();
  }
  if (geometry.mode === "panavision") {
    drawFlareStreak(ctx, horizontal.start, horizontal.end,
      geometry.horizontal.thickness, tint, 0.30,
      clampAlpha(strength * 0.55));
    drawFlareStreak(ctx, vertical.start, vertical.end,
      geometry.vertical.thickness, tint, 0.50,
      clampAlpha(strength * 0.18));
    drawStenciledFlareDisc(ctx, geometry.sun.x, geometry.sun.y,
      geometry.haloRadius, tint, 0.30, clampAlpha(strength * 0.22),
      stencil.blurred);
    return;
  }
  drawStenciledFlareDisc(ctx, geometry.sun.x, geometry.sun.y,
    geometry.coreRadius, [1, 1, 1], 0.0, clampAlpha(strength * 0.50),
    stencil.blurred);
  drawFlareStreak(ctx, horizontal.start, horizontal.end,
    geometry.horizontal.thickness, tint, 0.25,
    clampAlpha(strength * 0.50));
  drawFlareStreak(ctx, vertical.start, vertical.end,
    geometry.vertical.thickness, tint, 0.25,
    clampAlpha(strength * 0.30));
  // Only the MichaelNerd ring is squashed to a 4:3 ellipse; its streaks
  // and ghost chain stay unsquished (perfect straight lines / circles).
  ctx.save();
  ctx.translate(flareCentre.x, flareCentre.y);
  ctx.scale(1.0, FLARE_VERTICAL_SQUASH);
  ctx.translate(-flareCentre.x, -flareCentre.y);
  drawFlareRing(ctx, flareCentre.x, flareCentre.y,
    geometry.ringRadius, geometry.ringThickness, tint, 0.30,
    clampAlpha(strength * 0.10));
  ctx.restore();
  const ghostCols: readonly FlareVec3[] = [
    [tint[0] + (1 - tint[0]) * 0.10,
      tint[1] + (1 - tint[1]) * 0.10, tint[2] + (1 - tint[2]) * 0.10],
    flareMix(tint, [120 / 255, 190 / 255, 255 / 255], 0.45),
    flareMix(tint, [200 / 255, 140 / 255, 255 / 255], 0.45),
  ];
  for (const ghost of geometry.ghosts) {
    const col = ghostCols[(ghost.index + (ghost.side === 1 ? 0 : 1)) % 3]!;
    // Ghost reflections share the outer ring's 4:3 aspect ratio.
    ctx.save();
    ctx.translate(ghost.x, ghost.y);
    ctx.scale(1.0, FLARE_VERTICAL_SQUASH);
    ctx.translate(-ghost.x, -ghost.y);
    if (ghost.hollow) {
      drawFlareHollowDisc(ctx, ghost.x, ghost.y, ghost.radius, col, 0.0,
        clampAlpha(strength * 0.12));
    } else {
      drawFlareDisc(ctx, ghost.x, ghost.y, ghost.radius, col, 0.0,
        clampAlpha(strength * 0.10));
    }
    ctx.restore();
  }
}

export interface PanelLensFlareSpec {
  readonly mode: LensFlare;
  readonly width: number;
  readonly height: number;
  readonly sunX: number;
  readonly sunY: number;
  readonly strength: number;
  readonly sizeScale: number;
  readonly focal: number;
  readonly centerY: number;
  readonly rollRad: number;
  readonly tint: readonly [number, number, number];
}

/** CPU flare-worker request: camera/sun/layout inputs for worker raytrace. */
export function panelFlareWorkerRequest(view: DroneView,
                                        layout: PanelProjectionLayout):
                                        FlareRenderParams | null {
  const mood = RENDER_STATE.mood;
  if (mood.brightness <= 0.001 || RENDER_STATE.flare === "none") {
    return null;
  }
  const cam = cameraOf(view, layout.centreWidth, layout.viewHeight,
    layout.centerY);
  if (layout.focal > 0) {
    cam.f = layout.focal;
  }
  const eye = cameraEyeAxes(cam);
  const sunTint: FlareVec3 = [
    mood.disc[0] / 255.0, mood.disc[1] / 255.0, mood.disc[2] / 255.0,
  ];
  return {
    active: true,
    mode: RENDER_STATE.flare,
    layout,
    eye: [cam.px, cam.py, cam.pz],
    eyeAxes: {
      forward: eye.forward,
      right: eye.right,
      up: eye.up,
    },
    sunDir: mood.sunDir,
    discSize: mood.discSize,
    brightness: RENDER_STATE.brightness,
    exposure: dynamicExposureFactor(cam, false),
    boost: GLARE_BOOST,
    sunTint: [sunTint[0], sunTint[1], sunTint[2]],
    rollRad: view.bank / 3.0,
  };
}

/** Projected sun centre on the whole cockpit panel (render-target px). */
export function panelSunTarget(view: DroneView,
                                layout: PanelProjectionLayout):
                                { readonly x: number; readonly y: number } | null {
  const cam = cameraOf(view, layout.centreWidth, layout.viewHeight,
    layout.centerY);
  if (layout.focal > 0) {
    cam.f = layout.focal;
  }
  const eye = cameraEyeAxes(cam);
  const dirEye = worldToEye(eye, RENDER_STATE.mood.sunDir);
  const panel = projectDirectionToPanel(dirEye, layout);
  return panel === null ? null : { x: panel[0], y: panel[1] };
}

/** Current whole-panel lens flare parameters for the Flare Renderer Worker. */
export function panelLensFlareSpec(view: DroneView,
                                   layout: PanelProjectionLayout):
                                   PanelLensFlareSpec | null {
  const mood = RENDER_STATE.mood;
  const visibility = flareVisibility;
  if (mood.brightness <= 0.001 || RENDER_STATE.flare === "none"
      || visibility === null || visibility.scale <= 0.0) {
    return null;
  }
  if (!visibility.centerHit) {
    return null;
  }
  const cam = cameraOf(view, layout.centreWidth, layout.viewHeight,
    layout.centerY);
  if (layout.focal > 0) {
    cam.f = layout.focal;
  }
  const align = sunAlign(cam);
  if (align <= 0.05) {
    return null;
  }
  const strength = lensFlareStrengthSafe(align, mood.discSize, cam)
    * flareRayStrength(visibility.centerHit, visibility.edgeHits);
  if (strength <= 0.0) {
    return null;
  }
  const eye = cameraEyeAxes(cam);
  const sunDir = mood.sunDir;
  const dirEye = worldToEye(eye, sunDir);
  const panel = projectDirectionToPanel(dirEye, layout);
  if (panel === null) {
    return null;
  }
  const sunTint: FlareVec3 = [
    mood.disc[0] / 255.0, mood.disc[1] / 255.0, mood.disc[2] / 255.0,
  ];
  const tint = flareTintFor(RENDER_STATE.flare, sunTint);
  return {
    mode: RENDER_STATE.flare,
    width: layout.viewWidth,
    height: layout.viewHeight,
    sunX: panel[0],
    sunY: panel[1],
    strength,
    sizeScale: visibility.scale,
    focal: layout.focal,
    centerY: layout.viewHeight * 0.5,
    rollRad: view.bank / 3.0,
    tint: [tint[0], tint[1], tint[2]],
  };
}

/** Draw the whole-panel 2D lens flare at its projected camera-space X,Y. */
export function drawPanelLensFlare(canvas: HTMLCanvasElement | null,
                                   view: DroneView,
                                   layout: PanelProjectionLayout): void {
  if (canvas === null) {
    return;
  }
  const ctx = fitCanvas(canvas);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const spec = panelLensFlareSpec(view, layout);
  if (spec === null) {
    return;
  }
  const geometry = lensFlareGeometry(spec.mode,
    spec.sunX, spec.sunY, W, H, 1.0, spec.sizeScale, spec.focal,
    H * 0.5, view.bank / 3.0);
  if (geometry === null) {
    return;
  }
  const cam = cameraOf(view, layout.centreWidth, layout.viewHeight,
    layout.centerY);
  if (layout.focal > 0) {
    cam.f = layout.focal;
  }
  const sunDir = RENDER_STATE.mood.sunDir;
  const tint: FlareVec3 = [spec.tint[0], spec.tint[1], spec.tint[2]];
  const prev = ctx.globalCompositeOperation;
  ctx.globalCompositeOperation = "lighter";
  drawFlareGeometry(ctx, geometry, tint, spec.strength, cam, sunDir);
  ctx.globalCompositeOperation = prev;
}

function lensFlareStrengthSafe(align: number, discSize: number,
                               cam: Camera): number {
  return lensFlareStrength(align, discSize, dynamicExposureFactor(cam, false),
    RENDER_STATE.brightness, GLARE_BOOST);
}

/** One cloud: a cluster of soft puffs at its fixed world spot, its flat
 *  grey base shaded — 80% TRANSPARENT (a faint veil, not a whiteout) and
 *  three times the cluster radius, drawn behind anything nearer. */
function pushCloud(objects: WorldObject[], cam: Camera, c: CloudSpot): void {
  const dist = Math.hypot(c.x - cam.px, c.y - cam.py, c.alt - cam.pz);
  const cr = (c.r * cam.f) / dist;          // the cluster's projected radius
  if (cr < 2.0) {
    return;                                  // sub-pixel fluff
  }
  const p = projectPoint(cam, c.x, c.y, c.alt);
  if (p === null) {
    return;
  }
  if (p[0] < -cr * 3.0 || p[0] > cam.W + cr * 3.0
      || p[1] < -cr * 3.0 || p[1] > cam.H + cr * 3.0) {
    return;                                  // off the windshield
  }
  const fade = Math.max(0.0, 1.0 - dist / 32000.0);   // melts into the haze
  if (fade <= 0.02) {
    return;
  }
  objects.push({
    depth: dist,
    draw: (ctx) => {
      // the mood's tint: the cloud tops wear it (sunrise = pink)
      const cloud = RENDER_STATE.mood.cloud;
      const base = [Math.round(cloud[0] * 0.79), Math.round(cloud[1] * 0.83), Math.round(cloud[2] * 0.88)];
      // the puff layout: along the wind axis, deterministic per cloud
      const wind = hash01(c.seedX, c.seedY, 41) * Math.PI;
      const ax = Math.cos(wind);
      const ay = Math.sin(wind);
      for (let k = 0; k < 4; k++) {
        const off = (k - 1.5) * 0.42;                 // along the wind
        const jitterY = (hash01(c.seedX + k, c.seedY, 42) - 0.5) * 0.5;
        const jitterR = 0.45 + 0.20 * hash01(c.seedX, c.seedY + k, 43);
        const bx = p[0] + ax * off * cr;
        const by = p[1] + ay * off * cr * 0.4 + jitterY * cr * 0.3;
        const br = cr * jitterR;
        const grad = ctx.createRadialGradient(bx, by - br * 0.15, 0.0,
                                              bx, by, br);
        grad.addColorStop(0.0, `rgba(${cloud[0]},${cloud[1]},${cloud[2]},${(0.15 * fade).toFixed(3)})`);
        grad.addColorStop(1.0, `rgba(${cloud[0]},${cloud[1]},${cloud[2]},0)`);
        ctx.fillStyle = grad;
        ctx.fillRect(bx - br, by - br, br * 2.0, br * 2.0);
      }
      // the flat grey base — the cloud's own shadow on itself
      const grad = ctx.createRadialGradient(p[0], p[1] + cr * 0.22, 0.0,
                                            p[0], p[1] + cr * 0.22, cr * 0.9);
      grad.addColorStop(0.0, `rgba(${base[0]},${base[1]},${base[2]},${(0.06 * fade).toFixed(3)})`);
      grad.addColorStop(1.0, `rgba(${base[0]},${base[1]},${base[2]},0)`);
      ctx.fillStyle = grad;
      ctx.fillRect(p[0] - cr, p[1] - cr * 0.7, cr * 2.0, cr * 1.8);
    },
  });
}

/** Draw solid landscape objects on the normal-blend object layer:
 *  tower, painter trees/boulders (CPU path) and hamlet houses, with
 *  ground shadows first and far-to-near painter sorting. The CPU
 *  fallback stays a 2D painter; the near-field L-system seed/LOD laws
 *  are mirrored through Flora.detailSeed/treeLodDepth/grassLodLeaves/
 *  boulderLodLevel (no CPU 3D branch geometry). */
function drawSolidObjects(ctx: CanvasRenderingContext2D, cam: Camera,
                          withTrees: boolean): void {
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1.0;
  const objects: WorldObject[] = [];
  pushTower(objects, cam);
  if (withTrees) {
    const trees: TreeSpot[] = [];
    flora.treesNear(cam.px - 2000.0, cam.py - 2000.0,
                    cam.px + 2000.0, cam.py + 2000.0, trees);
    for (const t of trees) {
      pushTree(objects, cam, t);
    }
    const boulders: BoulderSpot[] = [];
    flora.bouldersNear(cam.px - 2000.0, cam.py - 2000.0,
                       cam.px + 2000.0, cam.py + 2000.0, boulders);
    for (const b of boulders) {
      pushBoulder(objects, cam, b);
    }
  }
  const houses: HouseSpot[] = [];
  flora.housesNear(cam.px - 2000.0, cam.py - 2000.0,
                   cam.px + 2000.0, cam.py + 2000.0, houses);
  for (const h of houses) {
    pushHouse(objects, cam, h);
  }
  for (const o of objects) {
    if (o.shadow !== undefined) {
      o.shadow(ctx, cam);
    }
  }
  objects.sort((a, b) => b.depth - a.depth);
  for (const o of objects) {
    o.draw(ctx, cam);
  }
  ctx.restore();
}

/** Draw clouds on the additive light layer, far to near. */
function drawCloudLayer(ctx: CanvasRenderingContext2D, cam: Camera): void {
  const clouds: CloudSpot[] = [];
  flora.cloudsNear(cam.px - 8000.0, cam.py - 8000.0,
                   cam.px + 8000.0, cam.py + 8000.0, clouds);
  const objects: WorldObject[] = [];
  for (const c of clouds) {
    pushCloud(objects, cam, c);
  }
  objects.sort((a, b) => b.depth - a.depth);
  for (const o of objects) {
    o.draw(ctx, cam);
  }
}

/** Tower collision boxes for the light/occlusion corridor queries. */
let towerColliderCache: ObstacleCollider[] | null = null;
function towerObstacleColliders(): ObstacleCollider[] {
  if (towerColliderCache === null) {
    const towerZ = ground.heightAt(CONTROL_TOWER_POSITION.x,
                                   CONTROL_TOWER_POSITION.y);
    towerColliderCache = CONTROL_TOWER_BOXES.map((box) =>
      boxObstacle(`tower_${box.id}`, "tower", box.x, box.y,
        towerZ + box.baseZ, box.width, box.depth, box.height));
  }
  return towerColliderCache;
}

/** Gather the solid colliders along the eye-to-target sight corridor:
 *  the tower boxes plus deterministic trees, boulders and houses sampled
 *  in small boxes along the segment. Deduplicated per sight line. */
function blockersAlongSight(cam: Camera,
                            target: SightVec3): ObstacleCollider[] {
  const out: ObstacleCollider[] = [...towerObstacleColliders()];
  const length = Math.hypot(target[0] - cam.px, target[1] - cam.py);
  const steps = Math.max(1, Math.ceil(length / 48.0));
  const seen = new Set<string>();
  const trees: TreeSpot[] = [];
  const boulders: BoulderSpot[] = [];
  const houses: HouseSpot[] = [];
  const pad = 18.0;
  for (let i = 0; i <= steps; i++) {
    const f = i / steps;
    const sx = cam.px + (target[0] - cam.px) * f;
    const sy = cam.py + (target[1] - cam.py) * f;
    trees.length = 0;
    flora.treesNear(sx - pad, sy - pad, sx + pad, sy + pad, trees);
    for (const tree of trees) {
      const key = `t:${tree.x.toFixed(2)}:${tree.y.toFixed(2)}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      const baseZ = ground.heightAt(tree.x, tree.y);
      const trunkRadius = Math.max(0.35, Math.min(0.8, tree.r * 0.16));
      out.push(cylinderObstacle(`${key}_trunk`, "tree", tree.x, tree.y,
        baseZ, trunkRadius, tree.h * 0.65));
      out.push(sphereObstacle(`${key}_canopy`, "tree", tree.x, tree.y,
        baseZ + tree.h * 0.68, tree.r * 0.85));
    }
    boulders.length = 0;
    flora.bouldersNear(sx - pad, sy - pad, sx + pad, sy + pad, boulders);
    for (const boulder of boulders) {
      const key = `b:${boulder.x.toFixed(2)}:${boulder.y.toFixed(2)}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      const baseZ = ground.heightAt(boulder.x, boulder.y);
      out.push(sphereObstacle(key, "boulder", boulder.x, boulder.y,
        baseZ + boulder.h * 0.5,
        Math.max(0.6, Math.min(boulder.r, boulder.h))));
    }
    houses.length = 0;
    flora.housesNear(sx - pad, sy - pad, sx + pad, sy + pad, houses);
    for (const house of houses) {
      const key = `h:${Math.round(house.x)}:${Math.round(house.y)}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      const baseZ = ground.heightAt(house.x, house.y);
      out.push(boxObstacle(key, "house", house.x, house.y, baseZ,
        house.w, house.d, house.wallH + house.roofH));
    }
  }
  return out;
}

/** Terrain + solid-object ray blocker for one sight corridor. */
function airportSightBlocked(blockers: readonly ObstacleCollider[]):
    SightRayBlocked {
  return (origin, direction, maxDistance) => {
    const hit = ground.intersectRay(origin[0], origin[1], origin[2],
      direction[0], direction[1], direction[2]);
    if (hit !== null && hit > 0.05 && hit < maxDistance) {
      return true;
    }
    for (const collider of blockers) {
      if (segmentBlockedByCollider(origin[0], origin[1], origin[2],
        direction[0], direction[1], direction[2], maxDistance, collider)) {
        return true;
      }
    }
    return false;
  };
}

/** Airport night/dusk/dawn lighting: blue taxiway edges, green taxiway
 *  centrelines, runway edge/threshold/end lights and apron floodlight
 *  pools. Only glows/pools are additive post-effects; poles are solid
 *  geometry (GPU structure clump, or CPU source-over strokes here) and
 *  every light effect is feathered by terrain + object occlusion. */
function drawAirportLights(ctx: CanvasRenderingContext2D, cam: Camera,
                           drawPoles = true): void {
  const level = airportLightLevel(RENDER_STATE.tod);
  if (level <= 0.001) {
    return;
  }
  const eye: SightVec3 = [cam.px, cam.py, cam.pz];
  if (drawPoles) {
    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    for (const pole of AIRPORT_FLOOD_POLES) {
      const baseZ = ground.heightAt(pole.x, pole.y);
      const base = projectPoint(cam, pole.x, pole.y, baseZ);
      const top = projectPoint(cam, pole.x, pole.y, baseZ + pole.height);
      if (base === null || top === null) {
        continue;
      }
      const depth = (pole.x - cam.px) * cam.fx
        + (pole.y - cam.py) * cam.fy + (baseZ - cam.pz) * cam.fz;
      if (depth < 2.0) {
        continue;
      }
      const target: SightVec3 = [pole.x, pole.y,
        baseZ + pole.height * 0.5];
      const mask = occludedMaskFor(eye, target, 1.2,
        blockersAlongSight(cam, target));
      if (mask <= 0.001) {
        continue;
      }
      ctx.strokeStyle =
        `rgba(150,158,166,${(0.55 * level * mask).toFixed(3)})`;
      ctx.lineWidth = Math.max(1.0, Math.min(3.0, cam.f * 0.28 / depth));
      ctx.beginPath();
      ctx.moveTo(base[0], base[1]);
      ctx.lineTo(top[0], top[1]);
      ctx.stroke();
    }
    ctx.restore();
  }
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (const light of AIRPORT_LIGHTS) {
    const p = projectPoint(cam, light.x, light.y, light.z);
    if (p === null) {
      continue;
    }
    const [sx, sy] = p;
    if (sx < -120 || sx > cam.W + 120 || sy < -120 || sy > cam.H + 120) {
      continue;
    }
    const depth = (light.x - cam.px) * cam.fx
      + (light.y - cam.py) * cam.fy + (light.z - cam.pz) * cam.fz;
    if (depth < 2.0) {
      continue;
    }
    const target: SightVec3 = [light.x, light.y, light.z];
    const sightRadius = light.radius !== undefined ? light.radius : 4.8;
    const mask = occludedMaskFor(eye, target, sightRadius,
      blockersAlongSight(cam, target));
    if (mask <= 0.001) {
      continue;
    }
    const [r, g, b] = light.color;
    if (light.radius !== undefined) {
      const rpx = Math.max(4.0, Math.min(400.0,
        cam.f * light.radius / depth));
      const grad = ctx.createRadialGradient(sx, sy, 0.0, sx, sy, rpx);
      grad.addColorStop(0.0,
        `rgba(${r},${g},${b},${(0.24 * level * mask).toFixed(3)})`);
      grad.addColorStop(1.0, `rgba(${r},${g},${b},0)`);
      ctx.fillStyle = grad;
      ctx.fillRect(sx - rpx, sy - rpx, rpx * 2.0, rpx * 2.0);
      continue;
    }
    const radius = Math.max(1.2, Math.min(7.0, cam.f * 1.5 / depth));
    const halo = radius * 3.2;
    const grad = ctx.createRadialGradient(sx, sy, 0.0, sx, sy, halo);
    grad.addColorStop(0.0,
      `rgba(${r},${g},${b},${(0.85 * level * mask).toFixed(3)})`);
    grad.addColorStop(0.35,
      `rgba(${r},${g},${b},${(0.35 * level * mask).toFixed(3)})`);
    grad.addColorStop(1.0, `rgba(${r},${g},${b},0)`);
    ctx.fillStyle = grad;
    ctx.fillRect(sx - halo, sy - halo, halo * 2.0, halo * 2.0);
    ctx.fillStyle =
      `rgba(255,255,255,${(0.65 * level * mask).toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(0.8, radius * 0.45), 0, 2.0 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}

/** One sight-corridor occlusion mask: terrain + colliders, feathered. */
function occludedMaskFor(eye: SightVec3, target: SightVec3, radius: number,
                         blockers: readonly ObstacleCollider[]): number {
  return occludedMaskOf(eye, target, radius,
    airportSightBlocked(blockers));
}

/** Legacy combined helper: solid objects then clouds on one context. */
function drawWorldObjects(ctx: CanvasRenderingContext2D, cam: Camera,
                          withTrees: boolean): void {
  drawSolidObjects(ctx, cam, withTrees);
  drawCloudLayer(ctx, cam);
}

/** The HDG tape across the top: ticks and cardinal letters, the current
 * heading boxed at the centre. */
/** Bottom edge of the HUD heading indication (tape + heading box), px. */
export const HEADING_INDICATION_BOTTOM = 30;

function drawHeadingTape(ctx: CanvasRenderingContext2D, W: number,
                         heading: number): void {
  const h = 18;
  const pxPerDeg = 2.2;
  ctx.fillStyle = "rgba(2,6,12,0.62)";
  ctx.fillRect(0, 0, W, h);
  const hdg = (((heading * 180 / Math.PI) % 360) + 360) % 360;
  ctx.font = "10px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "center";
  for (let d = 0; d < 360; d += 10) {
    let rel = d - hdg;
    for (let guard = 0;
         guard < MAX_ANGLE_WRAP_STEPS && rel > 180; guard++) rel -= 360;
    for (let guard = 0;
         guard < MAX_ANGLE_WRAP_STEPS && rel < -180; guard++) rel += 360;
    const x = W / 2 + rel * pxPerDeg;
    if (x < 4 || x > W - 4) {
      continue;
    }
    const major = d % 30 === 0;
    ctx.strokeStyle = "rgba(160,220,245,0.8)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, h);
    ctx.lineTo(x, h - (major ? 8 : 4));
    ctx.stroke();
    if (major) {
      const cardinals: Record<number, string> = { 0: "N", 90: "E", 180: "S", 270: "W" };
      ctx.fillStyle = "rgba(160,220,245,0.9)";
      ctx.fillText(cardinals[d] ?? String(d / 10), x, h - 10);
    }
  }
  ctx.fillStyle = "#040a12";
  ctx.fillRect(W / 2 - 17, h - 1, 34, 13);
  ctx.strokeStyle = "#35d0ff";
  ctx.strokeRect(W / 2 - 16.5, h - 0.5, 33, 12);
  ctx.fillStyle = "#35d0ff";
  ctx.font = "bold 12px Rajdhani, 'SF Mono', monospace";
  ctx.fillText(`${String(Math.round(hdg) % 360).padStart(3, "0")}\u00b0`, W / 2, h + 9);
  ctx.textAlign = "left";
}

/** The ASI tape on the left edge: a vertical mph ladder with the current
 * speed boxed at mid-height. */
function drawSpeedTape(ctx: CanvasRenderingContext2D, W: number, H: number,
                       mph: number, centerY?: number): void {
  const w = 34;
  const top = 30;
  const bot = H - 6;
  ctx.fillStyle = "rgba(2,6,12,0.62)";
  ctx.fillRect(0, top, w, bot - top);
  const midY = centerY !== undefined
    ? Math.max(top + 18, Math.min(bot - 18, centerY)) : (top + bot) / 2;
  const pxPerMph = 1.6;
  ctx.font = "10px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "right";
  for (let v = 0; v <= 170; v += 10) {
    const y = midY - (v - mph) * pxPerMph;
    if (y < top + 2 || y > bot - 2) {
      continue;
    }
    const major = v % 20 === 0;
    ctx.strokeStyle = "rgba(160,220,245,0.8)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w, y);
    ctx.lineTo(w - (major ? 9 : 4), y);
    ctx.stroke();
    if (major) {
      ctx.fillStyle = "rgba(160,220,245,0.9)";
      ctx.fillText(String(v), w - 11, y + 3);
    }
  }
  ctx.fillStyle = "#040a12";
  ctx.fillRect(0, midY - 9, w + 16, 18);
  ctx.strokeStyle = "#35d0ff";
  ctx.strokeRect(0.5, midY - 8.5, w + 15, 17);
  ctx.fillStyle = "#35d0ff";
  ctx.font = "bold 14px Rajdhani, 'SF Mono', monospace";
  ctx.fillText(mph.toFixed(0), w + 12, midY + 4);
  ctx.textAlign = "left";
}

/** The ALT tape on the right edge, with the VSI segment beside it: a thick
 * bar that drops below the zero line for a sink and rises for a climb. */
function drawAltTape(ctx: CanvasRenderingContext2D, W: number, H: number,
                     altFt: number, vsHundreds: number,
                     centerY?: number): void {
  const w = 34;
  const x0 = W - w;
  const top = 30;
  const bot = H - 6;
  ctx.fillStyle = "rgba(2,6,12,0.62)";
  ctx.fillRect(x0, top, w, bot - top);
  const midY = centerY !== undefined
    ? Math.max(top + 18, Math.min(bot - 18, centerY)) : (top + bot) / 2;
  const pxPerFt = 0.16;
  ctx.font = "10px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "left";
  const base = Math.round(altFt / 100) * 100;
  for (let v = base - 1200; v <= base + 1200; v += 100) {
    const y = midY - (v - altFt) * pxPerFt;
    if (y < top + 2 || y > bot - 2) {
      continue;
    }
    const major = v % 200 === 0;
    ctx.strokeStyle = "rgba(160,220,245,0.8)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x0 + (major ? 9 : 4), y);
    ctx.stroke();
    if (major) {
      ctx.fillStyle = "rgba(160,220,245,0.9)";
      ctx.fillText(String(v), x0 + 11, y + 3);
    }
  }
  // current altitude box (opens inward)
  ctx.fillStyle = "#040a12";
  ctx.fillRect(x0 - 16, midY - 9, w + 16, 18);
  ctx.strokeStyle = "#35d0ff";
  ctx.strokeRect(x0 - 15.5, midY - 8.5, w + 15, 17);
  ctx.fillStyle = "#35d0ff";
  ctx.font = "bold 13px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "right";
  ctx.fillText(altFt.toFixed(0), x0 + w - 2, midY + 4);
  ctx.textAlign = "left";

  // VSI: the thick vertical segment beside the tape, zero at mid-height
  const vx = x0 - 22;                       // segment centre
  const vTop = midY - 66;
  const vBot = midY + 66;
  const clampV = Math.max(-16.0, Math.min(16.0, vsHundreds));
  const dy = clampV * (66.0 / 16.0);        // px, positive = climb
  ctx.strokeStyle = "rgba(70,115,140,0.5)";
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(vx, vTop);
  ctx.lineTo(vx, vBot);
  ctx.stroke();
  ctx.setLineDash([]);
  const y0 = Math.min(midY, midY - dy);
  const y1 = Math.max(midY, midY - dy);
  ctx.fillStyle = Math.abs(vsHundreds) < 0.05 ? "rgba(53,208,255,0.35)" : "#35d0ff";
  ctx.fillRect(vx - 4, y0, 8, Math.max(1.0, y1 - y0));
  // the zero notch: a solid bright tick across the segment at zero climb,
  // drawn over the bar so level flight reads at a glance
  ctx.strokeStyle = "#d0ecff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(vx - 7, midY);
  ctx.lineTo(vx + 7, midY);
  ctx.stroke();
  ctx.fillStyle = "rgba(160,220,245,0.75)";
  ctx.font = "9px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "center";
  ctx.fillText("VSI", vx, vBot + 9);
  ctx.fillText(`${vsHundreds >= 0 ? "+" : ""}${vsHundreds.toFixed(1)}`, vx, vTop - 3);
  ctx.textAlign = "left";
}
/**
 * The flight path marker: the classic HUD velocity-vector symbol — a
 * circle with wings and a tail — drawn where the aircraft's velocity
 * vector points, projected through the camera like everything else in
 * the world, so it rides the horizon under bank and shows the gap
 * between where the machine is GOING and where the nose points: angle of
 * attack and sideslip, at a glance.
 */
function drawFlightPathMarker(ctx: CanvasRenderingContext2D, s: DroneView,
                              cam: Camera): void {
  const speed = Math.hypot(s.velX, s.velY, s.vs);
  if (speed < 1.0) {
    return;                                   // no velocity to point at
  }
  const at = projectDir(cam, s.velX / speed, s.velY / speed, s.vs / speed);
  if (at === null) {
    return;                                   // the flight path is behind us
  }
  const [fx, fy] = at;
  if (fx < -10 || fx > cam.W + 10 || fy < -10 || fy > cam.H + 10) {
    return;                                   // off the windshield
  }
  const r = 4.5;
  ctx.lineCap = "round";
  for (const [colour, width] of [["#040a12", 4.0], ["#35d0ff", 2.0]] as const) {
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.arc(fx, fy, r, 0, 2 * Math.PI);       // the circle
    ctx.moveTo(fx - r - 5.0, fy);             // the wings
    ctx.lineTo(fx - r, fy);
    ctx.moveTo(fx + r, fy);
    ctx.lineTo(fx + r + 5.0, fy);
    ctx.moveTo(fx, fy - r);                   // the tail
    ctx.lineTo(fx, fy - r - 5.0);
    ctx.stroke();
  }
  ctx.lineCap = "butt";
}

/**
 * The cockpit square: ADI horizon card, traffic, flight + engine gauges.
 *
 * THE EXECUTOR SEAM: when a GPU WorldRenderer is handed in and ready,
 * it renders the world (sky, terrain quads, the instanced forest) into
 * the canvas stack's world layer and this canvas carries only the HUD
 * ink — the pitch ladder, the tapes, the marker, the 2D overlays; the
 * CPU path (the pixel-exact reference, and the only path the headless
 * harness ever sees) renders the world right here, as it always has.
 */
export function drawCockpitView(canvas: HTMLCanvasElement,
                                _title: string | undefined,
                                view: DroneView, others: readonly DroneView[],
                                foot: string, _titleEl?: HTMLElement,
                                footEl?: HTMLElement,
                                world?: WorldRenderer | null,
                                lightCanvas?: HTMLCanvasElement | null,
                                focal?: number,
                                glareCanvas?: HTMLCanvasElement | null,
                                objectsCanvas?: HTMLCanvasElement | null,
                                centerY?: number): void {
  const ctx = fitCanvas(canvas);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  ctx.clearRect(0, 0, W, H);
  const s = view;
  // The camera: attached to this drone — it moves and rotates with the
  // airframe; the viewport (the canvas) stays fixed, and everything below
  // is transformed INTO it by the one standard projection.
  const cam = cameraOf(s, W, H, centerY);
  // THE WINDSHIELD'S SHARED FOCAL: the curved view's three panes share
  // ONE projection scale — the whole view spans the 90° law, so each
  // pane carries its own slice at the same px-per-degree (a pane alone
  // would zoom; the shared focal keeps the seams continuous)
  if (focal !== undefined && focal > 0) {
    cam.f = focal;
  }

  // THE PILOT'S IRIS (HDR adaptation): one reflex per frame — the eye
  // tightens toward the sun and the whole world dims by its exposure
  // (the GPU uniform's extras.y; the CPU compose and the light ink
  // read the same number)
  iris.update(sunAlign(cam));
  const visibility = updateSunFlareVisibility(cam);

  // THE LIGHT LAYER: sun, flare and glare ink — drawn on the light
  // canvas (composited ADDITIVE/plus-lighter between the world and
  // the HUD) when the world rendered on its own canvas below, or
  // drawn right here with the lighter composite when the CPU path
  // painted the world into THIS canvas (its sun/glare already add).
  // The layer takes ALL light ink, both paths — one owner.
  const lightCtx = lightCanvas !== null && lightCanvas !== undefined
    ? fitCanvas(lightCanvas)
    : null;
  if (lightCtx !== null) {
    lightCtx.clearRect(0, 0, lightCanvas!.clientWidth,
                       lightCanvas!.clientHeight);
  }
  // THE GLARE LAYER: its own canvas above the world, HUD and console —
  // glare is rendered separately on top of everything.
  const glareCtx = glareCanvas !== null && glareCanvas !== undefined
    ? fitCanvas(glareCanvas)
    : null;
  if (glareCtx !== null) {
    glareCtx.clearRect(0, 0, glareCanvas!.clientWidth,
                       glareCanvas!.clientHeight);
  }
  const objectCtx = objectsCanvas !== null && objectsCanvas !== undefined
    ? fitCanvas(objectsCanvas)
    : null;
  if (objectCtx !== null) {
    objectCtx.clearRect(0, 0, objectsCanvas!.clientWidth,
                        objectsCanvas!.clientHeight);
  }

  // the windshield: the GPU pipeline renders the world layer when it
  // is handed in and ready; otherwise the CPU path — the per-pixel
  // march, sky, sun and all — fills the WHOLE square right here
  const gpuWorld = world !== null && world !== undefined
                   && world.ready;
  const aircraftLights = s.headlightsOn ? c172HeadlightSpots({
    x: s.x, y: s.y, z: s.z,
    fwdX: s.fwdX, fwdY: s.fwdY, fwdZ: s.fwdZ,
    leftX: s.leftX, leftY: s.leftY, leftZ: s.leftZ,
    upX: s.upX, upY: s.upY, upZ: s.upZ,
    pitch: s.pitch,
  }, aircraftHeadlightLevel(RENDER_STATE.tod), true) : [];
  // THE HUD GLASS: additive only when the world lives on its own
  // canvas below (GPU path) — then the HUD ink ADDS to the world.
  // On the CPU path THIS canvas holds the opaque world itself, so it
  // must composite normally (adding it would double-brighten).
  canvas.style.mixBlendMode = gpuWorld ? "plus-lighter" : "normal";
  canvas.style.zIndex = gpuWorld ? "4" : "1";
  if (gpuWorld) {
    const eyeHeight = cam.pz - ground.heightAt(cam.px, cam.py);
    world!.setFlareScale(visibility.scale);
    world!.setFlareCenter(visibility.center);
    world!.setGlare(glareAmount(cam, world!.featuresOf.glare));
    world!.setExposure(dynamicExposureFactor(cam, world!.featuresOf.glare));
    world!.setAircraftLights(aircraftLights);
    world!.setStructures(structureInstancesOf(flora, ground,
      cam.px, cam.py, RENDER_STATE.tod));
    world!.renderFrame(cam, eyeHeight);    // the sun and glare veil: light ink on the additive layer
    // — the sky's own glow family, ADDED to the world's own glare.
    // The 2D lens flare is drawn once on the whole-panel flareCanvas
    // after all panes have rendered (camera-space, not in-space).
    const ink = lightCtx ?? ctx;
    if (ink === ctx) {
      ctx.globalCompositeOperation = "lighter";
    }
    if (world!.featuresOf.glare) {
      drawSunGlare(glareCtx ?? ink, cam, visibility.scale,
        visibility.center);
    }
    if (ink === ctx) {
      ctx.globalCompositeOperation = "source-over";
    }
  } else {
    drawWorld(ctx, cam, aircraftLights);
    // the CPU reference path: the sun, flare and glare add onto the
    // world painted in THIS canvas (their own lighter composite)
    drawSun(ctx, cam, visibility.scale, visibility.center);
    if (groundRender.glare) {
      drawSunGlare(glareCtx ?? ctx, cam, visibility.scale,
        visibility.center);
    }
  }

  // world overlays, projected through the same camera
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, W, H);
  ctx.clip();
  const heading = Math.atan2(s.fwdY, s.fwdX);
  // two directions along a constant-elevation line, spread apart in
  // azimuth: the horizon (elev 0) and each pitch-ladder rung
  const horizon = (elev: number, spread: number):
      [number, number, number, number] | null => {
    const ce = Math.cos(elev);
    const azL = heading + spread;   // CCW (+heading) is left in FLU
    const azR = heading - spread;
    const pl = projectDir(cam, ce * Math.cos(azL), ce * Math.sin(azL), Math.sin(elev));
    const pr = projectDir(cam, ce * Math.cos(azR), ce * Math.sin(azR), Math.sin(elev));
    if (pl === null || pr === null) {
      return null;
    }
    return [pl[0], pl[1], pr[0], pr[1]];
  };
  // no horizon line is drawn: the ground's far haze and the sky's fog
  // band are the SAME pale colour, so the world melts at the horizon —
  // the pitch ladder below is the attitude reference
  // pitch ladder: the world's elevation rungs, every 10° from −90° up to
  // +90° — the full range. Zero is the horizon itself: the world melts
  // into haze there, so the ladder is the only attitude reference.
  ctx.strokeStyle = "rgba(170,232,255,0.55)";
  ctx.fillStyle = "rgba(170,232,255,0.75)";
  ctx.font = "10px Rajdhani, 'SF Mono', monospace";
  ctx.lineWidth = 1;
  for (let d = -90; d <= 90; d += 10) {
    if (d === 0) {
      continue;                               // the haze line is the 0° rung
    }
    const rung = horizon((d * Math.PI) / 180, 0.6);
    if (rung === null) {
      continue;                               // this rung is behind us
    }
    const midX = (rung[0] + rung[2]) / 2;
    const midY = (rung[1] + rung[3]) / 2;
    const ex = rung[2] - rung[0];
    const ey = rung[3] - rung[1];
    const el = Math.hypot(ex, ey);
    if (el < 1e-6) {
      continue;
    }
    const ux = ex / el;
    const uy = ey / el;
    const half = Math.abs(d) === 20 ? 26 : 15;
    ctx.beginPath();
    ctx.moveTo(midX - ux * half, midY - uy * half);
    ctx.lineTo(midX - ux * 6, midY - uy * 6);
    ctx.moveTo(midX + ux * 6, midY + uy * 6);
    ctx.lineTo(midX + ux * half, midY + uy * half);
    ctx.stroke();
    ctx.fillText(String(d), midX + ux * (half + 4), midY + uy * (half + 4) + 3);
  }
  // Solid scenery is depth-tested in the GPU world pass; only the CPU
  // fallback paints it as 2D polygons, with terrain-ray occlusion.
  // Clouds and airport light effects stay on the additive light layer.
  if (!gpuWorld) {
    drawSolidObjects(ctx, cam, true);
  }
  const glowTarget = gpuWorld ? (lightCtx ?? ctx) : ctx;
  drawCloudLayer(glowTarget, cam);
  drawAirportLights(glowTarget, cam, !gpuWorld);
  // traffic: other drones in the forward view
  ctx.font = "10px Rajdhani, 'SF Mono', monospace";
  for (const other of others) {
    if (!other.alive) {
      continue;
    }
    const at = projectPoint(cam, other.x, other.y, other.z);
    if (at === null) {
      continue;
    }
    const [tx, ty] = at;
    if (tx < -20 || tx > W + 20 || ty < -20 || ty > H + 20) {
      continue;
    }
    const range = Math.hypot(other.x - s.x, other.y - s.y, other.z - s.z);
    if (range < 1.0) {
      continue;
    }
    const size = Math.max(3.0, Math.min(9.0, 260.0 / range));
    const dz = other.z - s.z;
    ctx.fillStyle = dz > 2 ? "#9fd8ff" : dz < -2 ? "#ffb066" : "#dff2fc";
    ctx.beginPath();
    ctx.moveTo(tx, ty - size);
    ctx.lineTo(tx + size * 0.7, ty + size * 0.6);
    ctx.lineTo(tx - size * 0.7, ty + size * 0.6);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "rgba(170,225,250,0.7)";
    ctx.fillText(`${Math.round(range)}m`, tx + size + 2, ty + 3);
  }
  // flight path marker: rides the world, not the frame
  drawFlightPathMarker(ctx, s, cam);
  ctx.restore();                              // un-clip
  if (s.headlightsOn) {
    ctx.fillStyle = "#ffd98a";
    ctx.font = "600 10px Rajdhani, 'SF Mono', monospace";
    ctx.fillText("LIGHTS ON", 10, 18);
  }

  // the fixed HUD: painted on the glass, not in the world
  const cx = W / 2;
  const cy = cam.cy;
  const R = Math.min(W, H) * 0.33;

  // fixed centre symbol: the miniature airplane ''''\/\/'''' — wing bars
  // flanking the W waterline, the airframe's own reference on the glass
  ctx.strokeStyle = "#ffb84a";
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  // left wing bar, the W (down, up, down, up), right wing bar
  ctx.moveTo(cx - 34, cy);
  ctx.lineTo(cx - 22, cy);
  ctx.lineTo(cx - 11, cy + 8);
  ctx.lineTo(cx, cy);
  ctx.lineTo(cx + 11, cy + 8);
  ctx.lineTo(cx + 22, cy);
  ctx.lineTo(cx + 34, cy);
  // wingtip fences
  ctx.moveTo(cx - 34, cy);
  ctx.lineTo(cx - 34, cy - 5);
  ctx.moveTo(cx + 34, cy);
  ctx.lineTo(cx + 34, cy - 5);
  ctx.stroke();
  ctx.lineJoin = "miter";
  ctx.lineCap = "butt";

  // the ADI: a bright reference circle carrying the BANK SCALE — a notch
  // every 5°, longer notches at 15/30/60°, and the CARDINAL marks 0/45/90°
  // BIGGER and THICKER — all 65% transparent, drawn in the HUD's ink (the
  // same pale blue as the rest of its text); the amber bank pointer rides
  // the card against it
  ctx.strokeStyle = "rgba(170,232,255,0.35)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, 2 * Math.PI);
  ctx.stroke();
  const BANK_MAJOR = new Set([15, 30, 60]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let a = -90; a <= 90; a += 5) {
    const aa = Math.abs(a);
    if (aa === 0 || aa === 45 || aa === 90) {
      continue;                        // the cardinals get their own pass
    }
    const len = BANK_MAJOR.has(aa) ? 10 : 5;
    const th = (a * Math.PI) / 180 - Math.PI / 2;   // angles from the top
    ctx.moveTo(cx + Math.cos(th) * R, cy + Math.sin(th) * R);
    ctx.lineTo(cx + Math.cos(th) * (R - len), cy + Math.sin(th) * (R - len));
  }
  ctx.stroke();
  ctx.lineWidth = 3;
  ctx.beginPath();
  for (const a of [-90, -45, 0, 45, 90]) {
    const th = (a * Math.PI) / 180 - Math.PI / 2;
    ctx.moveTo(cx + Math.cos(th) * R, cy + Math.sin(th) * R);
    ctx.lineTo(cx + Math.cos(th) * (R - 15), cy + Math.sin(th) * (R - 15));
  }
  ctx.stroke();

  // bank pointer (rides the card): the amber triangle against the scale
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-s.bank);
  ctx.fillStyle = "#ffb84a";
  ctx.beginPath();
  ctx.moveTo(-5, -R + 2);
  ctx.lineTo(5, -R + 2);
  ctx.lineTo(0, -R + 10);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // --- MFD-style HUD: tapes over the world --------------------------------
  // ASI ladder on the left edge, ALT ladder on the right edge with the
  // VSI segment beside it, HDG tape across the top.
  // The compass tape reads clockwise from north (+X); body heading is the
  // right-handed CCW angle toward +Y (left/west).
  drawHeadingTape(ctx, W, -heading);
  drawSpeedTape(ctx, W, H, mphOf(s.speed), cy);
  drawAltTape(ctx, W, H, altFtOf(s.z), vsHundredsOf(s.vs), cy);

  // postmortem overlay: red crashed / blue sunk
  if (!s.alive) {
    ctx.fillStyle = s.sunk
      ? "rgba(48,140,255,0.20)" : "rgba(255,58,48,0.18)";
    ctx.fillRect(0, cy - 15, W, 30);
    ctx.fillStyle = s.sunk ? "#4aa8ff" : "#ff4a3a";
    ctx.font = "bold 15px Rajdhani, 'SF Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(s.sunk ? "SUNK" : "CRASHED", cx, cy + 5);
    ctx.textAlign = "left";
  }

  if (footEl !== undefined) {
    footEl.textContent = foot;
    footEl.style.color = !s.alive && s.sunk ? "#4aa8ff" : "";
  }
  void foot;
}

/** The controls strip: one NARROW HORIZONTAL STRIP —
 *   rudder pedals | yoke | vertical trim | direction grid | flaps |
 *   RPM indicator + throttle slider —
 * with no bottom label band (the controls are self-describing).
 *
 * THE HAND'S INPUTS drive this panel — what the pilot at the controls is
 * commanding right now (the student's own inputs while it flies), not
 * merely where the airframe's surfaces happen to be. The direction grid
 * carries the four channels' decisions (A aileron, E elevator, R rudder,
 * T throttle — ▲ driving the lever up a level, ▼ down a level, · hold;
 * the beat dot pulses when a decision window just opened; while the
 * instructor demonstrates there are no discrete decisions — its hand
 * eases smoothly — the strip rests). The RPM indicator reads the engine:
 * idle at the RIGHT edge, INCREASING LEFTWARDS to full — green at
 * idle, red at the redline — with the RPM text over the bars and a
 * horizontal throttle slider underneath.
 */

/** THE SIDE VIEWPORT: one third of the curved windshield — the same
 *  aircraft, the same attitude, the pilot's head yawed `deg` left or
 *  right, at the SAME shared focal (the windshield's own
 *  px-per-degree, so the pane continues the centre view's projection
 *  with no zoom jump at the seam). The GPU world renders through the
 *  yawed camera onto its webgpu canvas, and the pane's INK canvas
 *  (its own additive layer, plus-lighter like the centre's light
 *  canvas) carries the SAME light laws as the centre pane: the sun's
 *  disc and glow, the glare veil, the lens flare, and the world
 *  objects the GPU does not instance (the tower, the houses, the
 *  CLOUDS) — so all three panes wear one shade, one sky. No HUD
 *  instruments: the panes are peripheral vision. */
export function drawSideViewport(canvas: HTMLCanvasElement | null,
                                 inkCanvas: HTMLCanvasElement | null,
                                 view: DroneView,
                                 world: WorldRenderer | null,
                                 side: -1 | 1,
                                 focal: number,
                                 frontWidth: number,
                                 glareCanvas?: HTMLCanvasElement | null,
                                 objectsCanvas?: HTMLCanvasElement | null,
                                 projection: "three-view" | "partly-curved"
                                   = "partly-curved",
                                 centerY?: number):
                                 void {
  if (canvas === null || world === null || !world.ready) {
    if (inkCanvas !== null) {
      hideInk(inkCanvas);
    }
    if (glareCanvas !== null && glareCanvas !== undefined) {
      hideInk(glareCanvas);
    }
    if (objectsCanvas !== null && objectsCanvas !== undefined) {
      hideInk(objectsCanvas);
    }
    return;
  }
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  if (W < 8 || H < 8) {
    if (inkCanvas !== null) {
      hideInk(inkCanvas);
    }
    if (glareCanvas !== null && glareCanvas !== undefined) {
      hideInk(glareCanvas);
    }
    if (objectsCanvas !== null && objectsCanvas !== undefined) {
      hideInk(objectsCanvas);
    }
    return;                          // the pane is hidden: nothing to do
  }
  const sharedEye = cameraOf(view, W, H, centerY);
  let cam: Camera;
  if (projection === "three-view") {
    const yawDeg = (Math.atan(frontWidth / (2.0 * focal))
      + Math.atan(W / (2.0 * focal))) * 180.0 / Math.PI;
    cam = yawedCameraOf(view, W, H, side > 0 ? yawDeg : -yawDeg, centerY);
    cam.f = focal;
  } else {
    cam = sideCameraOf(view, W, H, side, focal, frontWidth, centerY);
  }
  cam.eyeForward = [sharedEye.fx, sharedEye.fy, sharedEye.fz];
  cam.eyeRight = [sharedEye.rx, sharedEye.ry, sharedEye.rz];
  cam.eyeUp = [sharedEye.ux, sharedEye.uy, sharedEye.uz];
  // the world, the iris, the eye height — the windshield's own laws.
  // All panes sample the same shared eye-polar flare field.
  const visibility = flareVisibility ?? updateSunFlareVisibility(cam);
  world.setFlareScale(visibility.scale);
  world.setFlareCenter(visibility.center);
  world.setGlare(glareAmount(cam, world.featuresOf.glare));
  world.setExposure(dynamicExposureFactor(cam, world.featuresOf.glare));
  const eyeHeight = cam.pz - ground.heightAt(cam.px, cam.py);
  world.setAircraftLights(view.headlightsOn ? c172HeadlightSpots({
    x: view.x, y: view.y, z: view.z,
    fwdX: view.fwdX, fwdY: view.fwdY, fwdZ: view.fwdZ,
    leftX: view.leftX, leftY: view.leftY, leftZ: view.leftZ,
    upX: view.upX, upY: view.upY, upZ: view.upZ,
    pitch: view.pitch,
  }, aircraftHeadlightLevel(RENDER_STATE.tod), true) : []);
  world.setStructures(structureInstancesOf(flora, ground,
    cam.px, cam.py, RENDER_STATE.tod));
  world.renderFrame(cam, eyeHeight);
  // THE PANE'S INK: one additive layer above the pane's world canvas,
  // carrying the centre pane's own light — the shade parity law
  if (inkCanvas === null) {
    return;
  }
  const ink = fitCanvas(inkCanvas);
  ink.clearRect(0, 0, inkCanvas.clientWidth, inkCanvas.clientHeight);
  // Solid scenery lives in the GPU world pass (depth-tested); the
  // object canvas stays blank, while clouds and airport light effects
  // stay on the additive ink layer.
  const objectCtx = objectsCanvas !== null && objectsCanvas !== undefined
    ? fitCanvas(objectsCanvas) : null;
  if (objectCtx !== null) {
    objectCtx.clearRect(0, 0, objectsCanvas!.clientWidth,
                        objectsCanvas!.clientHeight);
  }
  drawCloudLayer(ink, cam);
  drawAirportLights(ink, cam, false);
  // THE PANE'S GLARE: its own top layer, separate from the light ink.
  if (glareCanvas !== null && glareCanvas !== undefined) {
    const glare = fitCanvas(glareCanvas);
    glare.clearRect(0, 0, glareCanvas.clientWidth, glareCanvas.clientHeight);
    if (world.featuresOf.glare) {
      drawSunGlare(glare, cam, visibility.scale, visibility.center);
    }
  }
}

/** Rest one pane's ink canvas: clear it, nothing lingers. */
function hideInk(canvas: HTMLCanvasElement): void {
  if (canvas.clientWidth < 2) {
    return;                            // not laid out: already blank
  }
  const ctx = canvas.getContext("2d");
  if (ctx !== null) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
}

/** THE DASHBOARD'S SHAPE — a real plane console, not a rectangle:
 *  rounded top corners (the glareshield's shoulders), straight
 *  vertical sides, and a straight bottom flush with the canvas's
 *  bottom edge — the console sits on the cockpit floor. The canvas is
 *  the bounding box; this path is the panel. */
/** The dashboard's shoulder round — one law for the shape and its edge. */
function shoulderOf(W: number, H: number): number {
  return Math.min(H * 0.45, W * 0.055);
}

function dashboardPath(ctx: CanvasRenderingContext2D,
                       W: number, H: number): void {
  const r = shoulderOf(W, H);               // the shoulders' round
  ctx.beginPath();
  ctx.moveTo(r, 0.0);
  ctx.lineTo(W - r, 0.0);
  ctx.quadraticCurveTo(W, 0.0, W, r);       // top-right shoulder
  ctx.lineTo(W, H);                         // straight right side
  ctx.lineTo(0.0, H);                       // straight bottom, flush
  ctx.lineTo(0.0, r);
  ctx.quadraticCurveTo(0.0, 0.0, r, 0.0);   // top-left shoulder
  ctx.closePath();
}

export interface CockpitWarnings {
  readonly climb: number;
  readonly descend: number;
  readonly stall: number;
  readonly spinLeft: number;
  readonly spinRight: number;
}

export type ZenMapMode = "grid" | "topographic" | "hypsometric";
export interface ZenCockpitLayout {
  readonly mfdWidth: number;
  readonly mfdHeight: number;
  readonly activeMapMode?: ZenMapMode;
}

export type ZenMfdButtonAction =
  | "zoom-out" | "zoom-in" | "none"
  | "map-grid" | "map-topographic" | "map-hypsometric";

export const ZEN_MFD_LEFT_ACTIONS: readonly ZenMfdButtonAction[] = [
  "zoom-out", "zoom-in", "none", "none",
];
export const ZEN_MFD_RIGHT_ACTIONS: readonly ZenMfdButtonAction[] = [
  "none", "map-grid", "map-topographic", "map-hypsometric",
];

export interface ZenMfdButtonHit {
  readonly action: ZenMfdButtonAction;
  readonly cx: number;
  readonly cy: number;
  readonly radius: number;
}

interface ZenGeometry {
  readonly mfdX: number;
  readonly mfdY: number;
  readonly mfdW: number;
  readonly mfdH: number;
  readonly btnW: number;
  readonly btnGap: number;
  readonly leftBtnX: number;
  readonly rightBtnX: number;
  readonly leftX: number;
  readonly leftW: number;
  readonly rightX: number;
  readonly rightW: number;
}

function zenGeometry(W: number, H: number,
                     layout: ZenCockpitLayout): ZenGeometry {
  const mfdW = Math.max(40.0, Math.min(W - 40.0, layout.mfdWidth));
  const mfdH = Math.max(40.0, Math.min(H - 16.0, layout.mfdHeight));
  const mfdX = (W - mfdW) / 2;
  const mfdY = (H - mfdH) / 2;
  const btnW = Math.max(22.0, Math.min(44.0, W * 0.045));
  const btnGap = 8.0;
  const leftBtnX = mfdX - btnGap - btnW;
  const rightBtnX = mfdX + mfdW + btnGap;
  const padX = Math.max(12.0, W * 0.02);
  const leftX = padX;
  const leftW = Math.max(52.0, leftBtnX - btnGap - leftX);
  const rightX = rightBtnX + btnW + btnGap;
  const rightW = Math.max(52.0, W - padX - rightX);
  return { mfdX, mfdY, mfdW, mfdH, btnW, btnGap,
    leftBtnX, rightBtnX, leftX, leftW, rightX, rightW };
}

function zenMfdButtonRadius(btnW: number, mfdH: number, count: number): number {
  const spacing = mfdH / Math.max(1, count);
  return Math.max(3.0, Math.min(btnW * 0.34, spacing * 0.30));
}

/** Hit regions for the 4 left + 4 right MFD bezel buttons. */
export function zenMfdButtonHits(W: number, H: number,
                                 layout: ZenCockpitLayout): ZenMfdButtonHit[] {
  if (W <= 0 || H <= 0) return [];
  const geo = zenGeometry(W, H, layout);
  const hits: ZenMfdButtonHit[] = [];
  const leftRadius = zenMfdButtonRadius(geo.btnW, geo.mfdH,
    ZEN_MFD_LEFT_ACTIONS.length);
  const rightRadius = zenMfdButtonRadius(geo.btnW, geo.mfdH,
    ZEN_MFD_RIGHT_ACTIONS.length);
  const leftSpacing = geo.mfdH / ZEN_MFD_LEFT_ACTIONS.length;
  const rightSpacing = geo.mfdH / ZEN_MFD_RIGHT_ACTIONS.length;
  ZEN_MFD_LEFT_ACTIONS.forEach((action, i) => {
    hits.push({
      action,
      cx: geo.leftBtnX + geo.btnW / 2,
      cy: geo.mfdY + (i + 0.5) * leftSpacing,
      radius: leftRadius,
    });
  });
  ZEN_MFD_RIGHT_ACTIONS.forEach((action, i) => {
    hits.push({
      action,
      cx: geo.rightBtnX + geo.btnW / 2,
      cy: geo.mfdY + (i + 0.5) * rightSpacing,
      radius: rightRadius,
    });
  });
  return hits;
}

function mixRgb(a: readonly number[], b: readonly number[],
                t: number): string {
  const k = Math.max(0.0, Math.min(1.0, t));
  const r = Math.round(a[0]! + (b[0]! - a[0]!) * k);
  const g = Math.round(a[1]! + (b[1]! - a[1]!) * k);
  const bl = Math.round(a[2]! + (b[2]! - a[2]!) * k);
  return `rgb(${r},${g},${bl})`;
}

function drawZenButtonIcon(ctx: CanvasRenderingContext2D,
                           action: ZenMfdButtonAction,
                           cx: number, cy: number, radius: number): void {
  const r = radius * 0.52;
  ctx.lineWidth = 1.4;
  if (action === "zoom-out" || action === "zoom-in") {
    ctx.strokeStyle = "#9fb8c8";
    ctx.beginPath();
    ctx.moveTo(cx - r, cy);
    ctx.lineTo(cx + r, cy);
    if (action === "zoom-in") {
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx, cy + r);
    }
    ctx.stroke();
    return;
  }
  if (action === "map-grid") {
    ctx.strokeStyle = "#8ce2ff";
    const cell = r * 0.62;
    for (const ox of [-cell * 0.55, cell * 0.55]) {
      for (const oy of [-cell * 0.55, cell * 0.55]) {
        ctx.strokeRect(cx + ox - cell * 0.45, cy + oy - cell * 0.45,
          cell * 0.9, cell * 0.9);
      }
    }
    return;
  }
  if (action === "map-topographic") {
    ctx.strokeStyle = "#57d9a3";
    for (const scale of [0.95, 0.58, 0.28]) {
      ctx.beginPath();
      ctx.arc(cx, cy, r * scale, 0, 2 * Math.PI);
      ctx.stroke();
    }
    return;
  }
  if (action === "map-hypsometric") {
    const band = r * 0.52;
    ctx.fillStyle = "#57d9a3";
    ctx.fillRect(cx - r, cy + band * 0.55, r * 2, band * 0.8);
    ctx.fillStyle = "#c89a52";
    ctx.fillRect(cx - r, cy - band * 0.25, r * 2, band * 0.8);
    ctx.fillStyle = "#d8d4c8";
    ctx.fillRect(cx - r, cy - band * 1.05, r * 2, band * 0.8);
  }
}

/** Zen/Fullscreen MFD bezel buttons: 4 circular buttons on each side of
 *  the MFD, with vector icons only (never any text). */
function drawZenMfdButtons(ctx: CanvasRenderingContext2D,
                           x: number, y: number, w: number, h: number,
                           actions: readonly ZenMfdButtonAction[],
                           activeMapMode?: ZenMapMode): void {
  if (w <= 4 || h <= 4 || actions.length === 0) return;
  const spacing = h / actions.length;
  const radius = zenMfdButtonRadius(w, h, actions.length);
  const cx = x + w / 2;
  for (let i = 0; i < actions.length; i++) {
    const action = actions[i]!;
    const cy = y + (i + 0.5) * spacing;
    const active = (action === "map-grid" && activeMapMode === "grid")
      || (action === "map-topographic" && activeMapMode === "topographic")
      || (action === "map-hypsometric" && activeMapMode === "hypsometric");
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
    ctx.fillStyle = active ? "#142a38" : "#0a1118";
    ctx.fill();
    ctx.lineWidth = active ? 1.8 : 1.2;
    ctx.strokeStyle = active ? "#ffb84a" : "#2b3d4a";
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 0.42, 0, 2 * Math.PI);
    ctx.fillStyle = active ? "#1d4254" : "#15222e";
    ctx.fill();
    if (action !== "none") {
      drawZenButtonIcon(ctx, action, cx, cy, radius);
    }
  }
}

function drawZenFlaps(ctx: CanvasRenderingContext2D,
                      x: number, w: number, topY: number,
                      view: DroneView): void {
  const flapDegrees = [0, 10, 20, 30] as const;
  const selectedDetent = Math.max(0, Math.min(3,
    Math.round(view.flapSelector)));
  const flapActualDeg = Math.max(0.0, Math.min(30.0,
    view.flapPositionDeg));
  const boxW = 18.0;
  const gap = 3.0;
  const total = 4 * boxW + 3 * gap;
  const left = x + (w - total) / 2;
  const top = topY + 2.0;
  ctx.font = "bold 8px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let detent = 0; detent < 4; detent++) {
    const fx = left + detent * (boxW + gap);
    const selected = detent === selectedDetent;
    const reached = flapActualDeg >= flapDegrees[detent]! - 1.0;
    ctx.fillStyle = selected
      ? (reached ? "#5a3410" : "#33230f") : "#0c1a26";
    ctx.fillRect(fx, top, boxW, 12.0);
    ctx.strokeStyle = selected ? "#ffb84a" : "#233045";
    ctx.lineWidth = selected ? 1.5 : 1.0;
    ctx.strokeRect(fx + 0.5, top + 0.5, boxW - 1, 11.0);
    ctx.fillStyle = selected ? "#ffd58a"
      : (reached ? "#9fb8c8" : "#3d5a70");
    ctx.fillText(`${flapDegrees[detent]}\u00b0`, fx + boxW / 2,
      top + 6.5);
  }
  ctx.font = "9px Rajdhani, 'SF Mono', monospace";
  ctx.fillStyle = "#9fb8c8";
  ctx.fillText(`${Math.round(flapActualDeg)}\u00b0`, left + total / 2,
    top + 20.0);
}

function drawZenTrim(ctx: CanvasRenderingContext2D,
                     x: number, w: number, mfdY: number, mfdH: number,
                     view: DroneView): void {
  const trim = view.trim;
  const trimX = x + w * 0.16;
  const midY = mfdY + mfdH * 0.52;
  // Same maximum travel as the normal cockpit trim slider (44 px full).
  const half = Math.max(10.0, Math.min(22.0, mfdH * 0.24));
  ctx.strokeStyle = "#233045";
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  ctx.moveTo(trimX, midY - half);
  ctx.lineTo(trimX, midY + half);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(trimX - 4, midY);
  ctx.lineTo(trimX + 4, midY);
  ctx.stroke();
  const range = trim >= 0.0 ? TRIM_TAB_UP_RAD : TRIM_TAB_DOWN_RAD;
  const markerY = midY - (trim / range) * half;
  ctx.fillStyle = Math.abs(trim) < 1e-9 ? "#3d5a70" : "#ffb84a";
  ctx.fillRect(trimX - 7, markerY - 1, 14, 2);
  ctx.fillStyle = "#9fb8c8";
  ctx.font = "9px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(`${(trim * 180 / Math.PI).toFixed(1)}\u00b0`,
    trimX, midY + half + 8.0);
}

function drawZenRudderYoke(ctx: CanvasRenderingContext2D,
                           x: number, w: number, mfdY: number, mfdH: number,
                           view: DroneView): void {
  const RUD_MAX = SURFACE_LIMITS[2][1];
  const AIL_MAX = SURFACE_LIMITS[0][1];
  const ELEV_MAX = SURFACE_LIMITS[1][1];
  const yokeX = x + w * 0.62;
  const yokeY = mfdY + mfdH * 0.42;
  const rudderY = mfdY + mfdH * 0.82;
  const pedalH = Math.max(22.0, Math.min(48.0, mfdH * 0.22));
  const pedalW = 14.0;
  const pedalGap = Math.max(22.0, Math.min(34.0, w * 0.18));
  const rudderForce = Math.min(1.0, Math.abs(view.rud) / RUD_MAX);
  const pedalLit = [
    Math.round(0x14 + (0xff - 0x14) * rudderForce),
    Math.round(0x28 + (0x8c - 0x28) * rudderForce),
    0x3a,
  ];
  for (const side of [-1, 1]) {
    const cx = yokeX + side * pedalGap;
    const forward = (view.rud > 0 && side > 0)
      || (view.rud < 0 && side < 0);
    const disp = view.rud === 0 ? 0.0
      : forward ? -mfdH * 0.045 : mfdH * 0.016;
    ctx.strokeStyle = "#232b3d";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx - 8, rudderY);
    ctx.lineTo(cx + 8, rudderY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = forward
      ? `rgb(${pedalLit[0]},${pedalLit[1]},${pedalLit[2]})`
      : "#14283a";
    const top = rudderY + disp - pedalH / 2;
    ctx.fillRect(cx - pedalW / 2, top, pedalW, pedalH);
    const brakePressure = Math.max(0.0, Math.min(1.0,
      side < 0 ? view.brakeLeft : view.brakeRight));
    if (brakePressure > 0.0) {
      const brakeH = Math.round(pedalH * 0.55 * brakePressure);
      ctx.fillStyle = "#ff8c3a";
      ctx.fillRect(cx - 2.5, top + pedalH - 3 - brakeH, 5, brakeH);
    }
  }
  const pull = (view.elev / ELEV_MAX) * mfdH * 0.04;
  const wheelAngle = (view.ail / AIL_MAX) * 1.15;
  const hw = Math.max(18.0, Math.min(30.0, w * 0.18));
  const hornUp = Math.max(10.0, Math.min(18.0, mfdH * 0.08));
  const dip = Math.max(5.0, Math.min(9.0, mfdH * 0.04));
  ctx.save();
  ctx.translate(yokeX, yokeY + pull);
  ctx.rotate(wheelAngle);
  ctx.strokeStyle = view.alive ? "#d0ecff" : "#3d5a70";
  ctx.lineWidth = Math.max(3.0, Math.min(5.0, mfdH * 0.022));
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(-hw, 0);
  ctx.lineTo(-hw, -hornUp);
  ctx.moveTo(-hw * 0.55, 0);
  ctx.lineTo(-hw * 0.55, dip);
  ctx.lineTo(hw * 0.55, dip);
  ctx.lineTo(hw * 0.55, 0);
  ctx.moveTo(hw, 0);
  ctx.lineTo(hw, -hornUp);
  ctx.stroke();
  ctx.fillStyle = view.alive ? "#35586b" : "#3d4658";
  for (const hx of [-hw, hw]) {
    ctx.beginPath();
    ctx.arc(hx, -hornUp - 2, Math.max(3.5, Math.min(5.6, mfdH * 0.026)),
      0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.fillStyle = "#ff8c3a";
  ctx.beginPath();
  ctx.arc(0, 0, 3.0, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();
  ctx.lineCap = "butt";
}

function drawZenRpm(ctx: CanvasRenderingContext2D,
                    x: number, w: number, mfdY: number, mfdH: number,
                    view: DroneView,
                    warnings: CockpitWarnings | null): void {
  const inThr = Math.max(0.0, Math.min(1.0, view.throttle));
  const engineOn = view.engineOn !== false;
  const rpm = rpmOf(inThr, engineOn);
  const maxRpm = rpmOf(1.0);
  const idleRpm = rpmOf(0.0);
  const lightH = Math.max(5.0, Math.min(9.0, mfdH * 0.03));
  // Same thickness as the normal cockpit RPM bar (up to 22 px).
  const barH = Math.max(10.0, Math.min(22.0, mfdH * 0.30));
  const top = mfdY;
  const gap = 3.0;
  const lightW = Math.max(6.0, (w - 4 * gap) / 5);
  const value = (v: number | undefined): number =>
    Math.max(0, Math.min(1, v ?? 0));
  const lights = [
    { value: value(warnings?.climb), rgb: [53, 208, 127] as const },
    { value: value(warnings?.descend), rgb: [80, 160, 255] as const },
    { value: value(warnings?.spinLeft), rgb: [255, 184, 74] as const },
    { value: value(warnings?.stall), rgb: [255, 80, 57] as const },
    { value: value(warnings?.spinRight), rgb: [255, 184, 74] as const },
  ];
  for (let i = 0; i < lights.length; i++) {
    const light = lights[i]!;
    const lx = x + i * (lightW + gap);
    const strength = Math.max(0, Math.min(1, light.value));
    ctx.fillStyle = "#0c1a26";
    ctx.fillRect(lx, top, lightW, lightH);
    ctx.fillStyle = mixRgb([0x14, 0x28, 0x3a], light.rgb, strength);
    ctx.fillRect(lx + 1, top + 1, lightW - 2, lightH - 2);
  }
  const rpmL = x;
  const rpmR = x + w;
  const barY = top + lightH + 8.0;
  const SEGS = 14;
  const segW = (rpmR - rpmL) / SEGS;
  const litCount = rpmBarLitCount(inThr, engineOn, SEGS);
  for (let i = 0; i < SEGS; i++) {
    const xR = rpmR - i * segW;
    const t = i / (SEGS - 1);
    const r = Math.round(70 + (255 - 70) * t);
    const g = Math.round(210 + (70 - 210) * t);
    const b = Math.round(90 + (60 - 90) * t);
    ctx.fillStyle = i < litCount ? `rgb(${r},${g},${b})` : "#0c1a26";
    ctx.fillRect(xR - segW + 1.0, barY, segW - 2.0, barH);
  }
  ctx.strokeStyle = "#14283a";
  ctx.lineWidth = 1.0;
  ctx.strokeRect(rpmL + 0.5, barY + 0.5, rpmR - rpmL - 1, barH - 1);
  const rpmText = engineOn ? `RPM ${rpm.toFixed(0)}`
    : "RPM 0 \u00b7 ENGINE OFF";
  const barWidth = rpmR - rpmL;
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const baseFont = Math.max(7.0, Math.min(11.0, barH * 0.72));
  ctx.font = `bold ${baseFont}px Rajdhani, 'SF Mono', monospace`;
  const textW = ctx.measureText(rpmText).width;
  const fontPx = textW > barWidth - 4
    ? Math.max(5.0, baseFont * (barWidth - 4) / textW) : baseFont;
  ctx.font = `bold ${fontPx}px Rajdhani, 'SF Mono', monospace`;
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "rgba(0,0,0,0.78)";
  ctx.strokeText(rpmText, (rpmL + rpmR) / 2, barY + barH / 2);
  ctx.fillStyle = rpm > 2450 ? "#ff6a5a" : "#35d0ff";
  ctx.fillText(rpmText, (rpmL + rpmR) / 2, barY + barH / 2);
  ctx.restore();
  const sliderY = barY + barH + 10.0;
  ctx.strokeStyle = "#233045";
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  ctx.moveTo(rpmL, sliderY);
  ctx.lineTo(rpmR, sliderY);
  ctx.stroke();
  const markerX = rpmR - inThr * (rpmR - rpmL);
  ctx.fillStyle = inThr > 0.02 ? "#ffb84a" : "#3d5a70";
  ctx.fillRect(markerX - 1.0, sliderY - 2.0, 2.0, 4.0);
}

function drawZenAert(ctx: CanvasRenderingContext2D,
                     x: number, w: number, mfdY: number, mfdH: number,
                     view: DroneView): void {
  const AIL_MAX = SURFACE_LIMITS[0][1];
  const ELEV_MAX = SURFACE_LIMITS[1][1];
  const RUD_MAX = SURFACE_LIMITS[2][1];
  const inAil = view.ail;
  const inElev = view.elev;
  const inRud = view.rud;
  const inThr = Math.max(0.0, Math.min(1.0, view.throttle));
  const AMBER = [255, 184, 74] as const;
  const ACTIONS = [
    { channel: 2, dir: -1, glyph: "\u25cf", rgb: AMBER },
    { channel: 1, dir: -1, glyph: "\u25b2", rgb: AMBER },
    { channel: 2, dir: 1, glyph: "\u25cf", rgb: AMBER },
    { channel: 3, dir: 1, glyph: "\u25a0", rgb: AMBER },
    { channel: 0, dir: -1, glyph: "\u25c0", rgb: AMBER },
    { channel: 1, dir: 1, glyph: "\u25bc", rgb: AMBER },
    { channel: 0, dir: 1, glyph: "\u25b6", rgb: AMBER },
    { channel: 3, dir: -1, glyph: "\u25a0", rgb: AMBER },
  ] as const;
  const force = [
    Math.min(1.0, Math.abs(inAil) / AIL_MAX),
    Math.min(1.0, Math.abs(inElev) / ELEV_MAX),
    Math.min(1.0, Math.abs(inRud) / RUD_MAX),
    inThr,
  ];
  const activeDir = [0, 0, 0, 0];
  const playerDir = view.playerDirections;
  const choice = view.handChoices;
  if (playerDir !== null) {
    for (let channel = 0; channel < 4; channel++) {
      activeDir[channel] = playerDir[channel] ?? 0;
    }
  }
  if (choice !== null) {
    const now = [inAil, inElev, inRud, inThr];
    for (let channel = 0; channel < 4; channel++) {
      if (playerDir !== null && (playerDir[channel] ?? 0) !== 0) continue;
      const level = choice[channel];
      if (level >= 0) {
        const nowLevel = levelOf(channel, now[channel]!);
        activeDir[channel] = level > nowLevel ? 1
          : level < nowLevel ? -1 : 0;
      }
    }
  }
  const areaTop = mfdY + mfdH * 0.52;
  const areaH = mfdY + mfdH - areaTop;
  const gap = 4.0;
  const boxW = Math.max(12.0, Math.min(26.0, (w - 3 * gap) / 4));
  const boxH = Math.max(10.0, Math.min(22.0, (areaH - gap) / 2));
  const gridW = 4 * boxW + 3 * gap;
  const gridH = 2 * boxH + gap;
  const gridX = x + (w - gridW) / 2;
  const gridY = areaTop + (areaH - gridH) / 2;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < ACTIONS.length; i++) {
    const action = ACTIONS[i]!;
    const row = i < 4 ? 0 : 1;
    const col = i % 4;
    const bx = gridX + col * (boxW + gap);
    const by = gridY + row * (boxH + gap);
    const active = activeDir[action.channel] === action.dir;
    const playerActive = active && playerDir !== null
      && (playerDir[action.channel] ?? 0) === action.dir;
    const strength = active
      ? (playerActive ? 1.0 : force[action.channel]!) : 0.0;
    const colour = active
      ? mixRgb([0x3d, 0x5a, 0x70], action.rgb, strength) : "#3d5a70";
    ctx.lineWidth = active && strength > 0.05 ? 1.5 : 1;
    ctx.strokeStyle = active
      ? mixRgb([0x14, 0x28, 0x3a], action.rgb, strength) : "#14283a";
    ctx.strokeRect(bx + 0.5, by + 0.5, boxW, boxH);
    ctx.font = `bold ${Math.max(9, Math.round(boxH * 0.68))}px `
      + "Rajdhani, 'SF Mono', monospace";
    ctx.fillStyle = colour;
    ctx.fillText(action.glyph, bx + boxW / 2, by + boxH / 2);
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
}

/** Zen/Fullscreen cockpit organisation: rounded dashboard panel with the
 *  centered MFD (drawn on its own DOM canvas above), MFD button strips,
 *  flaps/trim/rudder/yoke on the left, RPM/throttle and AERT on the right. */
function drawZenCockpit(ctx: CanvasRenderingContext2D, W: number, H: number,
                        view: DroneView, warnings: CockpitWarnings | null,
                        layout: ZenCockpitLayout): void {
  dashboardPath(ctx, W, H);
  ctx.save();
  ctx.clip();
  const body = ctx.createLinearGradient(0.0, 0.0, 0.0, H);
  body.addColorStop(0.0, "#2a3038");
  body.addColorStop(0.12, "#1b2026");
  body.addColorStop(1.0, "#12151a");
  ctx.fillStyle = body;
  ctx.fillRect(0.0, 0.0, W, H);
  const geo = zenGeometry(W, H, layout);
  const { mfdY, mfdH, btnW, leftBtnX, rightBtnX,
    leftX, leftW, rightX, rightW } = geo;
  drawZenMfdButtons(ctx, leftBtnX, mfdY, btnW, mfdH,
    ZEN_MFD_LEFT_ACTIONS, layout.activeMapMode);
  drawZenMfdButtons(ctx, rightBtnX, mfdY, btnW, mfdH,
    ZEN_MFD_RIGHT_ACTIONS, layout.activeMapMode);
  drawZenFlaps(ctx, leftX, leftW, mfdY, view);
  drawZenTrim(ctx, leftX, leftW, mfdY, mfdH, view);
  drawZenRudderYoke(ctx, leftX, leftW, mfdY, mfdH, view);
  drawZenRpm(ctx, rightX, rightW, mfdY, mfdH, view, warnings);
  drawZenAert(ctx, rightX, rightW, mfdY, mfdH, view);
  gradeControlsVeil(ctx, W, H);
  if (!view.alive) {
    ctx.fillStyle = view.sunk
      ? "rgba(48,140,255,0.18)" : "rgba(255,58,48,0.16)";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = view.sunk ? "#4aa8ff" : "#ff4a3a";
    ctx.font = "bold 13px Rajdhani, 'SF Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(view.sunk ? "SUNK" : "CONTROLS FROZEN", W / 2, H * 0.5);
  }
  ctx.restore();
  const r = shoulderOf(W, H);
  ctx.beginPath();
  ctx.moveTo(0.5, H);
  ctx.lineTo(0.5, r);
  ctx.quadraticCurveTo(0.5, 0.5, r, 0.5);
  ctx.lineTo(W - r, 0.5);
  ctx.quadraticCurveTo(W - 0.5, 0.5, W - 0.5, r);
  ctx.lineTo(W - 0.5, H);
  ctx.strokeStyle = "rgba(130,170,200,0.30)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.textAlign = "left";
}

export function drawControlsView(canvas: HTMLCanvasElement, view: DroneView,
                                 warnings?: CockpitWarnings | null,
                                 zenLayout?: ZenCockpitLayout | null): void {
  const ctx = fitCanvas(canvas);
  const W = canvas.clientWidth;
  const H = canvas.clientHeight;
  const CH = H;
  ctx.clearRect(0, 0, W, H);
  if (zenLayout !== undefined && zenLayout !== null) {
    drawZenCockpit(ctx, W, H, view, warnings ?? null, zenLayout);
    return;
  }
  // the panel's own body, clipped to the dashboard's shape: the
  // glareshield's lit lip at the top, the console's deep body below
  dashboardPath(ctx, W, H);
  ctx.save();
  ctx.clip();
  const body = ctx.createLinearGradient(0.0, 0.0, 0.0, H);
  body.addColorStop(0.0, "#0d1622");
  body.addColorStop(0.10, "#060c14");
  body.addColorStop(1.0, "#000000");   // the bottom edge: just black
  ctx.fillStyle = body;
  ctx.fillRect(0.0, 0.0, W, H);
  const s = view;
  const AIL_MAX = SURFACE_LIMITS[0][1];
  const ELEV_MAX = SURFACE_LIMITS[1][1];
  const RUD_MAX = SURFACE_LIMITS[2][1];

  // the controls as the SELECTED AIRCRAFT actually holds them — the
  // machine's own state, read through its sealed getters
  const inAil = s.ail;
  const inElev = s.elev;
  const inRud = s.rud;
  const inThr = Math.max(0.0, Math.min(1.0, s.throttle));

  // THE STRIP: left rudder pedal, yoke, right rudder pedal, vertical
  // trim slider, direction grid, flap selector, and the RPM/throttle
  // column — all centred on the strip (no bottom label band).
  const midY = CH * 0.5;             // the content row's centre
  const pl = W * 0.08;              // the left pedal's centre
  const yk = W * 0.21;              // the yoke's centre
  const pr = W * 0.355;             // the right pedal's centre
  const aert0 = W * 0.44;           // the direction grid's left edge
  const rpmR = W - 16;              // the RPM bar's RIGHT edge (idle)

  ctx.font = "11px Rajdhani, 'SF Mono', monospace";

  // --- the rudder pedals: left of the yoke, right of the yoke --------------
  const press = Math.abs(inRud / RUD_MAX) * CH * 0.10;   // one forward, one back
  const pedalH = CH * 0.34;
  // the active pedal's brightness follows the rudder force, not just on/off
  const rudderForce = Math.min(1.0, Math.abs(inRud) / RUD_MAX);
  const pedalLit = [
    Math.round(0x14 + (0xff - 0x14) * rudderForce),
    Math.round(0x28 + (0x8c - 0x28) * rudderForce),
    Math.round(0x3a + (0x3a - 0x3a) * rudderForce),
  ];
  for (const side of [-1, 1]) {
    const cx = side < 0 ? pl : pr;
    const forward = (inRud > 0 && side > 0) || (inRud < 0 && side < 0);
    const disp = inRud === 0 ? 0.0 : forward ? -press : press * 0.35;
    const engaged = inRud !== 0 && forward;
    // the rest reference: a dashed tick at the pedal's neutral height
    ctx.strokeStyle = "#232b3d";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(cx - 11, midY);
    ctx.lineTo(cx + 11, midY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = engaged
      ? `rgb(${pedalLit[0]},${pedalLit[1]},${pedalLit[2]})`
      : "#14283a";
    const pedalTop = midY + disp - pedalH / 2;
    ctx.fillRect(cx - 7, pedalTop, 14, pedalH);
    // Toe-brake pressure: the brake pedal pushes its own wheel brake,
    // shown as an amber column filling from the pedal's foot end.
    const brakePressure = Math.max(0.0, Math.min(1.0,
      side < 0 ? s.brakeLeft : s.brakeRight));
    if (brakePressure > 0.0) {
      const brakeH = Math.round(pedalH * 0.55 * brakePressure);
      ctx.fillStyle = "#ff8c3a";
      ctx.fillRect(cx - 4, pedalTop + pedalH - 3 - brakeH, 8, brakeH);
    }
  }

  // --- the yoke: aileron rotates the wheel, elevator pushes/pulls it ------
  const pull = (inElev / ELEV_MAX) * CH * 0.08;    // nose up = pull = toward pilot
  const wheelAngle = (inAil / AIL_MAX) * 1.15;   // rad of visual rotation
  const hw = Math.min(30.0, CH * 0.26);            // the horn half-spacing
  const hornUp = Math.min(18.0, CH * 0.16);
  const dip = Math.min(9.0, CH * 0.08);           // the lower bar's depth

  // the neutral cross reference
  ctx.strokeStyle = "#232b3d";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(yk - hw - 10, midY);
  ctx.lineTo(yk + hw + 10, midY);
  ctx.moveTo(yk, midY - hornUp - 12);
  ctx.lineTo(yk, midY + dip + 8);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.save();
  ctx.translate(yk, midY + pull);
  ctx.rotate(wheelAngle);
  // the W: two horns, the shallow bar between them
  ctx.strokeStyle = s.alive ? "#d0ecff" : "#3d5a70";
  ctx.lineWidth = Math.max(3.0, CH * 0.045);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(-hw, 0);
  ctx.lineTo(-hw, -hornUp);
  ctx.moveTo(-hw * 0.55, 0);
  ctx.lineTo(-hw * 0.55, dip);
  ctx.lineTo(hw * 0.55, dip);
  ctx.lineTo(hw * 0.55, 0);
  ctx.moveTo(hw, 0);
  ctx.lineTo(hw, -hornUp);
  ctx.stroke();
  ctx.fillStyle = s.alive ? "#35586b" : "#3d4658";   // the horn grips
  for (const hx of [-hw, hw]) {
    ctx.beginPath();
    ctx.arc(hx, -hornUp - 2, Math.max(3.5, CH * 0.04), 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.fillStyle = "#ff8c3a";                         // the centre hub
  ctx.beginPath();
  ctx.arc(0, 0, 3, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();
  ctx.lineCap = "butt";

  // --- trim: a vertical trim slider + numeric readout -----------------------
  const trim = s.trim;
  const trimX = W * 0.385;
  const trimHalf = Math.max(10.0, Math.min(22.0, CH * 0.24));
  const trimTop = midY - trimHalf;
  const trimBottom = midY + trimHalf;
  ctx.strokeStyle = "#233045";
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  ctx.moveTo(trimX, trimTop);
  ctx.lineTo(trimX, trimBottom);
  ctx.stroke();
  // neutral reference mark across the vertical track
  ctx.beginPath();
  ctx.moveTo(trimX - 4, midY);
  ctx.lineTo(trimX + 4, midY);
  ctx.stroke();
  const trimRange = trim >= 0.0 ? TRIM_TAB_UP_RAD : TRIM_TAB_DOWN_RAD;
  // D trims nose-up (negative tab): marker down. E trims nose-down
  // (positive tab): marker up.
  const trimMarkerY = midY - (trim / trimRange) * trimHalf;
  ctx.fillStyle = Math.abs(trim) < 1e-9 ? "#3d5a70" : "#ffb84a";
  ctx.fillRect(trimX - 7, trimMarkerY - 1, 14, 2);
  ctx.fillStyle = "#9fb8c8";
  ctx.font = "10px Rajdhani, 'SF Mono', monospace";
  ctx.textAlign = "center";
  const trimReadoutY = Math.min(CH - 2.0, trimBottom + 11.0);
  ctx.fillText(`${(trim * 180 / Math.PI).toFixed(1)}°`, trimX, trimReadoutY);

  // --- flap selector: four-detent centre-pedestal quadrant ------------------
  const flapDegrees = [0, 10, 20, 30] as const;
  const selectedDetent = Math.max(0, Math.min(3,
    Math.round(s.flapSelector)));
  const flapActualDeg = Math.max(0.0, Math.min(30.0, s.flapPositionDeg));
  const flapW = 18.0;
  const flapGap = 3.0;
  const flapTotalW = 4 * flapW + 3 * flapGap;
  const flapCenter = W * 0.57;
  // Keep the flap quadrant underneath the AERT direction grid (and drawn
  // before it, as before).
  const flapTop = CH - 34.0;
  const flapLeft = flapCenter - flapTotalW / 2;
  ctx.font = "9px Rajdhani, 'SF Mono', monospace";
  ctx.fillStyle = "#9fb8c8";
  ctx.textAlign = "center";
  ctx.fillText(`${Math.round(flapActualDeg)}\u00b0`,
    flapCenter, flapTop - 3.0);
  ctx.font = "bold 9px Rajdhani, 'SF Mono', monospace";
  for (let detent = 0; detent < 4; detent++) {
    const fx = flapLeft + detent * (flapW + flapGap);
    const selected = detent === selectedDetent;
    const reached = flapActualDeg >= flapDegrees[detent]! - 1.0;
    ctx.fillStyle = selected
      ? (reached ? "#5a3410" : "#33230f") : "#0c1a26";
    ctx.fillRect(fx, flapTop, flapW, 13.0);
    ctx.strokeStyle = selected ? "#ffb84a" : "#233045";
    ctx.lineWidth = selected ? 1.5 : 1.0;
    ctx.strokeRect(fx + 0.5, flapTop + 0.5, flapW - 1, 12.0);
    ctx.fillStyle = selected ? "#ffd58a" : (reached ? "#9fb8c8" : "#3d5a70");
    ctx.fillText(`${flapDegrees[detent]}\u00b0`, fx + flapW / 2,
      flapTop + 9.5);
  }
  ctx.lineWidth = 1;
  const flapTrackY = flapTop + 16.0;
  ctx.strokeStyle = "#233045";
  ctx.beginPath();
  ctx.moveTo(flapLeft, flapTrackY);
  ctx.lineTo(flapLeft + flapTotalW, flapTrackY);
  ctx.stroke();
  const flapMarkerX = flapLeft
    + (flapActualDeg / 30.0) * flapTotalW;
  ctx.fillStyle = flapActualDeg > 0.05 ? "#ffb84a" : "#3d5a70";
  ctx.fillRect(flapMarkerX - 1.0, flapTrackY - 2.0, 2.0, 4.0);

  // --- the direction grid: two rows of four boxes ---------------------------
  // RL ED RR TU
  // AL EU AR TD
  // the active direction lights up; the other directions stay dark.
  const AMBER = [255, 184, 74] as const;
  const ACTIONS = [
    { channel: 2, dir: -1, glyph: "\u25cf", rgb: AMBER },
    { channel: 1, dir: -1, glyph: "\u25b2", rgb: AMBER },
    { channel: 2, dir: 1, glyph: "\u25cf", rgb: AMBER },
    { channel: 3, dir: 1, glyph: "\u25a0", rgb: AMBER },
    { channel: 0, dir: -1, glyph: "\u25c0", rgb: AMBER },
    { channel: 1, dir: 1, glyph: "\u25bc", rgb: AMBER },
    { channel: 0, dir: 1, glyph: "\u25b6", rgb: AMBER },
    { channel: 3, dir: -1, glyph: "\u25a0", rgb: AMBER },
  ] as const;
  const rgbMix = (a: readonly number[], b: readonly number[],
                  t: number): string => {
    const k = Math.max(0.0, Math.min(1.0, t));
    const r = Math.round(a[0]! + (b[0]! - a[0]!) * k);
    const g = Math.round(a[1]! + (b[1]! - a[1]!) * k);
    const bl = Math.round(a[2]! + (b[2]! - a[2]!) * k);
    return `rgb(${r},${g},${bl})`;
  };
  const force = [
    Math.min(1.0, Math.abs(inAil) / AIL_MAX),
    Math.min(1.0, Math.abs(inElev) / ELEV_MAX),
    Math.min(1.0, Math.abs(inRud) / RUD_MAX),
    inThr,
  ];
  const BOX_W = Math.max(22.0, Math.min(28.0, CH * 0.22));
  const BOX_H = Math.max(18.0, Math.min(24.0, CH * 0.18));
  const COL_GAP = 5.0;
  const ROW_GAP = 4.0;
  const gridW = 4 * BOX_W + 3 * COL_GAP;
  const gridH = 2 * BOX_H + ROW_GAP;
  const gridTop = midY - gridH / 2;
  const activeDir = [0, 0, 0, 0];
  const playerDir = s.playerDirections;
  const choice = s.handChoices;
  if (playerDir !== null) {
    for (let channel = 0; channel < 4; channel++) {
      activeDir[channel] = playerDir[channel] ?? 0;
    }
  }
  if (choice !== null) {
    const now = [inAil, inElev, inRud, inThr];
    for (let channel = 0; channel < 4; channel++) {
      if (playerDir !== null && (playerDir[channel] ?? 0) !== 0) {
        continue;
      }
      const level = choice[channel];
      if (level >= 0) {
        const nowLevel = levelOf(channel, now[channel]!);
        activeDir[channel] = level > nowLevel ? 1
          : level < nowLevel ? -1 : 0;
      }
    }
  }
  ctx.fillStyle = s.handFresh ? "#ff8c3a" : "#0c1a26";
  ctx.beginPath();
  ctx.arc(aert0 - 9, midY, 3.0, 0, 2 * Math.PI);
  ctx.fill();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < ACTIONS.length; i++) {
    const action = ACTIONS[i]!;
    const row = i < 4 ? 0 : 1;
    const col = i % 4;
    const bx = aert0 + col * (BOX_W + COL_GAP);
    const by = gridTop + row * (BOX_H + ROW_GAP);
    const active = activeDir[action.channel] === action.dir;
    const playerActive = active && playerDir !== null
      && (playerDir[action.channel] ?? 0) === action.dir;
    const strength = active
      ? (playerActive ? 1.0 : force[action.channel]!) : 0.0;
    const colour = active
      ? rgbMix([0x3d, 0x5a, 0x70], action.rgb, strength) : "#3d5a70";
    ctx.lineWidth = active && strength > 0.05 ? 1.5 : 1;
    ctx.strokeStyle = active
      ? rgbMix([0x14, 0x28, 0x3a], action.rgb, strength) : "#14283a";
    ctx.strokeRect(bx + 0.5, by + 0.5, BOX_W, BOX_H);
    ctx.font = `bold ${Math.max(10, Math.round(BOX_H * 0.68))}px `
      + "Rajdhani, 'SF Mono', monospace";
    ctx.fillStyle = colour;
    ctx.fillText(action.glyph, bx + BOX_W / 2, by + BOX_H / 2);
  }
  ctx.lineWidth = 1;
  ctx.textBaseline = "alphabetic";

  // --- the engine: a horizontal RPM bar, INCREASING LEFTWARDS ---------------
  const aertEnd = aert0 + gridW;
  const rpmL = Math.max(W * 0.70, aertEnd + 18);  // shorter, clear of grid
  // Idle at the right edge, full at the left; green at idle, red at the
  // redline — the segment ramp runs right (idle) to left (full), lit
  // from the right edge as the revs rise.
  const engineOn = s.engineOn !== false;
  const rpm = rpmOf(inThr, engineOn);
  const maxRpm = rpmOf(1.0);
  const idleRpm = rpmOf(0.0);
  const revs = engineOn
    ? Math.max(0.0, Math.min(1.0, (rpm - idleRpm) / (maxRpm - idleRpm)))
    : 0.0;
  const barH = Math.max(10.0, Math.min(22.0, CH * 0.30));
  const lightH = Math.max(6.0, Math.min(10.0, CH * 0.07));
  const lightGapY = Math.max(3.0, CH * 0.04);
  const tickH = 3.0;
  const sliderGap = Math.max(6.0, CH * 0.08);
  const stackH = lightH + lightGapY + barH + tickH + sliderGap;
  const lightY = Math.max(3.0, (CH - stackH) / 2.0);
  const barY = lightY + lightH + lightGapY;
  const sliderY = barY + barH + tickH + sliderGap;
  // warning lights above the RPM bar: climb, descend, spin left,
  // stall, spin right — brightness follows the energy value
  const GREEN = [53, 208, 127] as const;
  const DESCEND_BLUE = [80, 160, 255] as const;
  const RED = [255, 80, 57] as const;
  const value = (v: number | undefined): number =>
    Math.max(0, Math.min(1, v ?? 0));
  const lights = [
    { value: value(warnings?.climb), rgb: GREEN },
    { value: value(warnings?.descend), rgb: DESCEND_BLUE },
    { value: value(warnings?.spinLeft), rgb: AMBER },
    { value: value(warnings?.stall), rgb: RED },
    { value: value(warnings?.spinRight), rgb: AMBER },
  ];
  const lightGap = 4.0;
  const lightW = Math.max(8.0, (rpmR - rpmL - 4 * lightGap) / 5);
  for (let i = 0; i < lights.length; i++) {
    const light = lights[i]!;
    const lx = rpmL + i * (lightW + lightGap);
    const strength = Math.max(0, Math.min(1, light.value));
    ctx.fillStyle = "#0c1a26";
    ctx.fillRect(lx, lightY, lightW, lightH);
    ctx.fillStyle = rgbMix([0x14, 0x28, 0x3a], light.rgb, strength);
    ctx.fillRect(lx + 1, lightY + 1, lightW - 2, lightH - 2);
    ctx.strokeStyle = rgbMix([0x14, 0x28, 0x3a], light.rgb, strength);
    ctx.strokeRect(lx + 0.5, lightY + 0.5, lightW - 1, lightH - 1);
  }
  const SEGS = 14;
  const segW = (rpmR - rpmL) / SEGS;
  // Idle lights exactly one bar; full throttle lights all SEGS; an engine
  // that is running never shows zero bars.
  const litCount = rpmBarLitCount(inThr, engineOn, SEGS);
  for (let i = 0; i < SEGS; i++) {
    const xR = rpmR - i * segW;             // i counts leftwards from idle
    const t = i / (SEGS - 1);               // 0 at idle, 1 at full
    const r = Math.round(70 + (255 - 70) * t);
    const g = Math.round(210 + (70 - 210) * t);
    const b = Math.round(90 + (60 - 90) * t);
    const lit = i < litCount;
    ctx.fillStyle = lit ? `rgb(${r},${g},${b})` : "#0c1a26";
    ctx.fillRect(xR - segW + 1.5, barY, segW - 3, barH);
  }
  ctx.strokeStyle = "#14283a";
  ctx.strokeRect(rpmL + 0.5, barY + 0.5, rpmR - rpmL - 1, barH - 1);
  // ticks every 500 rpm along the scale
  ctx.beginPath();
  for (let tick = 500; tick < maxRpm; tick += 500) {
    const x = rpmR - (tick / maxRpm) * (rpmR - rpmL);
    ctx.moveTo(x, barY + barH);
    ctx.lineTo(x, barY + barH + tickH);
  }
  ctx.stroke();
  // RPM text sits OVER the bar indicator (no throttle-percentage readout)
  const rpmText = engineOn
    ? `RPM ${rpm.toFixed(0)}`
    : `RPM 0 \u00b7 ENGINE OFF`;
  const barWidth = rpmR - rpmL;
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "bold 12px Rajdhani, 'SF Mono', monospace";
  const rpmTextWidth = ctx.measureText(rpmText).width;
  const maxTextWidth = Math.max(20.0, barWidth - 6.0);
  const rpmFontPx = rpmTextWidth > maxTextWidth
    ? Math.max(6.0, 12.0 * maxTextWidth / rpmTextWidth) : 12.0;
  ctx.font = `bold ${rpmFontPx}px Rajdhani, 'SF Mono', monospace`;
  ctx.lineWidth = 3.0;
  ctx.strokeStyle = "rgba(0,0,0,0.78)";
  ctx.strokeText(rpmText, (rpmL + rpmR) / 2, barY + barH / 2);
  ctx.fillStyle = rpm > 2450 ? "#ff6a5a" : "#35d0ff";
  ctx.fillText(rpmText, (rpmL + rpmR) / 2, barY + barH / 2);
  ctx.restore();
  ctx.font = "11px Rajdhani, 'SF Mono', monospace";

  // throttle auto-slider underneath the RPM bar, same right-to-left scale
  // (idle at the right edge, full at the left) with a marker at inThr
  ctx.strokeStyle = "#233045";
  ctx.lineWidth = 1.0;
  ctx.beginPath();
  ctx.moveTo(rpmL, sliderY);
  ctx.lineTo(rpmR, sliderY);
  ctx.stroke();
  const thrMarkerX = rpmR - inThr * (rpmR - rpmL);
  ctx.fillStyle = inThr > 0.02 ? "#ffb84a" : "#3d5a70";
  ctx.fillRect(thrMarkerX - 1.0, sliderY - 2.0, 2.0, 4.0);

  // THE HOUR'S GRADE: the instruments wear the mood's colour — under
  // the frozen alarm, which stays its own red whatever the hour
  gradeControlsVeil(ctx, W, H);

  if (!s.alive) {
    ctx.fillStyle = s.sunk
      ? "rgba(48,140,255,0.18)" : "rgba(255,58,48,0.16)";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = s.sunk ? "#4aa8ff" : "#ff4a3a";
    ctx.font = "bold 13px Rajdhani, 'SF Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(s.sunk ? "SUNK" : "CONTROLS FROZEN", W / 2, midY + CH * 0.32);
  }
  ctx.restore();                 // the dashboard's shape ends here
  // the console's lit edge: the highlight rides the sill's TOP and
  // SIDES only — the BOTTOM EDGE IS JUST BLACK, so the slab ends
  // solid against its base with no line along the world
  const r = shoulderOf(W, H);
  ctx.beginPath();
  ctx.moveTo(0.5, H);
  ctx.lineTo(0.5, r);
  ctx.quadraticCurveTo(0.5, 0.5, r, 0.5);
  ctx.lineTo(W - r, 0.5);
  ctx.quadraticCurveTo(W - 0.5, 0.5, W - 0.5, r);
  ctx.lineTo(W - 0.5, H);
  ctx.strokeStyle = "rgba(130,170,200,0.30)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.textAlign = "left";
}
