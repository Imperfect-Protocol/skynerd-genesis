/** Pure windshield projection laws for the curved three-pane cockpit.
 *
 * The front/centre pane keeps the classic rectilinear pinhole projection.
 * Only the left/right panes use the eye-centred curved mapping: the
 * horizontal angle from the eye maps to pane x, while vertical stays flat
 * perspective. Their inner edge is derived from the flat front pane's edge
 * ray so the two projections meet continuously at the seam for every row. Everything is expressed in the shared eye
 * frame (forward/right/up) — no per-pane orientation leaks into it.
 */
export type Vec3 = readonly [number, number, number];

export interface ProjectionFovRange {
  readonly min: number;
  readonly max: number;
  readonly default: number;
}

/** Field-of-view slider ranges/defaults per cockpit projection mode. */
export const PROJECTION_FOV: Readonly<Record<
  "flat" | "three-view" | "partly-curved", ProjectionFovRange
>> = {
  flat: { min: 67, max: 120, default: 90 },
  "three-view": { min: 90, max: 180, default: 120 },
  "partly-curved": { min: 90, max: 180, default: 120 },
};

export function clampProjectionFov(
  projection: "flat" | "three-view" | "partly-curved",
  fovDeg: number,
): number {
  const range = PROJECTION_FOV[projection];
  if (!Number.isFinite(fovDeg)) {
    return range.default;
  }
  return Math.max(range.min, Math.min(range.max, fovDeg));
}

/** Focal length (px) for a projection mode and whole-view horizontal FOV.
 *  Flat spans the FOV across the full width; three-view / partly-curved
 *  span it across centre + two side panes (6 half-pane angles). */
export function focalForFov(
  projection: "flat" | "three-view" | "partly-curved",
  fovDeg: number,
  viewWidth: number,
  paneWidth?: number,
): number {
  const fov = clampProjectionFov(projection, fovDeg) * Math.PI / 180;
  if (projection === "flat") {
    return viewWidth / (2.0 * Math.tan(fov * 0.5));
  }
  const pane = paneWidth !== undefined && paneWidth > 0
    ? paneWidth : viewWidth / 3.0;
  return (pane * 0.5) / Math.tan(fov / 6.0);
}
export type PaneKind = "front" | "left" | "right";

export interface EyeAxes {
  readonly forward: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
}

export interface CurvedSideParams {
  readonly edgeAzimuth: number;
  readonly spanAzimuth: number;
}

export function curvedSideParams(
  width: number,
  focal: number,
  frontWidth: number,
): CurvedSideParams {
  const edgeTan = (frontWidth * 0.5) / focal;
  return {
    edgeAzimuth: Math.atan(edgeTan),
    spanAzimuth: 2.0 * Math.atan((width * 0.5) / focal),
  };
}

/** The flat pinhole ray for a pixel in the front pane, in eye axes. */
export function frontRay(
  x: number,
  y: number,
  width: number,
  height: number,
  focal: number,
  centerY: number = height * 0.5,
): Vec3 {
  const a = (x - width * 0.5) / focal;
  const b = (centerY - y) / focal;
  const inv = 1.0 / Math.sqrt(1.0 + a * a + b * b);
  return [inv, a * inv, b * inv];
}

/** The curved side-pane ray for a pixel, in eye axes: horizontal angle
 *  from eye maps to x; vertical is flat perspective. */
export function curvedSideRay(
  side: -1 | 1,
  x: number,
  y: number,
  width: number,
  height: number,
  focal: number,
  frontWidth: number,
  centerY: number = height * 0.5,
): Vec3 {
  const params = curvedSideParams(width, focal, frontWidth);
  const t = x / width;
  const az = side > 0
    ? params.edgeAzimuth + t * params.spanAzimuth
    : -(params.edgeAzimuth + (1.0 - t) * params.spanAzimuth);
  // Horizontal angle maps to the pane x; vertical stays flat perspective.
  const b = (centerY - y) / focal;
  const a = Math.tan(az);
  const inv = 1.0 / Math.sqrt(1.0 + a * a + b * b);
  return [inv, a * inv, b * inv];
}

export function paneRay(
  kind: PaneKind,
  x: number,
  y: number,
  width: number,
  height: number,
  focal: number,
  frontWidth: number,
  centerY: number = height * 0.5,
): Vec3 {
  if (kind === "front") {
    return frontRay(x, y, width, height, focal, centerY);
  }
  return curvedSideRay(kind === "left" ? -1 : 1, x, y, width, height,
    focal, frontWidth, centerY);
}

export function eyeToWorld(eye: EyeAxes, dir: Vec3): Vec3 {
  return [
    eye.forward[0] * dir[0] + eye.right[0] * dir[1] + eye.up[0] * dir[2],
    eye.forward[1] * dir[0] + eye.right[1] * dir[1] + eye.up[1] * dir[2],
    eye.forward[2] * dir[0] + eye.right[2] * dir[1] + eye.up[2] * dir[2],
  ];
}

export function worldToEye(eye: EyeAxes, dir: Vec3): Vec3 {
  const dot = (a: Vec3): number =>
    a[0] * dir[0] + a[1] * dir[1] + a[2] * dir[2];
  return [dot(eye.forward), dot(eye.right), dot(eye.up)];
}

/** Project an eye-frame direction back to pane pixel coordinates. */
export function projectEyeDirectionToPane(
  kind: PaneKind,
  dirEye: Vec3,
  width: number,
  height: number,
  focal: number,
  frontWidth: number,
  centerY: number = height * 0.5,
): [number, number] | null {
  const [xf, yr, zu] = dirEye;
  if (xf <= 0.05) {
    return null;
  }
  if (kind === "front") {
    return [
      width * 0.5 + focal * (yr / xf),
      centerY - focal * (zu / xf),
    ];
  }
  const params = curvedSideParams(width, focal, frontWidth);
  const side = kind === "left" ? -1 : 1;
  const az = Math.atan2(yr, xf);
  if (side > 0) {
    if (az < params.edgeAzimuth - 1e-9
        || az > params.edgeAzimuth + params.spanAzimuth + 1e-9) {
      return null;
    }
    const t = (az - params.edgeAzimuth) / params.spanAzimuth;
    return [t * width, centerY - focal * (zu / xf)];
  }
  if (az > -params.edgeAzimuth + 1e-9
      || az < -(params.edgeAzimuth + params.spanAzimuth) - 1e-9) {
    return null;
  }
  const t = (az + params.edgeAzimuth + params.spanAzimuth)
    / params.spanAzimuth;
  return [t * width, centerY - focal * (zu / xf)];
}

export function projectWorldToPane(
  kind: PaneKind,
  eye: EyeAxes,
  point: Vec3,
  origin: Vec3,
  width: number,
  height: number,
  focal: number,
  frontWidth: number,
): [number, number] | null {
  const rel: Vec3 = [
    point[0] - origin[0], point[1] - origin[1], point[2] - origin[2],
  ];
  return projectEyeDirectionToPane(
    kind, worldToEye(eye, rel), width, height, focal, frontWidth);
}


/** Whole cockpit-view panel projection layout (the flat 2D render target
 *  used by the screen-space lens flare). */
export interface PanelProjectionLayout {
  readonly projection: "flat" | "three-view" | "partly-curved";
  readonly viewWidth: number;
  readonly viewHeight: number;
  readonly centerY: number;
  readonly focal: number;
  readonly leftWidth: number;
  readonly centreWidth: number;
  readonly rightWidth: number;
}

/** Project a shared-eye direction to whole-panel pixel coordinates using
 *  the current pane projection law. Returns null behind the eye. */
export function projectDirectionToPanel(
  dirEye: Vec3,
  layout: PanelProjectionLayout,
): [number, number] | null {
  const [xf, yr, zu] = dirEye;
  if (xf <= 0.05) {
    return null;
  }
  const f = layout.focal;
  const cy = layout.centerY;
  if (layout.projection === "flat") {
    return [
      layout.viewWidth * 0.5 + f * (yr / xf),
      cy - f * (zu / xf),
    ];
  }
  const frontW = layout.centreWidth;
  const leftW = layout.leftWidth;
  const rightW = layout.rightWidth;
  const edgeAz = Math.atan((frontW * 0.5) / f);
  const spanLeft = leftW > 0 ? 2.0 * Math.atan((leftW * 0.5) / f) : 0.0;
  const spanRight = rightW > 0 ? 2.0 * Math.atan((rightW * 0.5) / f) : 0.0;
  const az = Math.atan2(yr, xf);
  const centreOffset = leftW;
  const rightOffset = leftW + frontW;
  if (az >= -edgeAz && az <= edgeAz) {
    return [
      centreOffset + frontW * 0.5 + f * Math.tan(az),
      cy - f * (zu / xf),
    ];
  }
  if (az > edgeAz) {
    if (rightW <= 0) {
      return [rightOffset + f * Math.tan(az - edgeAz), cy - f * (zu / xf)];
    }
    if (layout.projection === "three-view") {
      const yaw = edgeAz + spanRight * 0.5;
      const depth = xf * Math.cos(yaw) + yr * Math.sin(yaw);
      if (depth <= 0.05) {
        return null;
      }
      const local = rightW * 0.5 + f * Math.tan(az - yaw);
      return [rightOffset + local, cy - f * (zu / depth)];
    }
    const t = (az - edgeAz) / spanRight;
    return [rightOffset + t * rightW, cy - f * (zu / xf)];
  }
  if (leftW <= 0) {
    return [f * Math.tan(az + edgeAz), cy - f * (zu / xf)];
  }
  if (layout.projection === "three-view") {
    const yaw = -(edgeAz + spanLeft * 0.5);
    const depth = xf * Math.cos(yaw) + yr * Math.sin(yaw);
    if (depth <= 0.05) {
      return null;
    }
    const local = leftW * 0.5 + f * Math.tan(az - yaw);
    return [local, cy - f * (zu / depth)];
  }
  const t = (az + edgeAz + spanLeft) / spanLeft;
  return [t * leftW, cy - f * (zu / xf)];
}
