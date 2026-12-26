/** Pure windshield projection laws for the curved three-pane cockpit.
 *
 * The front/centre pane keeps the classic rectilinear pinhole projection.
 * Only the left/right panes use the eye-centred curved (spherical
 * azimuth/elevation) mapping; their inner edge is derived from the flat
 * front pane's edge ray so the two projections meet continuously at the
 * seam for every pixel row. Everything is expressed in the shared eye
 * frame (forward/right/up) — no per-pane orientation leaks into it.
 */
export type Vec3 = readonly [number, number, number];
export type PaneKind = "front" | "left" | "right";

export interface EyeAxes {
  readonly forward: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
}

export interface CurvedSideParams {
  readonly edgeAzimuth: number;
  readonly spanAzimuth: number;
  readonly elevationDenominator: number;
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
    elevationDenominator: Math.sqrt(1.0 + edgeTan * edgeTan),
  };
}

/** The flat pinhole ray for a pixel in the front pane, in eye axes. */
export function frontRay(
  x: number,
  y: number,
  width: number,
  height: number,
  focal: number,
): Vec3 {
  const a = (x - width * 0.5) / focal;
  const b = (height * 0.5 - y) / focal;
  const inv = 1.0 / Math.sqrt(1.0 + a * a + b * b);
  return [inv, a * inv, b * inv];
}

/** The curved spherical ray for a pixel in a side pane, in eye axes. */
export function curvedSideRay(
  side: -1 | 1,
  x: number,
  y: number,
  width: number,
  height: number,
  focal: number,
  frontWidth: number,
): Vec3 {
  const params = curvedSideParams(width, focal, frontWidth);
  const t = x / width;
  const az = side > 0
    ? params.edgeAzimuth + t * params.spanAzimuth
    : -(params.edgeAzimuth + (1.0 - t) * params.spanAzimuth);
  const b = (height * 0.5 - y) / focal;
  const el = Math.atan(b / params.elevationDenominator);
  const ce = Math.cos(el);
  const se = Math.sin(el);
  const ca = Math.cos(az);
  const sa = Math.sin(az);
  return [ce * ca, ce * sa, se];
}

export function paneRay(
  kind: PaneKind,
  x: number,
  y: number,
  width: number,
  height: number,
  focal: number,
  frontWidth: number,
): Vec3 {
  if (kind === "front") {
    return frontRay(x, y, width, height, focal);
  }
  return curvedSideRay(kind === "left" ? -1 : 1, x, y, width, height,
    focal, frontWidth);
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
): [number, number] | null {
  const [xf, yr, zu] = dirEye;
  if (xf <= 0.05) {
    return null;
  }
  if (kind === "front") {
    return [
      width * 0.5 + focal * (yr / xf),
      height * 0.5 - focal * (zu / xf),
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
    const el = Math.atan2(zu, Math.hypot(xf, yr));
    const b = Math.tan(el) * params.elevationDenominator;
    return [t * width, height * 0.5 - focal * b];
  }
  if (az > -params.edgeAzimuth + 1e-9
      || az < -(params.edgeAzimuth + params.spanAzimuth) - 1e-9) {
    return null;
  }
  const t = (az + params.edgeAzimuth + params.spanAzimuth)
    / params.spanAzimuth;
  const el = Math.atan2(zu, Math.hypot(xf, yr));
  const b = Math.tan(el) * params.elevationDenominator;
  return [t * width, height * 0.5 - focal * b];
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
