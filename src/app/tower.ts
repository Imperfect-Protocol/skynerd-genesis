/**
 * The control tower's shared geometry: a small aerodrome tower beside the
 * runway — a wide two-storey terminal base, tall shaft, glazed cab and
 * antenna. Rendering and collision both read these boxes; the renderer
 * adds window/mullion/roof detail on top.
 */
export interface TowerBox {
  readonly id: "base" | "shaft" | "cab";
  readonly x: number;
  readonly y: number;
  /** Height above local terrain, metres. */
  readonly baseZ: number;
  readonly width: number;
  readonly depth: number;
  readonly height: number;
  readonly storeys?: number;
  readonly glass?: boolean;
}

export const CONTROL_TOWER_POSITION = { x: 260.0, y: -95.0 } as const;
export const CONTROL_TOWER_BOXES: readonly TowerBox[] = [
  { id: "base", x: CONTROL_TOWER_POSITION.x, y: CONTROL_TOWER_POSITION.y,
    baseZ: 0.0, width: 42.0, depth: 17.0, height: 8.0, storeys: 2 },
  { id: "shaft", x: CONTROL_TOWER_POSITION.x, y: CONTROL_TOWER_POSITION.y,
    baseZ: 8.0, width: 5.5, depth: 5.5, height: 23.0 },
  { id: "cab", x: CONTROL_TOWER_POSITION.x, y: CONTROL_TOWER_POSITION.y,
    baseZ: 31.0, width: 12.5, depth: 12.5, height: 4.2, glass: true },
];
