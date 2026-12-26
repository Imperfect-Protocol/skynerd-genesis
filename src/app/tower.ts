/**
 * The control tower's shared geometry: a true 3D three-box assembly beside
 * the runway (two-storey base, tall shaft, wider glass cab). Rendering and
 * collision both read these boxes.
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
    baseZ: 0.0, width: 16.0, depth: 12.0, height: 8.0, storeys: 2 },
  { id: "shaft", x: CONTROL_TOWER_POSITION.x, y: CONTROL_TOWER_POSITION.y,
    baseZ: 8.0, width: 6.0, depth: 6.0, height: 22.0 },
  { id: "cab", x: CONTROL_TOWER_POSITION.x, y: CONTROL_TOWER_POSITION.y,
    baseZ: 30.0, width: 12.0, depth: 12.0, height: 4.0, glass: true },
];
