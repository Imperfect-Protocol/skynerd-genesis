/**
 * The Flight School curriculum's pretraining groups (the boot dialog's
 * briefing sheet). Group 0 is the bare deterministic tensor
 * classifications; the rest are the flight lessons in progression order.
 * Each group now has its own racing worker thread; the list only names
 * the groups and owns their lesson membership.
 */
export interface PretrainGroup {
  readonly id: string;
  readonly label: string;
  /** Empty for the deterministic tensor group. */
  readonly lessons: readonly string[];
}

export const PRETRAIN_GROUPS: readonly PretrainGroup[] = [
  { id: "tensors", label: "DETERMINISTIC TENSORS", lessons: [] },
  {
    id: "basics", label: "BASIC FLIGHT", lessons: [
      "level_cruise", "climb_to_5000", "descend_to_1000",
      "turn_left_180", "turn_right_180",
      "climbing_turn_left_180", "climbing_turn_right_180",
      "descending_turn_left_180", "descending_turn_right_180",
    ],
  },
  { id: "takeoff", label: "TAKEOFF", lessons: ["takeoff"] },
  {
    id: "steep", label: "STEEP TURNS", lessons: [
      "steep_turn_left_180", "steep_turn_right_180",
      "steep_climbing_turn_left_180", "steep_climbing_turn_right_180",
      "steep_descending_turn_left_180", "steep_descending_turn_right_180",
    ],
  },
  { id: "stall", label: "STALL RECOVERY", lessons: ["stall_recovery"] },
  {
    id: "spin", label: "SPIN RECOVERY", lessons: [
      "spin_recovery_left", "spin_recovery_right",
    ],
  },
  { id: "comprehensive", label: "COMPREHENSIVE FLIGHT",
    lessons: ["comprehensive"] },
] as const;

/** Every curriculum lesson belongs to exactly one group. */
export function groupOfLesson(name: string): number {
  const index = PRETRAIN_GROUPS.findIndex((group) =>
    group.lessons.includes(name));
  if (index < 0) {
    throw new Error(`boot-groups: unknown lesson ${name}`);
  }
  return index;
}
