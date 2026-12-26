/**
 * THE PILOT SELECTION — the two independent dropdowns' options and the
 * one small mapping from (PIC, Student) to the aircraft's ControlMode
 * and flying brain.
 *
 *   PIC      Player | Instructor | AI | Student 1..N
 *   Student  None   | AI         | Student 1..N
 *
 * `AI` is the trained-weights AI baseline brain (from file); `Student i`
 * is that individual student's brain (index i in the student pool).
 * The dropdown values are kept independent: changing one never rewrites
 * the other. The effective mode/brain is derived here.
 */
import type { ControlMode } from "../learning/guardian.js";

export const DEFAULT_PIC = "ai";
export const DEFAULT_SECOND_SEAT = "instructor";
/** Compatibility alias for the old Student dropdown default. */
export const DEFAULT_STUDENT = DEFAULT_SECOND_SEAT;

export interface SeatOption {
  readonly value: string;
  readonly label: string;
  readonly title?: string;
}

export type SecondSeatKind = "none" | "instructor" | "player" | "model";

export interface ResolvedSecondSeat {
  readonly kind: SecondSeatKind;
  /** 0 = AI, i = Student i; null for none/instructor/player. */
  readonly brainIndex: number | null;
}

export interface ResolvedSeating {
  /** Effective controller mode — determined ONLY by PIC: player,
   *  instructor, or ai (full whole-model control; no pair/guardian). */
  readonly mode: ControlMode;
  /** 0 = AI baseline (loaded whole model); i = Student i (1-based). */
  readonly brainIndex: number;
  /** Second Seat kind: none/instructor/player/model. */
  readonly secondSeatKind: SecondSeatKind;
  /** Second Seat model index (0 = AI, i = Student i) or null. */
  readonly secondSeatBrainIndex: number | null;
  /** Compatibility alias for secondSeatBrainIndex. */
  readonly studentBrainIndex: number | null;
}

/** Student i's option value (`student:3`). */
export function studentValue(index: number): string {
  return `student:${index}`;
}

/** Parse `student:i` to i, or 0 for `ai`, or -1 for `none`/unknown. */
function brainIndexOf(value: string): number {
  if (value === "ai") {
    return 0;
  }
  if (value.startsWith("student:")) {
    const index = Number.parseInt(value.slice("student:".length), 10);
    return Number.isFinite(index) && index > 0 ? index : -1;
  }
  return -1;
}

/** The PIC dropdown's options for a pool of N students. */
export function picOptions(studentCount: number): SeatOption[] {
  const options: SeatOption[] = [
    { value: "player", label: "Player",
      title: "Arrows yoke \u00b7 Z/X rudder \u00b7 Q/A throttle (A idle+stopped shuts engine) \u00b7 F/G flaps \u00b7 C/V wheel brakes" },
    { value: "instructor", label: "Instructor" },
    { value: "ai", label: "AI", title: "the trained-weights brain from file" },
  ];
  for (let i = 1; i <= studentCount; i++) {
    options.push({
      value: studentValue(i), label: `Student ${i}`,
      title: `Student ${i}'s pre-trained individual brain`,
    });
  }
  return options;
}

/** The Second Seat dropdown's 8 options (N = 4): None, Instructor,
 *  Player, AI, Student 1..N. */
export function secondSeatOptions(studentCount: number): SeatOption[] {
  const options: SeatOption[] = [
    { value: "none", label: "None" },
    { value: "instructor", label: "Instructor",
      title: "deterministic instructor hand as a comparison reference" },
    { value: "player", label: "Player",
      title: "player keyboard corrections overlaid on PIC's levers" },
    { value: "ai", label: "AI", title: "the trained-weights brain from file" },
  ];
  for (let i = 1; i <= studentCount; i++) {
    options.push({
      value: studentValue(i), label: `Student ${i}`,
      title: `Student ${i}'s pre-trained individual brain`,
    });
  }
  return options;
}

/** Compatibility alias for the renamed Second Seat dropdown. */
export function studentOptions(studentCount: number): SeatOption[] {
  return secondSeatOptions(studentCount);
}

/** Resolve the Second Seat dropdown's comparison/learning source. */
export function resolveSecondSeat(value: string): ResolvedSecondSeat {
  if (value === "none") {
    return { kind: "none", brainIndex: null };
  }
  if (value === "instructor") {
    return { kind: "instructor", brainIndex: null };
  }
  if (value === "player") {
    return { kind: "player", brainIndex: null };
  }
  const index = brainIndexOf(value);
  if (index >= 0) {
    return { kind: "model", brainIndex: index };
  }
  return { kind: "none", brainIndex: null };
}

/** Compatibility alias: model brain index (0 = AI, i = Student i) or
 *  null for None/Instructor/Player. */
export function resolveStudentBrain(student: string): number | null {
  return resolveSecondSeat(student).brainIndex;
}

/** Derive the effective controller mode + flying brain from PIC alone.
 *  Student NEVER changes the mode or the flying brain; it only selects
 *  the separate learning-only brain. */
export function resolveSeating(pic: string, secondSeat: string): ResolvedSeating {
  const second = resolveSecondSeat(secondSeat);
  const base = {
    secondSeatKind: second.kind,
    secondSeatBrainIndex: second.brainIndex,
    studentBrainIndex: second.brainIndex,
  };
  if (pic === "player") {
    return { mode: "player", brainIndex: 0, ...base };
  }
  if (pic === "instructor") {
    return { mode: "instructor", brainIndex: 0, ...base };
  }
  if (pic === "ai") {
    return { mode: "ai", brainIndex: 0, ...base };
  }
  const picBrain = brainIndexOf(pic);
  if (picBrain > 0) {
    return { mode: "ai", brainIndex: picBrain, ...base };
  }
  return { mode: "player", brainIndex: 0, ...base };
}

/** Legacy `mode#i` values (the old single Controls dropdown) mapped to
 *  the two new selections. Kept as a compatibility facade. */
export function seatingFromLegacy(value: string): {
  pic: string; student: string;
} {
  const hash = value.indexOf("#");
  const mode = hash < 0 ? value : value.slice(0, hash);
  const index = hash < 0 ? 0
    : Math.max(0, Number.parseInt(value.slice(hash + 1), 10) || 0);
  const student = index > 0 ? studentValue(index) : "ai";
  switch (mode) {
    case "player":
      return { pic: "player", student: "none" };
    case "instructor":
      return { pic: "instructor", student: "none" };
    case "ai":
      return index > 0
        ? { pic: studentValue(index), student: "none" }
        : { pic: "ai", student: "none" };
    case "both-player":
      return { pic: "player", student };
    case "both-suggest":
      return { pic: "instructor", student };
    case "both-guarded":
      return { pic: "ai", student };
    default:
      return { pic: DEFAULT_PIC, student: DEFAULT_STUDENT };
  }
}

/** Legacy mode → the two dropdown values (used to sync the UI when the
 *  selected Drone Attack drone's own mode changes). */
export function seatingFromMode(mode: ControlMode): {
  pic: string; student: string;
} {
  switch (mode) {
    case "player":
      return { pic: "player", student: "none" };
    case "instructor":
      return { pic: "instructor", student: "none" };
    case "ai":
      return { pic: "ai", student: "none" };
    case "both-player":
      return { pic: "player", student: "none" };
    case "both-suggest":
      return { pic: "instructor", student: "none" };
    case "both-guarded":
      return { pic: "ai", student: "none" };
  }
}
