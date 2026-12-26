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

export const DEFAULT_PIC = "player";
export const DEFAULT_STUDENT = "none";

export interface SeatOption {
  readonly value: string;
  readonly label: string;
  readonly title?: string;
}

export interface ResolvedSeating {
  /** Effective controller mode — determined ONLY by PIC: player,
   *  instructor, or ai (full whole-model control; no pair/guardian). */
  readonly mode: ControlMode;
  /** 0 = AI baseline (loaded whole model); i = Student i (1-based). */
  readonly brainIndex: number;
  /** The separate learning-only Student selection: null = None,
   *  0 = AI, i = Student i. Never takes the levers. */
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
      title: "Arrows yoke \u00b7 Z/X rudder \u00b7 Q/A throttle \u00b7 F/G flaps \u00b7 C/V wheel brakes" },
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

/** The Student dropdown's options for a pool of N students. */
export function studentOptions(studentCount: number): SeatOption[] {
  const options: SeatOption[] = [
    { value: "none", label: "None" },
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

/** The Student dropdown's separate learning-only brain index:
 *  null = None, 0 = AI, i = Student i. */
export function resolveStudentBrain(student: string): number | null {
  if (student === "none") {
    return null;
  }
  const index = brainIndexOf(student);
  return index >= 0 ? index : null;
}

/** Derive the effective controller mode + flying brain from PIC alone.
 *  Student NEVER changes the mode or the flying brain; it only selects
 *  the separate learning-only brain. */
export function resolveSeating(pic: string, student: string): ResolvedSeating {
  const studentBrainIndex = resolveStudentBrain(student);
  if (pic === "player") {
    return { mode: "player", brainIndex: 0, studentBrainIndex };
  }
  if (pic === "instructor") {
    return { mode: "instructor", brainIndex: 0, studentBrainIndex };
  }
  if (pic === "ai") {
    return { mode: "ai", brainIndex: 0, studentBrainIndex };
  }
  const picBrain = brainIndexOf(pic);
  if (picBrain > 0) {
    return { mode: "ai", brainIndex: picBrain, studentBrainIndex };
  }
  return { mode: "player", brainIndex: 0, studentBrainIndex };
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
