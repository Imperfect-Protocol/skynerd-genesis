/**
 * The boot dialog's pre-training table rows — pure, importable in Node
 * tests. Group 0 is a direct projection of the 3D architecture diagram
 * (the same ordered tensor nodes that build ASTRA_CUBE_SPOTS, with the
 * same humanized labels); group 1 is the grouped flight lessons with
 * their own per-lesson accuracy and sample/iteration counters.
 */
import { ASTRA_CUBE_SPOTS, humanizeLabel } from "./boot-brain.js";
import type { BootPretrainRow } from "./unified-boot-pretrainer.js";
import type { PretrainProgress } from "./pretrain-orchestrator.js";

export interface PretrainTensorRowSpec {
  readonly id: string;
  readonly label: string;
  readonly role: string;
  readonly dims: string;
}

/** The 3D diagram's tensor nodes in diagram order, labelled exactly as
 *  the diagram renders them. */
export function pretrainTensorRowSpecs(): PretrainTensorRowSpec[] {
  return ASTRA_CUBE_SPOTS
    .filter((spot) => spot.kind === "tensor")
    .map((spot) => ({
      id: spot.id,
      label: humanizeLabel(spot.name),
      role: spot.role,
      dims: spot.dims,
    }));
}

/** The diagram activity map shared by the 3D cubes and tensor rows. */
export function pretrainDiagramActivity(progress: PretrainProgress):
  Record<string, number> {
  return Object.fromEntries(
    ASTRA_CUBE_SPOTS.map((spot) => [spot.id, progress.fraction]));
}

export function pretrainBootRows(
  progress: PretrainProgress,
  activity: Readonly<Record<string, number>> =
    pretrainDiagramActivity(progress),
): BootPretrainRow[] {
  const status = progress.done ? "done" as const : "training" as const;
  const rows: BootPretrainRow[] = [];
  for (const spec of pretrainTensorRowSpecs()) {
    const value = Math.max(0, Math.min(1,
      activity[spec.id] ?? progress.fraction));
    rows.push({
      group: 0, groupLabel: "TENSORS POST-TRAINED", kind: "tensor",
      label: spec.label,
      detail: `${(value * 100).toFixed(0)}% diagram activity · ${spec.role}`
        + ` · ${spec.dims}`,
      iteration: Math.max(0, progress.currentClass - 1),
      target: 1,
      sample: null,
      samples: null,
      accuracy: null,
      status,
    });
  }
  for (const lesson of progress.lessons) {
    rows.push({
      group: 1, groupLabel: "GROUPED FLIGHT LESSONS", kind: "lesson",
      label: lesson.name,
      detail: `${lesson.total.toLocaleString()} samples total`
        + ` · ${lesson.completed.toLocaleString()} completed`,
      iteration: lesson.completed,
      target: 1,
      sample: lesson.sample,
      samples: lesson.samples,
      accuracy: lesson.accuracy ?? null,
      status,
    });
  }
  return rows;
}
