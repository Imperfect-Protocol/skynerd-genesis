/** Ordered description fields for the pre-train architecture diagram.
 *
 * Taxonomy:
 *   READINGS   external flight-instrument / SensorFrame inputs
 *   PARAMETERS configuration / parameter inputs
 *   INPUTS     inputs that come from actual tensors
 *   STORES     what a relay / derived / lookup tensor stores
 *   OUTPUTS    outputs
 *   PASS-THROUGH  routed metadata not produced by learned weights
 *   TRAINING   deterministic vs learned status and how weights change
 *
 * Empty fields are omitted; the same ordered rows feed both the selection
 * info panel and the hover balloon.
 */
export interface NodeFields {
  readonly readings?: string;
  readonly parameters?: string;
  readonly inputs?: string;
  readonly stores?: string;
  readonly outputs?: string;
  readonly passThrough?: string;
  readonly training?: string;
}

export type NodeFieldKey =
  | "READINGS" | "PARAMETERS" | "INPUTS" | "STORES" | "OUTPUTS"
  | "PASS-THROUGH" | "TRAINING";

export interface NodeFieldRow {
  readonly key: NodeFieldKey;
  readonly label: NodeFieldKey;
  readonly value: string;
}

export function nodeFieldRows(fields: NodeFields): NodeFieldRow[] {
  const rows: NodeFieldRow[] = [];
  const add = (key: NodeFieldKey, value: string | undefined): void => {
    const trimmed = (value ?? "").trim();
    if (trimmed.length > 0) {
      rows.push({ key, label: key, value: trimmed });
    }
  };
  add("READINGS", fields.readings);
  add("PARAMETERS", fields.parameters);
  add("INPUTS", fields.inputs);
  add("STORES", fields.stores);
  add("OUTPUTS", fields.outputs);
  add("PASS-THROUGH", fields.passThrough);
  add("TRAINING", fields.training);
  return rows;
}
