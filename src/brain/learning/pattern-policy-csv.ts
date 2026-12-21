/**
 * CSV checkpoint format for the element-gated pattern policy.
 *
 * The trained weights live in `weights/takeoff-pattern-policy.csv` as
 * plain CSV rows so they are inspectable and editable without JSON
 * tooling:
 *
 *   # version=pattern-policy/1
 *   # name=takeoff-initial
 *   # mapHash=...
 *   # inputSize=94
 *   # outputSize=4
 *   # elementCount=21
 *   element,output,term,index,value
 *   0,0,bias,0,0.0
 *   0,0,weight,0,-0.0123
 *   ...
 *
 * Comments carry the checkpoint metadata; each data row is one bias or
 * one weight for an element bank and output channel.
 */
import type { PatternPolicySnapshot } from "./pattern-policy.js";

export interface PatternPolicyCsvCheckpoint {
  readonly version: "pattern-policy/1";
  readonly name?: string;
  readonly mapVersion?: string;
  readonly mapHash?: string;
  readonly featureCount?: number;
  readonly snapshot: PatternPolicySnapshot;
}

export interface PatternPolicyCsvMetadata {
  readonly name?: string;
  readonly mapVersion?: string;
  readonly mapHash?: string;
  readonly featureCount?: number;
}

function numberText(value: number): string {
  if (!Number.isFinite(value)) {
    throw new Error("pattern-policy-csv: non-finite weight");
  }
  return Object.is(value, -0) ? "0" : String(value);
}

export function serializePatternPolicyCsv(
  snapshot: PatternPolicySnapshot,
  metadata: PatternPolicyCsvMetadata = {},
): string {
  if (snapshot.version !== "pattern-policy/1") {
    throw new Error("pattern-policy-csv: unsupported snapshot version");
  }
  if (snapshot.weights.length !== snapshot.elementCount
      || snapshot.biases.length !== snapshot.elementCount) {
    throw new Error("pattern-policy-csv: element bank count mismatch");
  }
  const lines: string[] = [];
  lines.push(`# version=${snapshot.version}`);
  if (metadata.name !== undefined) {
    lines.push(`# name=${metadata.name}`);
  }
  if (metadata.mapVersion !== undefined) {
    lines.push(`# mapVersion=${metadata.mapVersion}`);
  }
  if (metadata.mapHash !== undefined) {
    lines.push(`# mapHash=${metadata.mapHash}`);
  }
  if (metadata.featureCount !== undefined) {
    lines.push(`# featureCount=${metadata.featureCount}`);
  }
  lines.push(`# inputSize=${snapshot.inputSize}`);
  lines.push(`# outputSize=${snapshot.outputSize}`);
  lines.push(`# elementCount=${snapshot.elementCount}`);
  lines.push("element,output,term,index,value");
  for (let element = 0; element < snapshot.elementCount; element++) {
    const weights = snapshot.weights[element];
    const biases = snapshot.biases[element];
    if (weights.length !== snapshot.outputSize * snapshot.inputSize
        || biases.length !== snapshot.outputSize) {
      throw new Error("pattern-policy-csv: bank shape mismatch");
    }
    for (let output = 0; output < snapshot.outputSize; output++) {
      lines.push(`${element},${output},bias,0,${numberText(biases[output])}`);
      for (let index = 0; index < snapshot.inputSize; index++) {
        const value = weights[output * snapshot.inputSize + index];
        lines.push(`${element},${output},weight,${index},${numberText(value)}`);
      }
    }
  }
  return `${lines.join("\n")}\n`;
}

function parseInteger(value: string, label: string): number {
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < 0) {
    throw new Error(`pattern-policy-csv: invalid ${label}`);
  }
  return parsed;
}

export function parsePatternPolicyCsv(
  text: string,
): PatternPolicyCsvCheckpoint {
  const meta = new Map<string, string>();
  let inputSize = -1;
  let outputSize = -1;
  let elementCount = -1;
  let weights: number[][][] | null = null;
  let biases: number[][] | null = null;
  let headerSeen = false;
  let weightRows = 0;
  let biasRows = 0;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.length === 0) {
      continue;
    }
    if (line.startsWith("#")) {
      const body = line.slice(1).trim();
      const equals = body.indexOf("=");
      if (equals > 0) {
        meta.set(body.slice(0, equals).trim(), body.slice(equals + 1).trim());
      }
      continue;
    }
    if (!headerSeen) {
      if (line !== "element,output,term,index,value") {
        throw new Error("pattern-policy-csv: missing header");
      }
      inputSize = parseInteger(meta.get("inputSize") ?? "", "inputSize");
      outputSize = parseInteger(meta.get("outputSize") ?? "", "outputSize");
      elementCount = parseInteger(meta.get("elementCount") ?? "", "elementCount");
      if (inputSize === 0 || outputSize === 0 || elementCount === 0) {
        throw new Error("pattern-policy-csv: empty shape");
      }
      weights = Array.from({ length: elementCount }, () =>
        Array.from({ length: outputSize }, () =>
          new Array<number>(inputSize).fill(0.0)));
      biases = Array.from({ length: elementCount }, () =>
        new Array<number>(outputSize).fill(0.0));
      headerSeen = true;
      continue;
    }
    const fields = line.split(",");
    if (fields.length !== 5) {
      throw new Error("pattern-policy-csv: malformed row");
    }
    const element = parseInteger(fields[0], "element");
    const output = parseInteger(fields[1], "output");
    const term = fields[2].trim();
    const index = parseInteger(fields[3], "index");
    const value = Number(fields[4]);
    if (!Number.isFinite(value)) {
      throw new Error("pattern-policy-csv: non-finite value");
    }
    if (element >= elementCount || output >= outputSize) {
      throw new Error("pattern-policy-csv: row out of bounds");
    }
    if (term === "bias") {
      if (index !== 0) {
        throw new Error("pattern-policy-csv: bias index must be 0");
      }
      biases![element][output] = value;
      biasRows += 1;
    } else if (term === "weight") {
      if (index >= inputSize) {
        throw new Error("pattern-policy-csv: weight index out of bounds");
      }
      weights![element][output][index] = value;
      weightRows += 1;
    } else {
      throw new Error(`pattern-policy-csv: unknown term ${term}`);
    }
  }
  if (!headerSeen || weights === null || biases === null) {
    throw new Error("pattern-policy-csv: empty file");
  }
  if (biasRows !== elementCount * outputSize
      || weightRows !== elementCount * outputSize * inputSize) {
    throw new Error("pattern-policy-csv: incomplete weights");
  }
  const version = meta.get("version") ?? "pattern-policy/1";
  if (version !== "pattern-policy/1") {
    throw new Error("pattern-policy-csv: unsupported version");
  }
  const featureCountText = meta.get("featureCount");
  const featureCount = featureCountText === undefined
    ? inputSize : parseInteger(featureCountText, "featureCount");
  if (featureCount !== inputSize) {
    throw new Error("pattern-policy-csv: featureCount mismatch");
  }
  const checkpoint: PatternPolicyCsvCheckpoint = {
    version: "pattern-policy/1",
    ...(meta.has("name") ? { name: meta.get("name")! } : {}),
    ...(meta.has("mapVersion") ? { mapVersion: meta.get("mapVersion")! } : {}),
    ...(meta.has("mapHash") ? { mapHash: meta.get("mapHash")! } : {}),
    featureCount,
    snapshot: {
      version: "pattern-policy/1",
      inputSize,
      outputSize,
      elementCount,
      weights: weights.map((bank) => bank.flatMap((row) => [...row])),
      biases: biases.map((row) => [...row]),
    },
  };
  return checkpoint;
}
