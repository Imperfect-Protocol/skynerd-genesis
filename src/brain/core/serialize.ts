/**
 * Serialization (M1): tensor frames serialize to plain JSON objects and
 * back with full fidelity — axis ORDER is carried explicitly so a
 * round-trip never silently permutes the `A x B -> C x D` shape.
 */
import { type AxisId, type FrameId, type TensorId, axisId, frameId,
  tensorId, type ModelVersion, modelVersion } from "./ids.js";
import { AxisSpec, AxisActivation } from "./axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "./tensor.js";

interface AxisSpecJson {
  id: string;
  labels: string[];
  kind: string;
  unknownPolicy: string;
  units?: string;
  referenceFrame?: string;
}

interface TensorSpecJson {
  tensorId: string;
  inputs: string[];
  outputs: AxisSpecJson[];
  modelKind: string;
  version: string;
  configVersion?: string;
}

interface FrameJson {
  tensorId: string;
  frameId: string;
  simTick: number;
  version: string;
  axes: Array<{
    axisId: string;
    values: number[];
    valid: boolean;
    confidence: number;
    observedAtTick: number;
    sourceIds: string[];
    explicitUnknown: boolean;
  }>;
}

function parseAxisSpec(json: AxisSpecJson): AxisSpec {
  return new AxisSpec(axisId(json.id), json.labels,
    json.kind as AxisSpec["kind"], json.unknownPolicy as AxisSpec["unknownPolicy"],
    json.units, json.referenceFrame);
}

/** Serialize/deserialize a TensorSpec. */
export function encodeSpec(spec: TensorSpec): TensorSpecJson {
  return {
    tensorId: spec.tensorId,
    inputs: spec.inputAxes.map((ref) => ref.id),
    outputs: spec.outputAxes.map((axis) => ({
      id: axis.id, labels: [...axis.labels], kind: axis.kind,
      unknownPolicy: axis.unknownPolicy, units: axis.units,
      referenceFrame: axis.referenceFrame,
    })),
    modelKind: spec.modelKind,
    version: spec.version,
    configVersion: spec.configVersion,
  };
}

export function decodeSpec(json: TensorSpecJson): TensorSpec {
  const specById = new Map<string, AxisSpec>(
    json.outputs.map((axis) => [axis.id, parseAxisSpec(axis)]));
  const inputs = json.inputs.map((ref) => {
    const [tensor, axis] = ref.split(".");
    return new AxisRef(tensorId(tensor), axisId(axis));
  });
  return new TensorSpec(tensorId(json.tensorId), inputs,
    json.outputs.map((axis) => specById.get(axis.id)!),
    json.modelKind as TensorSpec["modelKind"], modelVersion(json.version),
    json.configVersion ?? "");
}

/** Serialize a frame; axis order is the array order and is preserved. */
export function encodeFrame(frame: TensorFrame): FrameJson {
  return {
    tensorId: frame.spec.tensorId,
    frameId: frame.frameId,
    simTick: frame.simTick,
    version: frame.spec.version,
    axes: frame.axisOrder.map((axisId) => {
      const activation = frame.activation(axisId);
      return {
        axisId,
        values: [...activation.values],
        valid: activation.valid,
        confidence: activation.confidence,
        observedAtTick: activation.observedAtTick,
        sourceIds: [...activation.sourceIds],
        explicitUnknown: activation.isUnknown() && activation.valid,
      };
    }),
  };
}

/** Rebuild a frame against the spec it was produced by. */
export function decodeFrame(spec: TensorSpec, json: FrameJson): TensorFrame {
  if (json.tensorId !== spec.tensorId) {
    throw new Error(`frame belongs to ${json.tensorId}, spec is ${spec.tensorId}`);
  }
  if (json.version !== spec.version) {
    throw new Error(`frame version ${json.version} != spec version ${spec.version}`);
  }
  const axes = new Map<AxisId, AxisActivation>();
  for (const axis of json.axes) {
    axes.set(axisId(axis.axisId), AxisActivation.create(
      spec.outputSpec(axisId(axis.axisId)), axis.values, {
        valid: axis.valid,
        confidence: axis.confidence,
        observedAtTick: axis.observedAtTick,
        sourceIds: axis.sourceIds,
        explicitUnknown: axis.explicitUnknown,
      }));
  }
  return TensorFrame.create(spec, frameId(json.frameId), json.simTick, axes);
}

/** Round-trip a frame through JSON text without semantic loss. */
export function roundTrip(frame: TensorFrame): TensorFrame {
  const spec = frame.spec;
  const text = JSON.stringify(encodeFrame(frame));
  return decodeFrame(spec, JSON.parse(text) as FrameJson);
}
