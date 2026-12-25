/**
 * Typed identifiers for the brain's contracts (M1). Branded string types:
 * an AxisId is never accidentally a TensorId. Constructors are the only
 * way in; they are cheap identity functions, validated at the boundary
 * that parses external data.
 */
declare const brand: unique symbol;
type Brand<T, B> = T & { readonly [brand]: B };

export type AxisId = Brand<string, "AxisId">;
export type TensorId = Brand<string, "TensorId">;
export type FrameId = Brand<string, "FrameId">;
export type SensorId = Brand<string, "SensorId">;
export type FeatureId = Brand<string, "FeatureId">;
export type EpisodeId = Brand<string, "EpisodeId">;
export type DecisionId = Brand<string, "DecisionId">;
export type OutcomeId = Brand<string, "OutcomeId">;
export type ModelVersion = Brand<string, "ModelVersion">;
export type ContextId = Brand<string, "ContextId">;
export type AxisRefId = Brand<string, "AxisRefId">;

export const axisId = (id: string): AxisId => id as AxisId;
export const tensorId = (id: string): TensorId => id as TensorId;
export const frameId = (id: string): FrameId => id as FrameId;
export const sensorId = (id: string): SensorId => id as SensorId;
export const featureId = (id: string): FeatureId => id as FeatureId;
export const episodeId = (id: string): EpisodeId => id as EpisodeId;
export const decisionId = (id: string): DecisionId => id as DecisionId;
export const outcomeId = (id: string): OutcomeId => id as OutcomeId;
export const modelVersion = (id: string): ModelVersion => id as ModelVersion;
export const contextId = (id: string): ContextId => id as ContextId;
export const axisRefId = (id: string): AxisRefId => id as AxisRefId;

/** Canonical tensor identifiers of the Astra architecture. */
export const TENSOR_IDS = {
  location: tensorId("NavigationTensor"),
  flight: tensorId("InertialTensor"),
  energy: tensorId("InteroceptiveTensor"),
  controls: tensorId("ControlsTensor"),
  maneuver: tensorId("ManeuverTensor"),
  manoeuvre: tensorId("ManoeuvreTensor"),
  executive: tensorId("ExecutiveTensor"),
  intuition: tensorId("IntuitionTensor"),
  servo: tensorId("ServoTensor"),
  actuatorFeedback: tensorId("ActuatorFeedbackTensor"),
  error: tensorId("ErrorTensor"),
} as const;
export type BrainTensorId =
  (typeof TENSOR_IDS)[keyof typeof TENSOR_IDS];
