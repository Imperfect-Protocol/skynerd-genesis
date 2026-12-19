/**
 * Brain runtime configuration loader (gap closure for plan §4.6 / §12).
 * Fail-closed: missing values required by the selected learning mode,
 * placeholder strings, hardware I/O, or a trainable arbiter are rejected
 * with explicit errors. Valid configuration is frozen and hash-keyed for
 * reproducible runs.
 */
import { hashStable } from "../core/hash.js";
import { type ProfileInput, AircraftProfile } from "./profile.js";

export type ConfigLearningMode = "off" | "shadow" | "sim_experiment";

export class ConfigError extends Error {
  constructor(message: string) {
    super(`brain-config: ${message}`);
  }
}

export interface BrainRuntimeConfig {
  readonly version: string;
  readonly hash: string;
  readonly brain: {
    readonly mode: "simulator_research";
    readonly learningMode: ConfigLearningMode;
    readonly deterministicReplay: boolean;
    readonly allowHardwareIo: false;
  };
  readonly learning: {
    readonly enabled: boolean;
    readonly eligibility: {
      readonly shortTauS: number | null;
      readonly longTauS: number | null;
    };
    readonly hebbian: {
      readonly learningRate: number | null;
      readonly minWeight: number | null;
      readonly maxWeight: number | null;
    };
    readonly antiHebbian: {
      readonly enabled: boolean;
      readonly groups: readonly (readonly string[])[];
    };
    readonly plasticityGate: {
      readonly requireValidOutcome: boolean;
      readonly requireSensorConfidence: boolean;
      readonly freezeOnCriticalEvent: boolean;
      readonly freezeOnActuatorFault: boolean;
    };
  };
  readonly safety: {
    readonly arbiterTrainable: false;
    readonly envelopeGuardEnabled: boolean;
    readonly actuatorBoundsEnabled: boolean;
    readonly unknownStatePolicy: "abstain_or_fallback";
  };
  readonly logging: {
    readonly recordRawFrames: boolean;
    readonly recordTensorActivations: boolean;
    readonly recordDecisions: boolean;
    readonly recordOutcomes: boolean;
    readonly recordWeightChanges: boolean;
  };
  readonly profile: AircraftProfile;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireBoolean(container: Record<string, unknown>, key: string,
                        path: string): boolean {
  const value = container[key];
  if (typeof value !== "boolean") {
    throw new ConfigError(`${path}.${key} must be boolean`);
  }
  return value;
}

function requireNumber(container: Record<string, unknown>, key: string,
                       path: string): number {
  const value = container[key];
  if (typeof value === "string" && value.includes("configured_from")) {
    throw new ConfigError(`${path}.${key} still contains a placeholder`);
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ConfigError(`${path}.${key} must be a finite number`);
  }
  return value;
}

function optionalNumber(container: Record<string, unknown>, key: string,
                        path: string, required: boolean): number | null {
  if (container[key] === undefined || container[key] === null) {
    if (required) {
      throw new ConfigError(`${path}.${key} is required by the selected mode`);
    }
    return null;
  }
  return requireNumber(container, key, path);
}

export function loadBrainConfig(raw: unknown): BrainRuntimeConfig {
  if (!isObject(raw)) {
    throw new ConfigError("configuration must be an object");
  }
  const brain = raw.brain;
  const learning = raw.learning;
  const safety = raw.safety;
  const logging = raw.logging;
  if (!isObject(brain) || !isObject(learning) || !isObject(safety)
      || !isObject(logging)) {
    throw new ConfigError(
      "brain, learning, safety and logging sections are all required");
  }
  if (brain.mode !== "simulator_research") {
    throw new ConfigError("brain.mode must be 'simulator_research'");
  }
  const learningModeRaw = brain.learning_mode;
  if (learningModeRaw !== "off" && learningModeRaw !== "shadow"
      && learningModeRaw !== "sim_experiment") {
    throw new ConfigError(
      "brain.learning_mode must be off | shadow | sim_experiment");
  }
  const learningMode: ConfigLearningMode = learningModeRaw;
  const deterministicReplay = requireBoolean(brain, "deterministic_replay",
    "brain");
  const allowHardware = requireBoolean(brain, "allow_hardware_io", "brain");
  if (allowHardware) {
    throw new ConfigError("brain.allow_hardware_io must remain false");
  }
  const learningEnabled = requireBoolean(learning, "enabled", "learning");
  const learningActive = learningMode !== "off";
  if (learningActive && !learningEnabled) {
    throw new ConfigError(
      "learning.enabled must be true when learning_mode is not off");
  }

  const eligibility = isObject(learning.eligibility) ? learning.eligibility
    : {};
  const hebbian = isObject(learning.hebbian) ? learning.hebbian : {};
  const antiHebbian = isObject(learning.anti_hebbian)
    ? learning.anti_hebbian : {};
  const gate = isObject(learning.plasticity_gate)
    ? learning.plasticity_gate : {};

  const shortTauS = optionalNumber(eligibility, "short_tau_sim_seconds",
    "learning.eligibility", learningActive);
  const longTauS = optionalNumber(eligibility, "long_tau_sim_seconds",
    "learning.eligibility", learningActive);
  if (shortTauS !== null && longTauS !== null
      && (shortTauS <= 0 || longTauS <= 0)) {
    throw new ConfigError("eligibility time constants must be positive");
  }
  const learningRate = optionalNumber(hebbian, "learning_rate",
    "learning.hebbian", learningActive);
  const minWeight = optionalNumber(hebbian, "min_weight",
    "learning.hebbian", learningActive);
  const maxWeight = optionalNumber(hebbian, "max_weight",
    "learning.hebbian", learningActive);
  if (minWeight !== null && maxWeight !== null && minWeight >= maxWeight) {
    throw new ConfigError("hebbian.min_weight must be below max_weight");
  }

  const antiEnabled = requireBoolean(antiHebbian, "enabled",
    "learning.anti_hebbian");
  const groupsRaw = antiHebbian.groups;
  if (!Array.isArray(groupsRaw)
      || !groupsRaw.every((group) => Array.isArray(group)
        && group.every((member) => typeof member === "string"))) {
    throw new ConfigError(
      "learning.anti_hebbian.groups must be an array of string arrays");
  }
  if (antiEnabled && groupsRaw.length === 0) {
    throw new ConfigError(
      "anti_hebbian.enabled requires at least one declared group");
  }

  const plasticityGate = {
    requireValidOutcome: requireBoolean(gate, "require_valid_outcome",
      "learning.plasticity_gate"),
    requireSensorConfidence: requireBoolean(gate, "require_sensor_confidence",
      "learning.plasticity_gate"),
    freezeOnCriticalEvent: requireBoolean(gate, "freeze_on_critical_event",
      "learning.plasticity_gate"),
    freezeOnActuatorFault: requireBoolean(gate, "freeze_on_actuator_fault",
      "learning.plasticity_gate"),
  };

  if (safety.arbiter_trainable !== false) {
    throw new ConfigError("safety.arbiter_trainable must remain false");
  }
  const envelopeGuardEnabled = requireBoolean(safety,
    "envelope_guard_enabled", "safety");
  const actuatorBoundsEnabled = requireBoolean(safety,
    "actuator_bounds_enabled", "safety");
  if (safety.unknown_state_policy !== "abstain_or_fallback") {
    throw new ConfigError(
      "safety.unknown_state_policy must be 'abstain_or_fallback'");
  }

  const loggingConfig = {
    recordRawFrames: requireBoolean(logging, "record_raw_frames", "logging"),
    recordTensorActivations: requireBoolean(logging,
      "record_tensor_activations", "logging"),
    recordDecisions: requireBoolean(logging, "record_decisions", "logging"),
    recordOutcomes: requireBoolean(logging, "record_outcomes", "logging"),
    recordWeightChanges: requireBoolean(logging, "record_weight_changes",
      "logging"),
  };

  const profileInput = isObject(raw.profile)
    ? raw.profile as ProfileInput : {};
  const profile = new AircraftProfile(profileInput);
  const version = typeof raw.version === "string" && raw.version.length > 0
    ? raw.version : "brain-config-v1";

  const body = {
    version,
    brain: {
      mode: "simulator_research" as const,
      learningMode,
      deterministicReplay,
      allowHardwareIo: false as const,
    },
    learning: {
      enabled: learningEnabled,
      eligibility: { shortTauS, longTauS },
      hebbian: { learningRate, minWeight, maxWeight },
      antiHebbian: {
        enabled: antiEnabled,
        groups: groupsRaw.map((group: string[]) => [...group]),
      },
      plasticityGate,
    },
    safety: {
      arbiterTrainable: false as const,
      envelopeGuardEnabled,
      actuatorBoundsEnabled,
      unknownStatePolicy: "abstain_or_fallback" as const,
    },
    logging: loggingConfig,
    profile,
  };
  const hash = hashStable({
    ...body,
    profile: { ...profileInput, version: profile.version },
  });
  return Object.freeze({ ...body, hash });
}
