/** Live mission brain backed by the one unified tensor network. */
import { DEFAULT_PROFILE, type AircraftProfile }
  from "../brain/config/profile.js";
import {
  FuzzyFeatureBuilder, UnifiedTensorNetwork, cloneUnifiedSnapshot,
} from "../brain/learning/unified-network.js";
import { ImpulseServo } from "../brain/learning/impulse-servo.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { DEFAULT_TENSOR_MAP, type TensorMap }
  from "../brain/tensors/tensor-map.js";
import { SURFACE_LIMITS } from "../physics/surfaces.js";
import { getUnifiedNetwork } from "./weights-store.js";
import { unifiedExecutionTarget } from "../brain/learning/unified-training-rules.js";
import { levelOf } from "../learning/instruments.js";
import { ACTION_HOLD } from "../learning/servo-tensor.js";
import type { PatternBrain } from "../learning/school.js";

export class UnifiedMissionBrain implements PatternBrain {
  private readonly builder: FuzzyFeatureBuilder;
  private readonly servo: ImpulseServo;
  private readonly throttleChannel: number;
  private lastTick = -1;
  private lastFeatures: number[] | null = null;
  private lastChoices: Int32Array | null = null;

  /** The latest per-channel lever decisions (destination stops). */
  get choices(): Int32Array | null {
    return this.lastChoices;
  }

  constructor(readonly network: UnifiedTensorNetwork,
              readonly missionIndex: number,
              readonly profile: AircraftProfile = DEFAULT_PROFILE,
              readonly map: TensorMap = DEFAULT_TENSOR_MAP) {
    this.builder = new FuzzyFeatureBuilder(profile, {
      inputSize: network.snapshot.interoceptiveInputSize,
      outputCount: network.snapshot.interoceptiveOutputCount,
      weights: network.snapshot.interoceptiveWeights,
      biases: network.snapshot.interoceptiveBiases,
    });
    this.throttleChannel = map.outputs.findIndex(
      (output) => output.channel === "throttle");
    this.servo = new ImpulseServo({
      limits: map.outputs.map((output, channel) =>
        output.limit ?? SURFACE_LIMITS[channel] ?? [-1, 1]),
      maxSurfaceRateRadS: map.actuator.maxSurfaceRateRadS,
      maxThrottleRatePerS: map.actuator.maxThrottleRatePerS,
      throttleChannel: this.throttleChannel >= 0
        ? this.throttleChannel : undefined,
    });
  }

  reset(initial?: ArrayLike<number>): void {
    this.builder.reset();
    this.servo.reset(initial);
    this.lastChoices = null;
  }

  predict(tick: number, aircraft: Parameters<typeof observeAircraft>[0],
          world: Parameters<typeof observeAircraft>[1],
          cursor: Parameters<PatternBrain["predict"]>[3],
          controlsBefore: ArrayLike<number>, dt: number):
    { controls: Float64Array; elementId: number } {
    const frame = observeAircraft(aircraft, world,
      episodeId("unified-live"), frameId(`unified-live-${tick}`), tick, dt,
      { syntheticAerodynamicChannels: true });
    const readings = cursor.readings(aircraft.body);
    const pattern = cursor.current.pattern(readings, cursor);
    const features = this.builder.encode(frame, pattern);
    this.lastTick = tick;
    this.lastFeatures = features;
    const skills = this.network.skills(this.missionIndex, cursor.index);
    const urgency = this.network.intuition(this.missionIndex,
      this.builder.intuitionBase(features),
      skills.elementWeights, skills.expectedAnomaly);
    const elementWeights = new Float64Array(skills.elementWeights.length);
    for (let index = 0; index < elementWeights.length; index++) {
      elementWeights[index] = (skills.elementWeights[index] ?? 0.0)
        * (1.0 - urgency)
        + (skills.emergencyWeights[index] ?? 0.0) * urgency;
    }
    const normalized = this.network.execution(
      this.missionIndex, features, elementWeights);
    const raw = new Float64Array(normalized.length);
    for (let channel = 0; channel < normalized.length; channel++) {
      const [low, high] = this.map.outputs[channel]?.limit
        ?? SURFACE_LIMITS[channel];
      const target = Math.max(-1.0, Math.min(1.0,
        normalized[channel] ?? 0.0));
      raw[channel] = low + (target + 1.0) / 2.0 * (high - low);
    }
    const force = new Float64Array(raw.length);
    const actions = new Int32Array(4).fill(ACTION_HOLD);
    for (let channel = 0; channel < raw.length; channel++) {
      const rate = channel === this.throttleChannel
        ? this.map.actuator.maxThrottleRatePerS
        : this.map.actuator.maxSurfaceRateRadS;
      const maxDelta = rate * dt;
      force[channel] = maxDelta > 0
        ? (raw[channel] - this.servo.position(channel)) / maxDelta : 0.0;
      const destination = levelOf(channel, raw[channel]);
      if (destination !== levelOf(channel, this.servo.position(channel))) {
        actions[channel] = destination;
      }
    }
    this.lastChoices = actions;
    const controls = this.servo.step(force, dt);
    let elementId = 0;
    let best = -Infinity;
    for (let index = 0; index < elementWeights.length; index++) {
      if (elementWeights[index] > best) {
        best = elementWeights[index];
        elementId = index;
      }
    }
    return { controls, elementId };
  }

  /** In-flight Pair practice: same feature builder, energy weights,
   *  element bank, and execution target scaling as offline training. */
  learnFromInstructor(tick: number, aircraft: Parameters<typeof observeAircraft>[0],
                      world: Parameters<typeof observeAircraft>[1],
                      cursor: Parameters<PatternBrain["predict"]>[3],
                      rawTargets: ArrayLike<number>, dt: number): void {
    let features = this.lastFeatures;
    if (this.lastTick !== tick || features === null) {
      const frame = observeAircraft(aircraft, world,
        episodeId("unified-learn"), frameId(`unified-learn-${tick}`),
        tick, dt, { syntheticAerodynamicChannels: true });
      const readings = cursor.readings(aircraft.body);
      const pattern = cursor.current.pattern(readings, cursor);
      features = this.builder.encode(frame, pattern);
    }
    const missionName = this.network.missionNames[this.missionIndex]
      ?? "level_cruise";
    const target = unifiedExecutionTarget(rawTargets, missionName, this.map);
    this.network.learnExecution(this.missionIndex,
      cursor.current.elementId, features, target, 0.02);
  }
}

export function makeUnifiedLessonPatternBrain(lessonName: string,
  cloneSnapshot: boolean = false): PatternBrain | null {
  const loaded = getUnifiedNetwork();
  if (loaded === null) {
    return null;
  }
  const snapshot = cloneSnapshot ? cloneUnifiedSnapshot(loaded) : loaded;
  let network: UnifiedTensorNetwork;
  try {
    network = UnifiedTensorNetwork.fromSnapshot(snapshot);
  } catch {
    return null;
  }
  const missionIndex = network.missionIndex(lessonName);
  if (missionIndex < 0) {
    return null;
  }
  return new UnifiedMissionBrain(network, missionIndex);
}
