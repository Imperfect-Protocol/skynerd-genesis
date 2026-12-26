/** Live manoeuvre brain backed by the one unified tensor network. */
import { DEFAULT_PROFILE, type AircraftProfile }
  from "../brain/config/profile.js";
import {
  FuzzyFeatureBuilder, UnifiedTensorNetwork, cloneUnifiedSnapshot,
  type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import { ImpulseServo } from "../brain/learning/impulse-servo.js";
import { EmergencyLatch } from "../brain/learning/emergency-latch.js";
import {
  GENTLE_CONTROL_RATES, applyGentleControlLimits, gentleServoForce,
} from "../brain/learning/gentle-guard.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { episodeId, frameId } from "../brain/core/ids.js";
import { DEFAULT_TENSOR_MAP, type TensorMap }
  from "../brain/tensors/tensor-map.js";
import { FuzzyNavigationTensor } from "../brain/tensors/fuzzy.js";
import { type ManoeuvreTensorEncoding }
  from "../brain/tensors/manoeuvre.js";
import {
  PlanExecutor, planForManoeuvre,
} from "../brain/learning/plan-executor.js";
import { SURFACE_LIMITS } from "../physics/surfaces.js";
import { getUnifiedNetwork } from "./weights-store.js";
import { unifiedExecutiveTarget } from "../brain/learning/unified-training-rules.js";
import { levelOf } from "../learning/instruments.js";
import { ACTION_HOLD } from "../learning/servo-tensor.js";
import type { PatternBrain } from "../learning/school.js";

const RECOVERY_PHASE_NAMES = new Set([
  "push", "opposite rudder", "dive", "climb", "level off",
]);

export class UnifiedManoeuvreBrain implements PatternBrain {
  private readonly builder: FuzzyFeatureBuilder;
  private readonly navigationTensor: FuzzyNavigationTensor;
  private readonly servo: ImpulseServo;
  private readonly throttleChannel: number;
  private readonly plan: PlanExecutor;
  private lastTick = -1;
  private lastFeatures: number[] | null = null;
  private lastChoices: Int32Array | null = null;
  private lastPlanTick = -1;
  private lastManoeuvre: ManoeuvreTensorEncoding | null = null;
  private lastUrgency = 0;
  private readonly emergencyLatch = new EmergencyLatch();

  /** The latest per-channel lever decisions (destination stops). */
  get choices(): Int32Array | null {
    return this.lastChoices;
  }

  constructor(readonly network: UnifiedTensorNetwork,
              readonly manoeuvreIndex: number,
              readonly profile: AircraftProfile = DEFAULT_PROFILE,
              readonly map: TensorMap = DEFAULT_TENSOR_MAP,
              plan: PlanExecutor | null = null,
              readonly lessonName?: string,
              readonly learningEnabled: boolean = true) {
    this.builder = new FuzzyFeatureBuilder(profile, {
      inputSize: network.snapshot.interoceptiveInputSize,
      outputCount: network.snapshot.interoceptiveOutputCount,
      weights: network.snapshot.interoceptiveWeights,
      biases: network.snapshot.interoceptiveBiases,
    });
    this.navigationTensor = new FuzzyNavigationTensor(profile);
    this.plan = plan ?? new PlanExecutor(profile, network.manoeuvreNames, [{
      label: network.manoeuvreNames[manoeuvreIndex] ?? "manoeuvre",
      manoeuvre: network.manoeuvreNames[manoeuvreIndex] ?? "",
      trigger: { kind: "none" },
      phaseStart: 0,
    }]);
    this.throttleChannel = map.outputs.findIndex(
      (output) => output.channel === "throttle");
    this.servo = new ImpulseServo({
      limits: map.outputs.map((output, channel) =>
        output.limit ?? SURFACE_LIMITS[channel] ?? [-1, 1]),
      maxSurfaceRateRadS: GENTLE_CONTROL_RATES.surfaceMax,
      maxThrottleRatePerS: map.actuator.maxThrottleRatePerS,
      throttleChannel: this.throttleChannel >= 0
        ? this.throttleChannel : undefined,
    });
  }

  reset(initial?: ArrayLike<number>): void {
    this.builder.reset();
    this.plan.reset();
    this.servo.reset(initial);
    this.lastChoices = null;
    this.lastFeatures = null;
    this.lastPlanTick = -1;
    this.lastManoeuvre = null;
    this.lastUrgency = 0;
    this.emergencyLatch.reset();
  }

  private observeManoeuvre(frame: Parameters<typeof this.builder.encode>[0],
                           tick: number): ManoeuvreTensorEncoding {
    if (this.lastManoeuvre !== null && this.lastPlanTick === tick) {
      return this.lastManoeuvre;
    }
    const navigation = this.navigationTensor.encode(frame);
    const encoding = this.plan.step(navigation, tick, this.lastUrgency);
    this.lastManoeuvre = encoding;
    this.lastPlanTick = tick;
    return encoding;
  }

  private phaseIndexFor(cursor: Parameters<PatternBrain["predict"]>[3],
                        manoeuvre: ManoeuvreTensorEncoding): number {
    const phaseCount = this.network.snapshot.phaseCounts[manoeuvre.selected] ?? 1;
    const phaseStart = this.plan.currentLeg.phaseStart ?? 0;
    return Math.max(0, Math.min(phaseCount - 1, cursor.index - phaseStart));
  }

  private patternFor(cursor: Parameters<PatternBrain["predict"]>[3],
                     readings: ReturnType<Parameters<PatternBrain["predict"]>[3]["readings"]>,
                     manoeuvre: ManoeuvreTensorEncoding) {
    const base = cursor.current.pattern(readings, cursor);
    if (this.network.manoeuvreNames[manoeuvre.selected] !== "head_to") {
      return base;
    }
    const target = this.plan.currentLeg.parameters?.waypoint_bearing;
    if (typeof target !== "number") return base;
    const error = Math.atan2(Math.sin(target - readings.heading),
      Math.cos(target - readings.heading));
    return {
      ...base,
      headingError: error,
      turnRemaining: error,
      hasHeadingTarget: true,
    };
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
    const manoeuvre = this.observeManoeuvre(frame, tick);
    const pattern = this.patternFor(cursor, readings, manoeuvre);
    const features = this.builder.encode(frame, pattern);
    this.lastTick = tick;
    this.lastFeatures = features;
    const intuitionBase = this.builder.intuitionBase(features);
    const resolution = this.network.resolveManoeuvre(
      manoeuvre.selected, intuitionBase, manoeuvre.parameterVector);
    const activeManoeuvre = resolution.manoeuvreIndex;
    const phase = resolution.phaseIndex !== null
      ? resolution.phaseIndex : this.phaseIndexFor(cursor, manoeuvre);
    const skills = this.network.skills(activeManoeuvre, phase);
    const intuition = this.network.intuitionGate(activeManoeuvre,
      intuitionBase, skills.elementWeights, skills.expectedAnomaly,
      resolution.parameters);
    const rawUrgency = intuition.urgency;
    // IntuitionTensor emergency stays latched until level flight has
    // been restored for the full 10 simulated seconds.
    const urgency = this.emergencyLatch.update(rawUrgency, frame);
    this.lastUrgency = urgency;
    const controlUrgency = RECOVERY_PHASE_NAMES.has(cursor.current.name)
      ? rawUrgency : urgency;
    const elementWeights = new Float64Array(skills.elementWeights.length);
    for (let index = 0; index < elementWeights.length; index++) {
      elementWeights[index] = (skills.elementWeights[index] ?? 0.0)
        * (1.0 - controlUrgency)
        + (skills.emergencyWeights[index] ?? 0.0) * controlUrgency;
    }
    const normalized = this.network.executive(
      activeManoeuvre, features, elementWeights, intuition.parameters);
    const raw = new Float64Array(normalized.length);
    for (let channel = 0; channel < normalized.length; channel++) {
      const [low, high] = this.map.outputs[channel]?.limit
        ?? SURFACE_LIMITS[channel];
      const target = Math.max(-1.0, Math.min(1.0,
        normalized[channel] ?? 0.0));
      raw[channel] = low + (target + 1.0) / 2.0 * (high - low);
    }
    applyGentleControlLimits(raw, readings, cursor);
    const force = gentleServoForce(raw, this.servo, dt);
    const actions = new Int32Array(4).fill(ACTION_HOLD);
    for (let channel = 0; channel < raw.length; channel++) {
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

  /** In-flight Pair practice: same feature builder, interoceptive weights,
   *  element bank, manoeuvre parameters, and executive target scaling as
   *  offline training. */
  learnFromInstructor(tick: number, aircraft: Parameters<typeof observeAircraft>[0],
                      world: Parameters<typeof observeAircraft>[1],
                      cursor: Parameters<PatternBrain["predict"]>[3],
                      rawTargets: ArrayLike<number>, dt: number): void {
    if (!this.learningEnabled) {
      return;
    }
    let features = this.lastFeatures;
    const needsFrame = this.lastTick !== tick || features === null
      || this.lastManoeuvre === null || this.lastPlanTick !== tick;
    let frame: Parameters<typeof this.builder.encode>[0] | null = null;
    if (needsFrame) {
      frame = observeAircraft(aircraft, world,
        episodeId("unified-learn"), frameId(`unified-learn-${tick}`),
        tick, dt, { syntheticAerodynamicChannels: true });
      if (this.lastTick !== tick || features === null) {
        const readings = cursor.readings(aircraft.body);
        const manoeuvre = this.observeManoeuvre(frame, tick);
        const pattern = this.patternFor(cursor, readings, manoeuvre);
        features = this.builder.encode(frame, pattern);
      }
    }
    if (features === null) {
      return;
    }
    const manoeuvre = this.lastManoeuvre !== null
      && this.lastPlanTick === tick && frame === null
      ? this.lastManoeuvre
      : this.observeManoeuvre(frame!, tick);
    const selected = manoeuvre.selected;
    const manoeuvreName = this.lessonName
      ?? this.network.manoeuvreNames[selected] ?? "level_cruise";
    const target = unifiedExecutiveTarget(rawTargets, manoeuvreName, this.map);
    this.network.learnExecutive(selected,
      cursor.current.elementId, features, target, 0.02,
      manoeuvre.parameterVector);
  }
}

/** Build a whole-model brain from an already-wrapped network (the
 *  network's snapshot banks are shared/mutated in place by learning). */
export function makeUnifiedBrainFromNetwork(
  network: UnifiedTensorNetwork,
  lessonName: string,
  learningEnabled: boolean = true,
): UnifiedManoeuvreBrain | null {
  const manoeuvreIndex = network.manoeuvreIndex(lessonName);
  let plan: PlanExecutor;
  try {
    plan = planForManoeuvre(lessonName, DEFAULT_PROFILE,
      network.manoeuvreNames);
  } catch {
    try {
      plan = planForManoeuvre("level_cruise", DEFAULT_PROFILE,
        network.manoeuvreNames);
    } catch {
      return null;
    }
  }
  return new UnifiedManoeuvreBrain(network,
    manoeuvreIndex >= 0 ? manoeuvreIndex : plan.currentManoeuvreIndex,
    DEFAULT_PROFILE, DEFAULT_TENSOR_MAP, plan, lessonName, learningEnabled);
}

/** Build a whole-model brain directly over a snapshot (the snapshot is
 *  wrapped, not cloned; clone first when isolation is required). */
export function makeUnifiedBrainFromSnapshot(
  snapshot: UnifiedNetworkSnapshot,
  lessonName: string,
  learningEnabled: boolean = true,
): UnifiedManoeuvreBrain | null {
  let network: UnifiedTensorNetwork;
  try {
    network = UnifiedTensorNetwork.fromSnapshot(snapshot);
  } catch {
    return null;
  }
  return makeUnifiedBrainFromNetwork(network, lessonName, learningEnabled);
}

export function makeUnifiedLessonPatternBrain(lessonName: string,
  cloneSnapshot: boolean = false): PatternBrain | null {
  const loaded = getUnifiedNetwork();
  if (loaded === null) {
    return null;
  }
  const snapshot = cloneSnapshot ? cloneUnifiedSnapshot(loaded) : loaded;
  return makeUnifiedBrainFromSnapshot(snapshot, lessonName);
}
