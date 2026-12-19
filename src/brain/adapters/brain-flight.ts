/**
 * BrainFlight (M7): the closed-loop simulator-only episode runner. It
 * composes the deterministic plant with the perception tensors, Mission
 * and Intuition proposals, the deterministic ActionArbiter and the
 * non-learning ServoTensor. Every output terminates at the simulator
 * plant; there is no hardware path.
 *
 * Learning is OFF here (M7). Later milestones add shadow/experiment
 * learning modes without changing the control path's determinism.
 */
import {
  type EpisodeId, type FrameId, type AxisId, frameId, axisId,
} from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile, DEFAULT_PROFILE }
  from "../config/profile.js";
import { SimulatorPlant, TRIM_COMMAND } from "./simulator-adapter.js";
import { EpisodeRecorder } from "./recorder.js";
import { SensorFrame } from "./sensor-frame.js";
import { LocationTensor } from "../tensors/location.js";
import { FlightTensor } from "../tensors/flight.js";
import { EnergyTensor } from "../tensors/energy.js";
import { ControlsTensor } from "../tensors/controls.js";
import { ManeuverTensor } from "../tensors/maneuver.js";
import { MissionTensor, type MissionRequest, type MissionProposal }
  from "../tensors/mission.js";
import { IntuitionTensor, type IntuitionProposal }
  from "../tensors/intuition.js";
import {
  ActionArbiter, type AcceptedReference, type SafetyState,
} from "../arbitration/action-arbiter.js";
import { ServoTensor, type ServoRequest } from "../tensors/servo.js";
import { ActuatorFeedbackTensor } from "../tensors/actuator-feedback.js";
import { ErrorTensor } from "../tensors/error.js";
import { OutcomeEvaluator, type OutcomeEvent }
  from "../evaluation/outcome-evaluator.js";
import {
  RewardModulatedHebbian, type HebbianMode,
} from "../learning/reward-modulated-hebbian.js";
import { SURFACE_LIMITS } from "../../physics/surfaces.js";
import {
  type TensorFrame, type TensorSpec, TensorFrame as FrameClass,
} from "../core/tensor.js";
import { AxisActivation } from "../core/axis.js";
import { AntiHebbianCompetition } from "../learning/anti-hebbian.js";
import { ActiveFeatureSet, type FeatureCandidate }
  from "../mapping/active-feature-set.js";
import { LearnedServoMap } from "../learning/servo-map.js";
import { type PretrainedBrain } from "../learning/pretrained-brain.js";
import { type Vec3 } from "../../core/vec.js";
import {
  SensorFaultInjector, ActuatorFaultInjector,
  type SensorFaultConfig, type ActuatorFaultConfig,
} from "./fault-injection.js";

export type LearningMode = "off" | "shadow" | "sim_experiment";

export interface BrainAblations {
  readonly intuition?: boolean;   // A1: Intuition disabled
  readonly energy?: boolean;      // A2: Energy replaced by Flight-only features
  readonly controls?: boolean;    // A3: Controls force feedback removed
  readonly maneuver?: boolean;    // A4: Maneuver temporal context removed
}

export interface BrainFlightOptions {
  readonly episodeId: EpisodeId;
  readonly seed: number;
  readonly ticks: number;
  readonly request?: MissionRequest;
  readonly profile?: AircraftProfile;
  readonly perturb?: boolean;
  readonly syntheticAerodynamicChannels?: boolean;
  readonly learningMode?: LearningMode;
  readonly record?: boolean;
  readonly ablations?: BrainAblations;
  readonly antiHebbian?: boolean;
  readonly contextAssociations?: boolean;
  readonly startPosition?: Vec3;
  readonly startVelocity?: Vec3;
  readonly sensorFaults?: SensorFaultConfig;
  readonly actuatorFaults?: ActuatorFaultConfig;
  readonly maxActiveFeatures?: number;
  /** Frozen Stage A pretrained classifiers for perception initialisation. */
  readonly pretrained?: PretrainedBrain;
}

export interface FlightMetrics {
  readonly ticks: number;
  readonly decisions: number;
  readonly meanAbsVerticalSpeed: number;
  readonly meanAbsBank: number;
  readonly meanAbsPitch: number;
  readonly meanControlEffort: number;
  readonly maxSurfaceExcursion: number;
  readonly outcome: string;
}

export interface BrainFlightResult {
  readonly episodeId: EpisodeId;
  readonly recorder: EpisodeRecorder;
  readonly decisions: readonly AcceptedReference[];
  readonly servos: readonly ServoRequest[];
  readonly missionProposals: readonly MissionProposal[];
  readonly intuitionProposals: readonly IntuitionProposal[];
  readonly outcomes: readonly OutcomeEvent[];
  readonly learningMode: LearningMode;
  readonly hebbian: RewardModulatedHebbian | null;
  readonly metrics: FlightMetrics;
}

export function defaultMissionRequest(): MissionRequest {
  return {
    requestId: "baseline-navigate",
    intent: "navigate",
    target: { waypointId: "wp-home", coordinateFrame: "world" },
    targetAltitude: { value: 1500, unit: "m", datum: "msl" },
    targetTrack: { value: 0, unit: "rad", reference: "true" },
    targetSpeed: { value: 40, unit: "m/s", speedType: "ias" },
    routeConstraints: [],
    allowedModes: ["navigate"],
    priority: "normal",
    validFrom: 0,
    expiresAt: 1_000_000,
    issuer: "operator",
    operatorApproval: "approved",
  };
}

export class BrainFlight {
  readonly plant: SimulatorPlant;
  readonly profile: AircraftProfile;
  readonly recorder = new EpisodeRecorder();
  readonly decisions: AcceptedReference[] = [];
  readonly servos: ServoRequest[] = [];
  readonly missionProposals: MissionProposal[] = [];
  readonly intuitionProposals: IntuitionProposal[] = [];
  private readonly location: LocationTensor;
  private readonly flight: FlightTensor;
  private readonly energy: EnergyTensor;
  private readonly controls: ControlsTensor;
  private readonly maneuver: ManeuverTensor;
  private readonly mission: MissionTensor;
  private readonly intuition: IntuitionTensor;
  private readonly arbiter: ActionArbiter;
  private readonly servo: ServoTensor;
  private readonly actuatorFeedback: ActuatorFeedbackTensor;
  private readonly errorTensor: ErrorTensor;
  private readonly evaluator: OutcomeEvaluator;
  private readonly hebbian: RewardModulatedHebbian | null;
  private readonly learningMode: LearningMode;
  private readonly ablations: BrainAblations;
  private readonly antiHebbian: boolean;
  private readonly contextAssociations: boolean;
  private readonly recording: boolean;
  private readonly sensorFaults: SensorFaultInjector | null;
  private readonly actuatorFaults: ActuatorFaultInjector | null;
  private readonly activeFeatures: ActiveFeatureSet | null;
  private readonly servoMap: LearnedServoMap | null;
  private readonly pretrained: PretrainedBrain | undefined;
  readonly outcomes: OutcomeEvent[] = [];
  private readonly request: MissionRequest;
  private readonly decisionEvery = 10;
  private readonly totalTicks: number;
  private pendingOutcome: {
    readonly decisionId: string;
    readonly before: SensorFrame;
    readonly reference: AcceptedReference;
    readonly startTick: number;
    readonly previousActuators: Float64Array;
    readonly command: Float64Array;
    readonly coactivatedKeys: readonly string[];
  } | null = null;
  private command = Float64Array.from(TRIM_COMMAND);
  private tick: SimTick = 0;
  private outcome = "alive";
  private decisionCount = 0;
  private sumAbsVs = 0.0;
  private sumAbsBank = 0.0;
  private sumAbsPitch = 0.0;
  private sumEffort = 0.0;
  private maxExcursion = 0.0;

  constructor(options: BrainFlightOptions) {
    this.profile = options.profile ?? DEFAULT_PROFILE;
    this.request = options.request ?? defaultMissionRequest();
    this.totalTicks = options.ticks;
    this.plant = new SimulatorPlant({
      episodeId: options.episodeId,
      seed: options.seed,
      perturb: options.perturb,
      syntheticAerodynamicChannels:
        options.syntheticAerodynamicChannels,
      startPosition: options.startPosition,
      startVelocity: options.startVelocity,
    });
    this.location = new LocationTensor(this.profile);
    this.flight = new FlightTensor(this.profile);
    this.energy = new EnergyTensor(this.profile);
    this.controls = new ControlsTensor(this.profile);
    this.maneuver = new ManeuverTensor(this.profile);
    this.mission = new MissionTensor(this.profile);
    this.intuition = new IntuitionTensor(this.profile);
    this.arbiter = new ActionArbiter(this.profile);
    this.servo = new ServoTensor(this.profile);
    this.actuatorFeedback = new ActuatorFeedbackTensor(this.profile);
    this.errorTensor = new ErrorTensor(this.profile);
    this.evaluator = new OutcomeEvaluator(this.profile);
    this.learningMode = options.learningMode ?? "off";
    this.pretrained = options.pretrained;
    this.ablations = options.ablations ?? {};
    this.antiHebbian = options.antiHebbian === true;
    this.contextAssociations = options.contextAssociations === true;
    this.recording = options.record !== false;
    this.sensorFaults = options.sensorFaults !== undefined
      ? new SensorFaultInjector(options.sensorFaults) : null;
    this.actuatorFaults = options.actuatorFaults !== undefined
      ? new ActuatorFaultInjector(options.actuatorFaults) : null;
    this.hebbian = this.learningMode === "off" ? null
      : new RewardModulatedHebbian({
        learningRate: 0.1,
        eligibility: { shortTauS: 0.5, longTauS: 2.0 },
        bounds: { minWeight: -5.0, maxWeight: 5.0, initialWeight: 0.0 },
        dt: this.plant.dt,
        tauSelect: "long",
      }, this.learningMode as HebbianMode);
    this.activeFeatures = this.hebbian === null ? null
      : new ActiveFeatureSet({
        maxActive: options.maxActiveFeatures ?? 4,
        threshold: 0.2,
      });
    this.servoMap = this.hebbian === null ? null
      : new LearnedServoMap(this.hebbian.store,
        this.learningMode as HebbianMode,
        { gain: 0.25, maxAbsDelta: 0.2 });
    if (this.recording) {
      this.recorder.recordMeta({
        episodeId: options.episodeId, seed: options.seed,
        ticks: options.ticks, profile: this.profile.version,
        learningMode: this.learningMode,
      });
    }
  }

  get currentTick(): SimTick {
    return this.tick;
  }

  get finished(): boolean {
    return this.tick >= this.totalTicks || this.outcome !== "alive";
  }

  /** One fixed 50 Hz tick; returns false once the episode is over. */
  step(): boolean {
    if (this.finished) {
      return false;
    }
    if (this.tick % this.decisionEvery === 0) {
      this.decide();
    }
    const appliedCommand = this.actuatorFaults !== null
      ? this.actuatorFaults.apply(this.command) : this.command;
    const result = this.plant.step(appliedCommand);
    if (this.recording) {
      this.recorder.recordFrame(result.frame);
    }
    const body = this.plant.aircraft.body;
    this.sumAbsVs += Math.abs(body.velocity.z);
    this.sumAbsBank += Math.abs(body.bank);
    this.sumAbsPitch += Math.abs(body.deckPitch);
    let effort = 0.0;
    for (let channel = 0; channel < 4; channel++) {
      const position = result.measuredActuators[channel];
      effort += Math.abs(position);
      const [low, high] = SURFACE_LIMITS[channel];
      this.maxExcursion = Math.max(this.maxExcursion,
        Math.abs(position), Math.abs(position - low),
        Math.abs(position - high));
    }
    this.sumEffort += effort;
    this.tick += 1;
    if (this.checkCrash()) {
      this.finish();
      return false;
    }
    if (this.tick >= this.totalTicks) {
      this.finish();
      return false;
    }
    return true;
  }

  private decide(): void {
    const rawFrame = this.plant.observe();
    const frame = this.sensorFaults !== null
      ? this.sensorFaults.apply(rawFrame) : rawFrame;
    if (this.pendingOutcome !== null) {
      this.closeOutcome(frame);
    }
    const loc = this.location.observe(frame, frameId(`${this.tick}:loc`), {},
      this.pretrained);
    const flt = this.flight.observe(frame, frameId(`${this.tick}:flight`),
      this.pretrained);
    let en = this.energy.observe(frame, frameId(`${this.tick}:energy`),
      this.pretrained);
    let ctrl = this.controls.observe(frame,
      frameId(`${this.tick}:controls`));
    let man = this.maneuver.observe(frame,
      frameId(`${this.tick}:maneuver`));
    if (this.ablations.energy === true) {
      // A2: Energy removed / Flight-only features (AoA/sideslip/rates gone).
      const stripped = new SensorFrame(frame.episodeId, frame.frameId,
        frame.tick, frame.dt,
        new Map([...frame.readings].filter(([name]) =>
          !["aoa", "sideslip", "roll_rate", "yaw_rate", "load_factor"]
            .includes(name))),
        frame.truth);
      en = this.energy.observe(stripped, frameId(`${this.tick}:energy`),
        this.pretrained);
    }
    if (this.ablations.controls === true) {
      ctrl = this.blankFrame(this.controls.spec, frame.tick,
        frameId(`${this.tick}:controls`));
    }
    if (this.ablations.maneuver === true) {
      man = this.blankFrame(this.maneuver.spec, frame.tick,
        frameId(`${this.tick}:maneuver`));
    }
    const missionProposal = this.mission.propose(
      this.request, this.tick, loc, flt,
      { currentAltitudeM: frame.value("altitude") });
    const intuitionProposal = this.ablations.intuition === true
      ? this.nominalIntuition(this.tick)
      : this.intuition.propose({
        tick: this.tick,
        location: loc, flight: flt, energy: en, controls: ctrl,
        maneuver: man,
      }, frameId(`${this.tick}:intuition`));
    const safety = this.safetyFrom(flt, en);
    const reference = this.arbiter.decide({
      simTick: this.tick,
      mission: missionProposal,
      intuition: intuitionProposal,
      safety,
    });
    const stallKey = `EnergyTensor.StallMargin.${
      en.activation(axisId("StallMargin")).dominant}`;
    const pitchKey = `FlightTensor.PitchClass.${
      flt.activation(axisId("PitchClass")).dominant}`;
    const servo = this.servo.step({
      tick: this.tick,
      reference,
      flight: flt,
      energy: en,
      learned: this.servoMap !== null
        ? { map: this.servoMap, contextKeys: [stallKey, pitchKey] }
        : undefined,
    }, frameId(`${this.tick}:servo`),
      this.plant.dt * this.decisionEvery);
    this.command = servo.leverTargets;
    this.missionProposals.push(missionProposal);
    this.intuitionProposals.push(intuitionProposal);
    this.decisions.push(reference);
    this.servos.push(servo);
    if (this.recording) {
      this.recorder.recordDecision({
        decision: reference,
        servo: {
          pitchDemand: servo.pitchDemand,
          rollDemand: servo.rollDemand,
          yawDemand: servo.yawDemand,
          powerDemand: servo.powerDemand,
          leverTargets: [...servo.leverTargets],
          fallbackApplied: servo.fallbackApplied,
        },
      });
    }
    // Learning path (off / shadow / sim_experiment): co-activity creates
    // eligibility only; the outcome modulator arrives later.
    let coactivatedKeys: string[] = [];
    if (this.hebbian !== null) {
      const stall = en.activation(axisId("StallMargin"));
      const pitch = flt.activation(axisId("PitchClass"));
      const power = servo.frame.activation(axisId("PowerDemand"));
      const stallClass = stall.dominant;
      const pitchClass = pitch.dominant;
      const powerClass = power.dominant;
      const candidates: FeatureCandidate[] = [
        { key: `EnergyTensor.StallMargin.${stallClass}`
            + `->ServoTensor.PowerDemand.${powerClass}`,
          score: stall.value(stallClass) * power.value(powerClass) },
        { key: `FlightTensor.PitchClass.${pitchClass}`
            + `->ServoTensor.PowerDemand.${powerClass}`,
          score: pitch.value(pitchClass) * power.value(powerClass) },
      ];
      if (this.contextAssociations) {
        // H3: one selected cross-tensor context association family.
        const altitudeBand = loc.activation(axisId("AltitudeBand"));
        const roll = servo.frame.activation(axisId("RollDemand"));
        candidates.push({
          key: `LocationTensor.AltitudeBand.${altitudeBand.dominant}`
            + `->ServoTensor.RollDemand.${roll.dominant}`,
          score: altitudeBand.value(altitudeBand.dominant)
            * roll.value(roll.dominant),
        });
      }
      const selection = this.activeFeatures!.select(candidates);
      if (this.recording && selection.truncated > 0) {
        this.recorder.recordMeta({
          kind: "active-feature-truncation",
          truncated: selection.truncated,
          droppedKeys: selection.droppedKeys,
        });
      }
      for (const candidate of selection.active) {
        const [source, target] = candidate.key.split("->");
        coactivatedKeys.push(this.hebbian.coactivate(source, target,
          this.tick));
      }
    }
    this.pendingOutcome = {
      decisionId: reference.decisionId,
      before: frame,
      reference,
      startTick: this.tick,
      previousActuators: Float64Array.from(this.plant.measuredActuators),
      command: Float64Array.from(servo.leverTargets),
      coactivatedKeys,
    };
    this.decisionCount += 1;
  }

  private closeOutcome(frame: SensorFrame): void {
    const pending = this.pendingOutcome!;
    this.pendingOutcome = null;
    const errorFrame = this.errorTensor.observe({
      tick: this.tick, reference: pending.reference,
      before: pending.before, after: frame,
    }, frameId(`${this.tick}:error`));
    const feedbackFrame = this.actuatorFeedback.observe({
      tick: this.tick, dt: this.tick - pending.startTick,
      commanded: pending.command,
      measured: frame.readings.has("aileron_position")
        ? [frame.value("aileron_position"), frame.value("elevator_position"),
           frame.value("rudder_position"), frame.value("throttle_position")]
        : [],
      previousMeasured: pending.previousActuators,
    }, frameId(`${this.tick}:af`));
    const outcome = this.evaluator.evaluate({
      episodeId: this.plant.episode,
      decisionId: pending.reference.decisionId,
      windowStartTick: pending.startTick,
      windowEndTick: this.tick,
      before: pending.before,
      after: frame,
      reference: pending.reference,
      errorFrame,
      actuatorFeedbackFrame: feedbackFrame,
      safetyFlags: {
        actuatorFault: this.actuatorFaults?.isFault === true,
        actuatorSaturation: feedbackFrame.activation(
          axisId("Saturation")).dominant >= 1,
      },
      learningMode: this.learningMode,
      eligibilityWindowComplete: true,
    });
    this.outcomes.push(outcome);
    if (this.recording) {
      this.recorder.recordOutcome({
        decisionId: outcome.decisionId,
        outcomeId: outcome.outcomeId,
        outcomeVector: outcome.outcomeVector,
        plasticityModulator: outcome.plasticityModulator,
        gateReason: outcome.gateReason,
        modulatorReason: outcome.modulatorReason,
      });
    }
    if (this.hebbian !== null && outcome.plasticityGateResult) {
      const applied = this.hebbian.applyModulator(
        outcome.plasticityModulator, this.tick, pending.coactivatedKeys);
      if (this.recording && applied.length > 0) {
        this.recorder.recordMeta({
          kind: "weight-proposal",
          mode: this.learningMode,
          updates: applied,
        });
      }
      if (this.antiHebbian && this.learningMode === "sim_experiment"
          && pending.coactivatedKeys.length > 0) {
        // H2: declared competition group over the power-demand axis.
        const members = Array.from({ length: 7 }, (_, i) =>
          `ServoTensor.PowerDemand.${i}`);
        const competition = new AntiHebbianCompetition(
          [{ name: "power-demand", members }], 0.5, true);
        const activeKey = pending.coactivatedKeys[0].split("->")[1];
        competition.compete(activeKey, this.tick, this.hebbian.store);
      }
    }
  }

  /** A frame whose output axes are all explicit unknown (ablation). */
  private blankFrame(spec: TensorSpec, tick: number, id: FrameId):
    TensorFrame {
    const axes = new Map<AxisId, AxisActivation>();
    for (const axis of spec.outputAxes) {
      axes.set(axis.id, AxisActivation.unknown(axis, tick,
        `ablation:${spec.tensorId}`));
    }
    return FrameClass.create(spec, id, tick, axes);
  }

  private nominalIntuition(tick: number) {
    const frame = this.blankFrame(this.intuition.spec, tick,
      frameId(`${tick}:intuition-ablated`));
    return {
      proposalId: `${tick}:intuition-ablated`,
      simTick: tick,
      valid: true,
      hazardClass: "nominal" as const,
      severity: "none" as const,
      recoveryProfile: null,
      urgency: "monitor" as const,
      confidenceClass: 3,
      authorityRequest: "none" as const,
      reason: "intuition-ablated",
      frame,
    };
  }

  private safetyFrom(flight: TensorFrame, energy: TensorFrame): SafetyState {
    const flightConfidence = flight.activation(
      axisId("Confidence")).dominant;
    const energyConfidence = energy.activation(
      axisId("Confidence")).dominant;
    const actuators = this.plant.measuredActuators;
    let saturated = false;
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      if (actuators[channel] <= low + 1e-6
          || actuators[channel] >= high - 1e-6) {
        saturated = true;
      }
    }
    return {
      sensorsValid: flightConfidence > 0,
      sensorConfidenceClass: Math.min(flightConfidence, energyConfidence),
      sensorsDisagree: false,
      criticalInputStale: false,
      actuatorFault: this.actuatorFaults?.isFault === true,
      actuatorSaturated: saturated,
    };
  }

  private checkCrash(): boolean {
    const body = this.plant.aircraft.body;
    const ground = this.plant.world.terrainHeight(
      body.position.x, body.position.y);
    if (body.position.z <= ground + 1.0) {
      this.outcome = "crashed";
      return true;
    }
    if (!this.plant.world.isInsideBounds(body.position)) {
      this.outcome = "out_of_bounds";
      return true;
    }
    return false;
  }

  private finish(): void {
    if (this.recording) {
      this.recorder.recordOutcome({
        outcome: this.outcome, ticks: this.tick,
        decisions: this.decisionCount,
      });
    }
  }

  metrics(): FlightMetrics {
    const n = Math.max(1, this.tick);
    return {
      ticks: this.tick,
      decisions: this.decisionCount,
      meanAbsVerticalSpeed: this.sumAbsVs / n,
      meanAbsBank: this.sumAbsBank / n,
      meanAbsPitch: this.sumAbsPitch / n,
      meanControlEffort: this.sumEffort / n,
      maxSurfaceExcursion: this.maxExcursion,
      outcome: this.outcome,
    };
  }

  run(): BrainFlightResult {
    while (this.step()) { /* fly */ }
    return {
      episodeId: this.plant.episode,
      recorder: this.recorder,
      decisions: this.decisions,
      servos: this.servos,
      missionProposals: this.missionProposals,
      intuitionProposals: this.intuitionProposals,
      outcomes: this.outcomes,
      learningMode: this.learningMode,
      hebbian: this.hebbian,
      metrics: this.metrics(),
    };
  }
}
