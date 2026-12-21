/**
 * ASTRA MONITOR — the read-only UI bridge to the new brain stack
 * (`src/brain/**`). It observes any live `Aircraft` at the 5 Hz decision
 * cadence, runs perception → Mission/Intuition proposals → deterministic
 * ActionArbiter → Servo demands → ActuatorFeedback/Error evaluation, and
 * records shadow learning proposals. It NEVER writes to the aircraft or
 * changes control outputs; the simulator's own pilot/controller still
 * flies the machine.
 *
 * Used by the AI State table in both the flight school (learning) and
 * the drone-attack game (flight) so every tensor is visible live.
 */
import { type Aircraft } from "../physics/aircraft.js";
import { World } from "../core/world.js";
import { type AircraftProfile, DEFAULT_PROFILE }
  from "../brain/config/profile.js";
import { observeAircraft } from "../brain/adapters/simulator-adapter.js";
import { type SensorFrame } from "../brain/adapters/sensor-frame.js";
import { episodeId, frameId, axisId }
  from "../brain/core/ids.js";
import { type TensorFrame } from "../brain/core/tensor.js";
import { LocationTensor } from "../brain/tensors/location.js";
import { FlightTensor } from "../brain/tensors/flight.js";
import { EnergyTensor } from "../brain/tensors/energy.js";
import { ControlsTensor } from "../brain/tensors/controls.js";
import { ManeuverTensor } from "../brain/tensors/maneuver.js";
import { MissionTensor, type MissionRequest }
  from "../brain/tensors/mission.js";
import { IntuitionTensor } from "../brain/tensors/intuition.js";
import { ServoTensor } from "../brain/tensors/servo.js";
import { ActuatorFeedbackTensor }
  from "../brain/tensors/actuator-feedback.js";
import { ErrorTensor } from "../brain/tensors/error.js";
import { ActionArbiter, type AcceptedReference, type SafetyState }
  from "../brain/arbitration/action-arbiter.js";
import { OutcomeEvaluator } from "../brain/evaluation/outcome-evaluator.js";
import { RewardModulatedHebbian }
  from "../brain/learning/reward-modulated-hebbian.js";
import { LearnedServoMap } from "../brain/learning/servo-map.js";
import { ActiveFeatureSet, type FeatureCandidate }
  from "../brain/mapping/active-feature-set.js";
import { defaultMissionRequest }
  from "../brain/adapters/brain-flight.js";
import { type PretrainedBrain }
  from "../brain/learning/pretrained-brain.js";
import { SURFACE_LIMITS } from "../physics/surfaces.js";

export interface AstraAxisLine {
  readonly axis: string;
  readonly label: string;
  readonly value: number;
  readonly confidence: number;
  readonly unknown: boolean;
}

export interface AstraTensorView {
  readonly id: string;
  readonly shape: string;
  readonly lines: readonly string[];
  readonly axes: readonly AstraAxisLine[];
}

export interface AstraDecisionView {
  readonly source: string;
  readonly mode: string;
  readonly reason: string;
  readonly agreement: string;
  readonly constraints: readonly string[];
  readonly rejected: readonly string[];
  readonly recoveryProfile: string | null;
}

export interface AstraLearningView {
  readonly mode: string;
  readonly weights: number;
  readonly proposed: number;
  readonly updates: number;
  readonly lastModulator: number | null;
  readonly gateReason: string | null;
}

export interface AstraSnapshot {
  readonly decisionCount: number;
  readonly simTick: number;
  readonly decision: AstraDecisionView;
  readonly tensors: readonly AstraTensorView[];
  /** Per-tensor activity EMA (0..1): how confidently each tensor is
   *  classifying right now — this is what the boot dialog's cubes fill
   *  with while the classroom trains. */
  readonly activity: Readonly<Record<string, number>>;
  readonly learning: AstraLearningView;
  /** Frozen Stage A pretrained classifiers active in this monitor. */
  readonly pretrainedTasks: readonly string[];
  readonly mission: {
    readonly valid: boolean;
    readonly rejectionReason?: string;
  };
  readonly intuition: {
    readonly hazardClass: string;
    readonly severity: string;
    readonly recoveryProfile: string | null;
    readonly valid: boolean;
    readonly authorityRequest: string;
  };
}

function tensorView(frame: TensorFrame): AstraTensorView {
  const lines: string[] = [];
  const axes: AstraAxisLine[] = [];
  for (const axisSpec of frame.spec.outputAxes) {
    const activation = frame.activation(axisSpec.id);
    if (axisSpec.id === axisId("Confidence")) {
      axes.push({
        axis: "Confidence",
        label: activation.isUnknown() ? "unavailable"
          : axisSpec.label(activation.dominant),
        value: activation.confidence,
        confidence: activation.confidence,
        unknown: activation.isUnknown(),
      });
      continue;
    }
    if (activation.isUnknown()) {
      lines.push(`${axisSpec.id}: unknown`);
      axes.push({ axis: axisSpec.id, label: "unknown", value: 0,
        confidence: 0, unknown: true });
      continue;
    }
    if (axisSpec.kind === "MultiLabel") {
      const active = axisSpec.labels
        .map((label, index) => ({ label, value: activation.value(index) }))
        .filter((entry) => entry.value > 0.05)
        .sort((a, b) => b.value - a.value);
      const text = active.length === 0 ? "none"
        : active.map((entry) =>
          `${entry.label} ${Math.round(entry.value * 100)}%`).join(", ");
      lines.push(`${axisSpec.id}: ${text}`);
      axes.push({
        axis: axisSpec.id,
        label: active[0]?.label ?? "none",
        value: active[0]?.value ?? 0,
        confidence: activation.confidence,
        unknown: false,
      });
      continue;
    }
    const dominant = activation.dominant;
    const label = dominant >= 0 ? axisSpec.label(dominant) : "none";
    const value = dominant >= 0 ? activation.value(dominant) : 0;
    lines.push(`${axisSpec.id}: ${label}`
      + `${value > 0 ? ` ${Math.round(value * 100)}%` : ""}`);
    axes.push({ axis: axisSpec.id, label, value,
      confidence: activation.confidence, unknown: false });
  }
  return { id: frame.spec.tensorId, shape: frame.spec.shapeNotation,
    lines, axes };
}

export class AstraMonitor {
  private readonly world = new World({ halfExtent: 800.0 });
  private readonly location: LocationTensor;
  private readonly flight: FlightTensor;
  private readonly energy: EnergyTensor;
  private readonly controls: ControlsTensor;
  private readonly maneuver: ManeuverTensor;
  private readonly missionTensor: MissionTensor;
  private readonly intuitionTensor: IntuitionTensor;
  private readonly arbiter: ActionArbiter;
  private readonly servo: ServoTensor;
  private readonly actuatorFeedback: ActuatorFeedbackTensor;
  private readonly errorTensor: ErrorTensor;
  private readonly evaluator: OutcomeEvaluator;
  private readonly hebbian: RewardModulatedHebbian;
  private readonly activeFeatures: ActiveFeatureSet;
  private readonly servoMap: LearnedServoMap;
  private readonly request: MissionRequest;
  private readonly pretrained: PretrainedBrain | null;
  private readonly episode = episodeId("ui-astra-monitor");
  private snapshot: AstraSnapshot | null = null;
  private lastDecisionTick = -1;
  private decisionCount = 0;
  private previousFrame: SensorFrame | null = null;
  private previousReference: AcceptedReference | null = null;
  private previousActuators: Float64Array | null = null;
  private pendingKeys: string[] = [];
  private lastModulator: number | null = null;
  private lastGateReason: string | null = null;
  /** Per-tensor activity EMA — the boot dialog's cube fill. */
  private readonly activityEma = new Map<string, number>();

  constructor(profile: AircraftProfile = DEFAULT_PROFILE,
              request?: MissionRequest,
              pretrained?: PretrainedBrain | null) {
    this.request = request ?? defaultMissionRequest();
    this.pretrained = pretrained ?? null;
    this.location = new LocationTensor(profile);
    this.flight = new FlightTensor(profile);
    this.energy = new EnergyTensor(profile);
    this.controls = new ControlsTensor(profile);
    this.maneuver = new ManeuverTensor(profile);
    this.missionTensor = new MissionTensor(profile);
    this.intuitionTensor = new IntuitionTensor(profile);
    this.arbiter = new ActionArbiter(profile);
    this.servo = new ServoTensor(profile);
    this.actuatorFeedback = new ActuatorFeedbackTensor(profile);
    this.errorTensor = new ErrorTensor(profile);
    this.evaluator = new OutcomeEvaluator(profile);
    // Shadow learning only: computes eligibility and proposed updates for
    // display; never mutates control outputs or the aircraft.
    this.hebbian = new RewardModulatedHebbian({
      learningRate: 0.1,
      eligibility: { shortTauS: 0.5, longTauS: 2.0 },
      bounds: { minWeight: -5.0, maxWeight: 5.0, initialWeight: 0.0 },
      dt: 0.005,
      tauSelect: "long",
    }, "shadow");
    this.activeFeatures = new ActiveFeatureSet({ maxActive: 4,
      threshold: 0.2 });
    this.servoMap = new LearnedServoMap(this.hebbian.store, "shadow",
      { gain: 0.25, maxAbsDelta: 0.2 });
  }

  /** Latest snapshot (null before the first decision window). */
  latest(): AstraSnapshot | null {
    return this.snapshot;
  }

  /**
   * Observe the aircraft at `tick`. Runs the full read-only pipeline on
   * decision boundaries (every 10 ticks, or the first observation).
   */
  update(aircraft: Aircraft, tick: number): AstraSnapshot | null {
    if (tick === this.lastDecisionTick) {
      return this.snapshot;
    }
    const firstObservation = this.snapshot === null;
    if (!firstObservation && tick - this.lastDecisionTick < 40) {
      return this.snapshot;
    }
    if (tick < this.lastDecisionTick) {
      return this.snapshot;
    }
    this.lastDecisionTick = tick;
    this.decisionCount += 1;

    // Display monitor enables the clearly-labelled synthetic AoA /
    // sideslip / load channels so Energy and Maneuver tensors populate;
    // force-sensor channels remain absent (ControlsTensor shows unknown).
    const frame = observeAircraft(aircraft, this.world, this.episode,
      frameId(`ui-frame-${tick}`), tick, 0.005,
      { syntheticAerodynamicChannels: true });
    const pretrained = this.pretrained ?? undefined;
    const loc = this.location.observe(frame, frameId(`ui-${tick}:loc`), {},
      pretrained);
    const flt = this.flight.observe(frame, frameId(`ui-${tick}:flight`),
      pretrained);
    const en = this.energy.observe(frame, frameId(`ui-${tick}:energy`),
      pretrained);
    const ctrl = this.controls.observe(frame,
      frameId(`ui-${tick}:controls`));
    const man = this.maneuver.observe(frame, frameId(`ui-${tick}:maneuver`));
    const mission = this.missionTensor.propose(this.request, tick, loc, flt,
      { currentAltitudeM: frame.value("altitude") });
    const intuition = this.intuitionTensor.propose({
      tick, location: loc, flight: flt, energy: en, controls: ctrl,
      maneuver: man,
    }, frameId(`ui-${tick}:intuition`));

    const flightConfidence = flt.activation(axisId("Confidence")).dominant;
    const energyConfidence = en.activation(axisId("Confidence")).dominant;
    const actuators = aircraft.surfacePositions;
    let saturated = false;
    for (let channel = 0; channel < 4; channel++) {
      const [low, high] = SURFACE_LIMITS[channel];
      if (actuators[channel] <= low + 1e-6
          || actuators[channel] >= high - 1e-6) {
        saturated = true;
      }
    }
    const safety: SafetyState = {
      sensorsValid: flightConfidence > 0,
      sensorConfidenceClass: Math.min(flightConfidence, energyConfidence),
      sensorsDisagree: false,
      criticalInputStale: false,
      actuatorFault: false,
      actuatorSaturated: saturated,
    };
    const reference = this.arbiter.decide({
      simTick: tick, mission, intuition, safety,
    });
    const stallKey = `EnergyTensor.StallMargin.${
      en.activation(axisId("StallMargin")).dominant}`;
    const pitchKey = `FlightTensor.PitchClass.${
      flt.activation(axisId("PitchClass")).dominant}`;
    const servo = this.servo.step({
      tick, reference, flight: flt, energy: en,
      learned: { map: this.servoMap, contextKeys: [stallKey, pitchKey] },
    }, frameId(`ui-${tick}:servo`), 0.2);
    const feedback = this.actuatorFeedback.observe({
      tick, dt: 0.2,
      commanded: aircraft.handCommands,
      measured: [
        actuators[0], actuators[1], actuators[2], actuators[3],
      ],
      previousMeasured: this.previousActuators ?? undefined,
    }, frameId(`ui-${tick}:af`));

    let errorFrame: TensorFrame;
    if (this.previousFrame !== null && this.previousReference !== null) {
      errorFrame = this.errorTensor.observe({
        tick, reference: this.previousReference,
        before: this.previousFrame, after: frame,
      }, frameId(`ui-${tick}:error`));
      const outcome = this.evaluator.evaluate({
        episodeId: this.episode,
        decisionId: this.previousReference.decisionId,
        windowStartTick: Math.max(0, tick - 40),
        windowEndTick: tick,
        before: this.previousFrame,
        after: frame,
        reference: this.previousReference,
        errorFrame,
        actuatorFeedbackFrame: feedback,
        learningMode: "shadow",
        eligibilityWindowComplete: true,
      });
      this.lastModulator = outcome.plasticityModulator;
      this.lastGateReason = outcome.gateReason;
      if (outcome.plasticityGateResult) {
        this.hebbian.applyModulator(outcome.plasticityModulator, tick,
          this.pendingKeys);
      }
    } else {
      errorFrame = this.errorTensor.observe({
        tick, reference,
        before: frame, after: frame,
      }, frameId(`ui-${tick}:error`));
    }

    const candidates: FeatureCandidate[] = [
      { key: `${stallKey}->ServoTensor.PowerDemand.${
        servo.frame.activation(axisId("PowerDemand")).dominant}`,
        score: en.activation(axisId("StallMargin")).value(
          en.activation(axisId("StallMargin")).dominant)
          * servo.frame.activation(axisId("PowerDemand")).value(
            servo.frame.activation(axisId("PowerDemand")).dominant) },
      { key: `${pitchKey}->ServoTensor.PowerDemand.${
        servo.frame.activation(axisId("PowerDemand")).dominant}`,
        score: flt.activation(axisId("PitchClass")).value(
          flt.activation(axisId("PitchClass")).dominant)
          * servo.frame.activation(axisId("PowerDemand")).value(
            servo.frame.activation(axisId("PowerDemand")).dominant) },
    ];
    const selection = this.activeFeatures.select(candidates);
    this.pendingKeys = selection.active.map((candidate) => {
      const [source, target] = candidate.key.split("->");
      return this.hebbian.coactivate(source, target, tick);
    });

    const frames: TensorFrame[] = [
      mission.frame, intuition.frame, loc, flt, en, ctrl, man, servo.frame,
      feedback, errorFrame,
    ];
    const tensors = frames.map(tensorView);
    const activity: Record<string, number> = {};
    for (const tensor of tensors) {
      const instant = tensor.axes
        .filter((axis) => axis.axis !== "Confidence")
        .map((axis) => axis.unknown ? 0.0 : axis.confidence);
      const mean = instant.length === 0 ? 0.0
        : instant.reduce((sum, value) => sum + value, 0) / instant.length;
      const previous = this.activityEma.get(tensor.id) ?? 0.0;
      const next = previous + 0.05 * (mean - previous);
      this.activityEma.set(tensor.id, next);
      activity[tensor.id] = next;
    }
    this.snapshot = {
      decisionCount: this.decisionCount,
      simTick: tick,
      decision: {
        source: reference.source,
        mode: reference.mode,
        reason: reference.reason,
        agreement: reference.agreement,
        constraints: reference.constraintsApplied,
        rejected: reference.rejected,
        recoveryProfile: reference.recoveryProfile,
      },
      tensors,
      activity,
      pretrainedTasks: this.pretrained?.tasks() ?? [],
      learning: {
        mode: this.hebbian.mode,
        weights: this.hebbian.store.keys().length,
        proposed: this.hebbian.proposed.length,
        updates: this.hebbian.updates.length,
        lastModulator: this.lastModulator,
        gateReason: this.lastGateReason,
      },
      mission: {
        valid: mission.valid,
        rejectionReason: mission.rejectionReason,
      },
      intuition: {
        hazardClass: intuition.hazardClass,
        severity: intuition.severity,
        recoveryProfile: intuition.recoveryProfile,
        valid: intuition.valid,
        authorityRequest: intuition.authorityRequest,
      },
    };
    this.previousFrame = frame;
    this.previousReference = reference;
    this.previousActuators = Float64Array.from(actuators);
    return this.snapshot;
  }
}


