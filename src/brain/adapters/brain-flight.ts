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
import { type EpisodeId, type FrameId, frameId, axisId } from "../core/ids.js";
import { type SimTick } from "../core/sim-time.js";
import { type AircraftProfile, DEFAULT_PROFILE }
  from "../config/profile.js";
import { SimulatorPlant, TRIM_COMMAND } from "./simulator-adapter.js";
import { EpisodeRecorder } from "./recorder.js";
import { type SensorFrame } from "./sensor-frame.js";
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
import { SURFACE_LIMITS } from "../../physics/surfaces.js";
import { type TensorFrame } from "../core/tensor.js";

export type LearningMode = "off" | "shadow" | "sim_experiment";

export interface BrainFlightOptions {
  readonly episodeId: EpisodeId;
  readonly seed: number;
  readonly ticks: number;
  readonly request?: MissionRequest;
  readonly profile?: AircraftProfile;
  readonly perturb?: boolean;
  readonly syntheticAerodynamicChannels?: boolean;
  readonly learningMode?: LearningMode;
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
  private readonly request: MissionRequest;
  private readonly decisionEvery = 10;
  private readonly totalTicks: number;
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
    this.recorder.recordMeta({
      episodeId: options.episodeId, seed: options.seed,
      ticks: options.ticks, profile: this.profile.version,
      learningMode: options.learningMode ?? "off",
    });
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
    const result = this.plant.step(this.command);
    this.recorder.recordFrame(result.frame);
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
    const frame = this.plant.observe();
    const loc = this.location.observe(frame, frameId(`${this.tick}:loc`));
    const flt = this.flight.observe(frame, frameId(`${this.tick}:flight`));
    const en = this.energy.observe(frame, frameId(`${this.tick}:energy`));
    const ctrl = this.controls.observe(frame,
      frameId(`${this.tick}:controls`));
    const man = this.maneuver.observe(frame,
      frameId(`${this.tick}:maneuver`));
    const missionProposal = this.mission.propose(
      this.request, this.tick, loc, flt,
      { currentAltitudeM: frame.value("altitude") });
    const intuitionProposal = this.intuition.propose({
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
    const servo = this.servo.step({
      tick: this.tick,
      reference,
      flight: flt,
      energy: en,
    }, frameId(`${this.tick}:servo`),
      this.plant.dt * this.decisionEvery);
    this.command = servo.leverTargets;
    this.missionProposals.push(missionProposal);
    this.intuitionProposals.push(intuitionProposal);
    this.decisions.push(reference);
    this.servos.push(servo);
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
    this.decisionCount += 1;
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
      actuatorFault: false,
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
    this.recorder.recordOutcome({
      outcome: this.outcome, ticks: this.tick,
      decisions: this.decisionCount,
    });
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
      metrics: this.metrics(),
    };
  }
}
