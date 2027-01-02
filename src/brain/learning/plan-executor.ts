/**
 * Deterministic mission plan executor.
 *
 * A mission is a sequence of legs, each naming a manoeuvre/skill and its
 * parameters. The executor does not read raw instruments: it consumes the
 * live NavigationTensor (navigation.head and navigation.alt fuzzy class
 * channels), decides when the current leg is complete, and emits the
 * ManoeuvreTensor (one-hot manoeuvre selection plus fuzzy parameter
 * classes) that conditions Skills, Intuition, and Executive.
 */
import { type AircraftProfile } from "../config/profile.js";
import { type FuzzyTensorEncoding } from "../tensors/fuzzy.js";
import {
  ManoeuvreParameterSpace, ManoeuvreTensor,
  defaultManoeuvreParameters, type ManoeuvreParameterValues,
  type ManoeuvreTensorEncoding,
} from "../tensors/manoeuvre.js";
import { MAX_PLAN_EXECUTOR_STEPS } from "../../core/loop-limits.js";
import { wrapPi } from "../../learning/school.js";

export interface NavigationObservation {
  /** Circular-mean heading decoded from the NavigationTensor HEAD classes. */
  readonly headingRad: number | null;
  /** Interpolated altitude in feet decoded from the NavigationTensor ALT classes. */
  readonly altitudeFt: number | null;
  readonly headingConfidence: number;
  readonly altitudeConfidence: number;
}

export function decodeNavigation(
  profile: AircraftProfile,
  navigation: FuzzyTensorEncoding,
): NavigationObservation {
  const head = navigation.channels["navigation.head"];
  let sinSum = 0.0;
  let cosSum = 0.0;
  let headSum = 0.0;
  if (head !== undefined && profile.fuzzyHeadingSectors > 0) {
    const width = Math.PI * 2.0 / profile.fuzzyHeadingSectors;
    for (let index = 0; index < head.length; index++) {
      const activation = Math.max(0.0, head[index] ?? 0.0);
      if (activation <= 0.0) continue;
      headSum += activation;
      sinSum += activation * Math.sin(index * width);
      cosSum += activation * Math.cos(index * width);
    }
  }
  const headingRad = headSum > 0.0
    ? Math.atan2(sinSum, cosSum) : null;
  const alt = navigation.channels["navigation.alt"];
  let altSum = 0.0;
  let altValue = 0.0;
  if (alt !== undefined) {
    for (let index = 0; index < alt.length; index++) {
      const activation = Math.max(0.0, alt[index] ?? 0.0);
      if (activation <= 0.0) continue;
      altSum += activation;
      altValue += activation
        * (profile.fuzzyAltitudeCentresFt[index] ?? 0.0);
    }
  }
  return {
    headingRad,
    altitudeFt: altSum > 0.0 ? altValue / altSum : null,
    headingConfidence: Math.min(1.0, headSum),
    altitudeConfidence: Math.min(1.0, altSum),
  };
}

export type PlanTrigger =
  | { readonly kind: "none" }
  | { readonly kind: "ticks"; readonly ticks: number }
  | {
    readonly kind: "heading";
    readonly headingRad: number;
    readonly toleranceRad?: number;
  }
  | {
    readonly kind: "altitude";
    readonly altitudeFt: number;
    readonly toleranceFt?: number;
  }
  | {
    readonly kind: "waypoint";
    readonly headingRad?: number;
    readonly altitudeFt?: number;
    readonly headingToleranceRad?: number;
    readonly altitudeToleranceFt?: number;
  };

export interface PlanLeg {
  readonly label: string;
  readonly manoeuvre: string;
  readonly parameters?: ManoeuvreParameterValues;
  readonly trigger?: PlanTrigger;
  /** Minimum ticks on this leg before its trigger may advance the plan. */
  readonly minTicks?: number;
  /** Consecutive ticks the trigger must remain true before advancing. */
  readonly holdTicks?: number;
  /** Phase offset in the lesson cursor for this leg's Skills lookup. */
  readonly phaseStart?: number;
}

function triggerMet(trigger: PlanTrigger, nav: NavigationObservation): boolean {
  switch (trigger.kind) {
    case "none":
      return false;
    case "ticks":
      return false;
    case "heading": {
      if (nav.headingRad === null) return false;
      const tolerance = trigger.toleranceRad ?? 0.18;
      return Math.abs(wrapPi(nav.headingRad - trigger.headingRad)) <= tolerance;
    }
    case "altitude": {
      if (nav.altitudeFt === null) return false;
      const tolerance = trigger.toleranceFt ?? 150;
      return Math.abs(nav.altitudeFt - trigger.altitudeFt) <= tolerance;
    }
    case "waypoint": {
      if (trigger.headingRad !== undefined) {
        if (nav.headingRad === null) return false;
        const tolerance = trigger.headingToleranceRad ?? 0.18;
        if (Math.abs(wrapPi(nav.headingRad - trigger.headingRad)) > tolerance) {
          return false;
        }
      }
      if (trigger.altitudeFt !== undefined) {
        if (nav.altitudeFt === null) return false;
        const tolerance = trigger.altitudeToleranceFt ?? 200;
        if (Math.abs(nav.altitudeFt - trigger.altitudeFt) > tolerance) {
          return false;
        }
      }
      return true;
    }
  }
}

export interface PlanExecutorOptions {
  /** Alternative plan the IntuitionTensor can trigger on unexpected
   *  events (urgency >= intuitionThreshold). */
  readonly emergencyLegs?: readonly PlanLeg[];
  readonly intuitionThreshold?: number;
}

export class PlanExecutor {
  readonly manoeuvreTensor: ManoeuvreTensor;
  readonly parameterSpace: ManoeuvreParameterSpace;
  legs: readonly PlanLeg[];
  private readonly nominalLegs: readonly PlanLeg[];
  private readonly emergencyLegs: readonly PlanLeg[] | null;
  private readonly intuitionThreshold: number;
  private emergencyActive = false;
  private index = 0;
  private enteredTick: number | null = null;
  private holdCount = 0;
  private lastEncoding: ManoeuvreTensorEncoding | null = null;

  constructor(readonly profile: AircraftProfile,
              readonly manoeuvreNames: readonly string[],
              legs: readonly PlanLeg[],
              options: PlanExecutorOptions = {}) {
    this.manoeuvreTensor = new ManoeuvreTensor(profile, manoeuvreNames);
    this.parameterSpace = this.manoeuvreTensor.parameterSpace;
    this.nominalLegs = legs;
    this.legs = legs;
    this.emergencyLegs = options.emergencyLegs ?? null;
    this.intuitionThreshold = options.intuitionThreshold ?? 0.5;
    this.validateLegs(legs);
    if (this.emergencyLegs !== null) {
      this.validateLegs(this.emergencyLegs);
    }
  }

  private validateLegs(legs: readonly PlanLeg[]): void {
    if (legs.length === 0) {
      throw new Error("plan-executor: plan must contain at least one leg");
    }
    for (const leg of legs) {
      if (!this.manoeuvreNames.includes(leg.manoeuvre)) {
        throw new Error(`plan-executor: unknown manoeuvre ${leg.manoeuvre}`);
      }
    }
  }

  get legIndex(): number {
    return this.index;
  }

  get finished(): boolean {
    return this.index >= this.legs.length;
  }

  get currentLeg(): PlanLeg {
    return this.legs[Math.min(this.index, this.legs.length - 1)]!;
  }

  get currentManoeuvreIndex(): number {
    return Math.max(0,
      this.manoeuvreNames.indexOf(this.currentLeg.manoeuvre));
  }

  get encoding(): ManoeuvreTensorEncoding | null {
    return this.lastEncoding;
  }

  get activePlan(): "nominal" | "emergency" {
    return this.emergencyActive ? "emergency" : "nominal";
  }

  /** Replace the active plan (used by Intuition-driven replanning). */
  replan(legs: readonly PlanLeg[]): void {
    this.validateLegs(legs);
    this.legs = legs;
    this.index = 0;
    this.enteredTick = null;
    this.holdCount = 0;
    this.lastEncoding = null;
  }

  reset(): void {
    this.legs = this.nominalLegs;
    this.emergencyActive = false;
    this.index = 0;
    this.enteredTick = null;
    this.holdCount = 0;
    this.lastEncoding = null;
  }

  /** Consume the NavigationTensor and emit the current ManoeuvreTensor.
   *  IntuitionTensor urgency can switch the executor to its emergency
   *  plan when unexpected events happen. */
  step(navigation: FuzzyTensorEncoding, tick: number,
       intuitionUrgency: number = 0): ManoeuvreTensorEncoding {
    if (!this.emergencyActive && this.emergencyLegs !== null
        && intuitionUrgency >= this.intuitionThreshold) {
      this.legs = this.emergencyLegs;
      this.emergencyActive = true;
      this.index = 0;
      this.enteredTick = tick;
      this.holdCount = 0;
      this.lastEncoding = null;
    }
    const nav = decodeNavigation(this.profile, navigation);
    if (this.enteredTick === null) {
      this.enteredTick = tick;
    }
    for (let step = 0;
         step < MAX_PLAN_EXECUTOR_STEPS && !this.finished; step++) {
      const leg = this.currentLeg;
      const elapsed = tick - (this.enteredTick ?? tick);
      const trigger = leg.trigger ?? { kind: "none" as const };
      const triggered = trigger.kind === "ticks"
        ? elapsed >= trigger.ticks
        : triggerMet(trigger, nav);
      const ready = elapsed >= (leg.minTicks ?? 0) && triggered;
      if (!ready) {
        this.holdCount = 0;
        break;
      }
      this.holdCount += 1;
      if (this.holdCount < (leg.holdTicks ?? 1)) {
        break;
      }
      if (this.index >= this.legs.length - 1) {
        // The last leg holds its selection after its trigger fires.
        this.index += 1;
        this.enteredTick = tick;
        this.holdCount = 0;
        break;
      }
      this.index += 1;
      this.enteredTick = tick;
      this.holdCount = 0;
      break;
    }
    const leg = this.currentLeg;
    this.lastEncoding = this.manoeuvreTensor.encode(
      this.currentManoeuvreIndex, leg.parameters ?? {});
    return this.lastEncoding;
  }

  /** Advance using a decoded NavigationTensor observation (useful in tests
   *  and tools that already hold the NavigationTensor channels). */
  stepNavigation(navigation: NavigationObservation, tick: number,
                 intuitionUrgency: number = 0): ManoeuvreTensorEncoding {
    // Build a minimal NavigationTensor encoding from the decoded values so
    // the same fuzzy-class path is exercised as live inference.
    const heading = new Float64Array(this.profile.fuzzyHeadingSectors);
    if (navigation.headingRad !== null) {
      const width = Math.PI * 2.0 / this.profile.fuzzyHeadingSectors;
      let angle = navigation.headingRad % (Math.PI * 2.0);
      if (angle < 0) angle += Math.PI * 2.0;
      const position = angle / width;
      const lower = Math.floor(position) % this.profile.fuzzyHeadingSectors;
      const fraction = position - Math.floor(position);
      heading[lower] = 1.0 - fraction;
      heading[(lower + 1) % this.profile.fuzzyHeadingSectors] = fraction;
    }
    const alt = new Float64Array(this.profile.fuzzyAltitudeCentresFt.length);
    if (navigation.altitudeFt !== null) {
      const centres = this.profile.fuzzyAltitudeCentresFt;
      const value = navigation.altitudeFt;
      if (value <= centres[0]!) {
        alt[0] = 1.0;
      } else if (value >= centres[centres.length - 1]!) {
        alt[alt.length - 1] = 1.0;
      } else {
        for (let i = 0; i < centres.length - 1; i++) {
          if (value <= centres[i + 1]!) {
            const span = centres[i + 1]! - centres[i]!;
            const t = span > 0 ? (value - centres[i]!) / span : 0.0;
            alt[i] = 1.0 - t;
            alt[i + 1] = t;
            break;
          }
        }
      }
    }
    return this.step({
      channels: {
        "navigation.head": heading,
        "navigation.alt": alt,
      },
      vector: [...heading, ...alt],
    }, tick, intuitionUrgency);
  }
}

const DEG = Math.PI / 180.0;

function leg(
  label: string,
  manoeuvre: string,
  parameters: ManoeuvreParameterValues,
  trigger: PlanTrigger,
  options: { minTicks?: number; holdTicks?: number; phaseStart?: number } = {},
): PlanLeg {
  return { label, manoeuvre, parameters, trigger, ...options };
}

/** A deterministic multi-leg waypoint mission: takeoff, turn to heading A,
 *  continue to waypoint B, turn to heading C, continue to waypoint D,
 *  steep turn to heading E, continue to waypoint F. */
export function waypointMissionPlan(profile: AircraftProfile): readonly PlanLeg[] {
  void profile;
  return [
    leg("takeoff", "takeoff", {
      altitude_target: 1000, speed_target: 36, pitch_target: 15 * DEG,
      throttle_target: 1.0,
    }, { kind: "altitude", altitudeFt: 1000, toleranceFt: 120 }, {
      phaseStart: 0,
    }),
    leg("head to heading 090", "head_to", {
      waypoint_bearing: 90 * DEG, bank_target: 25 * DEG,
      speed_target: 38, throttle_target: 0.8,
    }, { kind: "heading", headingRad: 90 * DEG, toleranceRad: 0.18 }, {
      phaseStart: 0,
    }),
    leg("continue to waypoint B", "level_cruise", {
      altitude_target: 1000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: 90 * DEG, altitudeFt: 1000,
      headingToleranceRad: 0.18, altitudeToleranceFt: 200,
    }, { holdTicks: 300, phaseStart: 0 }),
    leg("head to heading 000", "head_to", {
      waypoint_bearing: 0, bank_target: 25 * DEG,
      speed_target: 38, throttle_target: 0.8,
    }, { kind: "heading", headingRad: 0, toleranceRad: 0.18 }, {
      phaseStart: 0,
    }),
    leg("continue to waypoint D", "level_cruise", {
      altitude_target: 1000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: 0, altitudeFt: 1000,
      headingToleranceRad: 0.18, altitudeToleranceFt: 200,
    }, { holdTicks: 300, phaseStart: 0 }),
    leg("steep turn to heading 120", "steep_turn_right_180", {
      heading_delta: 120 * DEG, bank_target: 60 * DEG,
      speed_target: 48, throttle_target: 1.0,
    }, { kind: "heading", headingRad: 120 * DEG, toleranceRad: 0.22 }, {
      phaseStart: 0,
    }),
    leg("continue to waypoint F", "level_cruise", {
      altitude_target: 1000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: 120 * DEG, altitudeFt: 1000,
      headingToleranceRad: 0.22, altitudeToleranceFt: 200,
    }, { holdTicks: 300, phaseStart: 0 }),
  ];
}

/** Comprehensive classroom mission as a deterministic plan over the
 *  existing sub-manoeuvre skills. */
export function comprehensivePlan(): readonly PlanLeg[] {
  return [
    leg("takeoff to 3000 ft", "takeoff", {
      altitude_target: 3000, speed_target: 36, pitch_target: 15 * DEG,
      throttle_target: 1.0,
    }, { kind: "altitude", altitudeFt: 3000, toleranceFt: 250 }, {
      phaseStart: 0,
    }),
    leg("turn left 180", "turn_left_180", {
      heading_delta: 180 * DEG, bank_target: 25 * DEG,
      speed_target: 38, throttle_target: 0.8,
    }, { kind: "heading", headingRad: Math.PI, toleranceRad: 0.25 }, {
      phaseStart: 4,
    }),
    leg("level flight checkpoint after turn left 180", "level_cruise", {
      altitude_target: 3000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: Math.PI, altitudeFt: 3000,
      headingToleranceRad: 0.25, altitudeToleranceFt: 250,
    }, { holdTicks: 150, phaseStart: 0 }),
    leg("turn right 180", "turn_right_180", {
      heading_delta: 180 * DEG, bank_target: 25 * DEG,
      speed_target: 38, throttle_target: 0.8,
    }, { kind: "heading", headingRad: 0, toleranceRad: 0.25 }, {
      phaseStart: 8,
    }),
    leg("level flight checkpoint after turn right 180", "level_cruise", {
      altitude_target: 3000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: 0, altitudeFt: 3000,
      headingToleranceRad: 0.25, altitudeToleranceFt: 250,
    }, { holdTicks: 150, phaseStart: 0 }),
    leg("steep turn left 180", "steep_turn_left_180", {
      heading_delta: 180 * DEG, bank_target: 60 * DEG,
      speed_target: 48, throttle_target: 1.0,
    }, { kind: "heading", headingRad: Math.PI, toleranceRad: 0.3 }, {
      phaseStart: 12,
    }),
    leg("level flight checkpoint after steep turn left 180", "level_cruise", {
      altitude_target: 3000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: Math.PI, altitudeFt: 3000,
      headingToleranceRad: 0.3, altitudeToleranceFt: 250,
    }, { holdTicks: 150, phaseStart: 0 }),
    leg("steep turn right 180", "steep_turn_right_180", {
      heading_delta: 180 * DEG, bank_target: 60 * DEG,
      speed_target: 48, throttle_target: 1.0,
    }, { kind: "heading", headingRad: 0, toleranceRad: 0.3 }, {
      phaseStart: 16,
    }),
    leg("level flight checkpoint after steep turn right 180", "level_cruise", {
      altitude_target: 3000, speed_target: 38, throttle_target: 0.8,
    }, {
      kind: "waypoint", headingRad: 0, altitudeFt: 3000,
      headingToleranceRad: 0.3, altitudeToleranceFt: 250,
    }, { holdTicks: 150, phaseStart: 0 }),
    leg("stall recovery", "stall_recovery", {
      altitude_target: 3000, speed_target: 30, pitch_target: 0,
      vs_target: 0,
    }, { kind: "waypoint", altitudeFt: 3000, altitudeToleranceFt: 350 }, {
      minTicks: 2500, holdTicks: 100, phaseStart: 20,
    }),
    leg("spin recovery left", "spin_recovery_left", {
      altitude_target: 3000, speed_target: 30, pitch_target: 0,
      vs_target: 0,
    }, { kind: "waypoint", altitudeFt: 3000, altitudeToleranceFt: 350 }, {
      minTicks: 3500, holdTicks: 100, phaseStart: 26,
    }),
    leg("spin recovery right", "spin_recovery_right", {
      altitude_target: 3000, speed_target: 30, pitch_target: 0,
      vs_target: 0,
    }, { kind: "waypoint", altitudeFt: 3000, altitudeToleranceFt: 350 }, {
      minTicks: 3500, holdTicks: 100, phaseStart: 34,
    }),
  ];
}

/** Drone Attack sortie as a deterministic flank-mirrored plan. */
export function droneAttackPlan(flankSign: number = -1.0): readonly PlanLeg[] {
  const flank = flankSign < 0 ? -1 : 1;
  // Right-handed FLU heading is CCW toward +Y (left), so the left flank's
  // headings carry the opposite sign to the old compass (clockwise) convention.
  const splitHeading = -flank * 45 * DEG;
  const attackHeading = flank * 45 * DEG;
  const rallyHeading = -flank * 45 * DEG;
  const climbingTurn = flank < 0
    ? "climbing_turn_left_180" : "climbing_turn_right_180";
  const attackTurn = flank < 0
    ? "steep_descending_turn_right_180" : "steep_descending_turn_left_180";
  const spinRecovery = flank < 0
    ? "spin_recovery_left" : "spin_recovery_right";
  return [
    leg("takeoff", "takeoff", {
      altitude_target: 800, speed_target: 36, pitch_target: 15 * DEG,
      throttle_target: 1.0,
    }, { kind: "altitude", altitudeFt: 800, toleranceFt: 120 }, {
      phaseStart: 0,
    }),
    leg("split climb", climbingTurn, {
      heading_delta: 45 * DEG, bank_target: 25 * DEG,
      speed_target: 36, throttle_target: 1.0,
    }, { kind: "heading", headingRad: splitHeading, toleranceRad: 0.2 }, {
      phaseStart: 3,
    }),
    leg("climb to 3000", "climb_to_5000", {
      altitude_target: 3000, speed_target: 36, throttle_target: 1.0,
      vs_target: 4,
    }, { kind: "altitude", altitudeFt: 3000, toleranceFt: 250 }, {
      phaseStart: 6,
    }),
    leg("attack run", attackTurn, {
      heading_delta: 90 * DEG, bank_target: 60 * DEG,
      speed_target: 38, throttle_target: 0.1, vs_target: -6,
    }, {
      kind: "waypoint", headingRad: attackHeading, altitudeFt: 500,
      headingToleranceRad: 0.25, altitudeToleranceFt: 200,
    }, { phaseStart: 10 }),
    leg("rally climb", climbingTurn, {
      heading_delta: 135 * DEG, bank_target: 25 * DEG,
      speed_target: 36, throttle_target: 1.0, vs_target: 4,
    }, {
      kind: "waypoint", headingRad: rallyHeading, altitudeFt: 1500,
      headingToleranceRad: 0.25, altitudeToleranceFt: 200,
    }, { phaseStart: 14 }),
    leg("spin recovery", spinRecovery, {
      altitude_target: 1500, speed_target: 30, pitch_target: 0,
      vs_target: 0,
    }, { kind: "waypoint", altitudeFt: 1500, altitudeToleranceFt: 300 }, {
      minTicks: 3000, holdTicks: 100, phaseStart: 19,
    }),
  ];
}

export function planForManoeuvre(
  manoeuvreName: string,
  profile: AircraftProfile,
  manoeuvreNames: readonly string[],
): PlanExecutor {
  if (manoeuvreName === "comprehensive") {
    return new PlanExecutor(profile, manoeuvreNames, comprehensivePlan());
  }
  if (manoeuvreName === "drone_attack") {
    return new PlanExecutor(profile, manoeuvreNames, droneAttackPlan(-1));
  }
  const defaults = defaultManoeuvreParametersFor(manoeuvreName, profile);
  return new PlanExecutor(profile, manoeuvreNames, [{
    label: manoeuvreName,
    manoeuvre: manoeuvreName,
    parameters: defaults,
    trigger: { kind: "none" },
    phaseStart: 0,
  }]);
}

function defaultManoeuvreParametersFor(name: string,
                                      profile: AircraftProfile): ManoeuvreParameterValues {
  return defaultManoeuvreParameters(name, profile);
}
